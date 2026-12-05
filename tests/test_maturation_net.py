"""MaturationNet (ARCH.md §5.1-5.2, milestone 7)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pytorch_agro.config import ModelConfig
from pytorch_agro.data.collate import collate_issues
from pytorch_agro.data.dataset import IssueDataset
from pytorch_agro.data.schema import DAILY_CHANNELS, SAMPLE_FEATURES, STATIC_CATEGORICAL
from pytorch_agro.decision.rule import decide
from pytorch_agro.evaluate import backtest, summarize
from pytorch_agro.models.maturation_net import MaturationNet, compute_loss, soft_decision
from pytorch_agro.train import MaturationNetForecaster

CFG = ModelConfig(hidden=16, decoder_hidden=32, dropout=0.0, max_epochs=2, eval_every=1, batch_size=16)


@pytest.fixture(scope="module")
def net(normalizer, tables):
    torch.manual_seed(0)
    return MaturationNet(
        len(normalizer.static_mean),
        [len(normalizer.vocab[c]) for c in STATIC_CATEGORICAL],
        len(DAILY_CHANNELS),
        len(SAMPLE_FEATURES),
        tables.season_days,
        CFG,
    ).eval()


@pytest.fixture(scope="module")
def batch(tables, normalizer):
    ds = IssueDataset(tables, "train", normalizer, mode="random_issue", scenario="random")
    return collate_issues([ds[i] for i in range(12)])


def test_curve_shapes(net, batch, tables):
    with torch.no_grad():
        c = net(batch)
    B, D = batch["daily"].shape[:2]
    for k in ("weight_g", "juice_frac", "brix", "acid", "retention"):
        assert c[k].shape == (B, D)
    assert torch.all(torch.diff(c["retention"], dim=1) <= 1e-7)
    assert torch.allclose(c["retention"][:, 0], torch.ones(B))
    assert torch.all((c["juice_frac"] > 0.1) & (c["juice_frac"] < 0.8))
    assert torch.all(c["acid"] > 0) and torch.all(c["weight_g"] > 0)


def test_curves_up_to_a_day_ignore_later_daily_inputs(net, batch):
    """The TCN is causal: changing channels after day d leaves every curve up to d unchanged."""
    d = 200
    other = dict(batch)
    daily = batch["daily"].clone()
    daily[:, d + 1 :, :] += torch.randn_like(daily[:, d + 1 :, :]) * 3
    other["daily"] = daily
    with torch.no_grad():
        a, b = net(batch), net(other)
    for k in ("weight_g", "juice_frac", "brix", "acid", "retention"):
        torch.testing.assert_close(a[k][:, : d + 1], b[k][:, : d + 1])
        assert not torch.allclose(a[k][:, d + 1 :], b[k][:, d + 1 :])


def test_loss_is_finite_and_a_batch_can_be_fitted(normalizer, tables, batch, processor):
    torch.manual_seed(0)
    model = MaturationNet(len(normalizer.static_mean), [len(normalizer.vocab[c]) for c in STATIC_CATEGORICAL],
                          len(DAILY_CHANNELS), len(SAMPLE_FEATURES), tables.season_days, CFG)  # fmt: skip
    std = torch.tensor(normalizer.sample_std[:4])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        loss = compute_loss(model(batch), batch, std, processor, CFG, model.log_sigma_count)
        assert all(torch.isfinite(v) for v in loss.values())
        opt.zero_grad()
        loss["total"].backward()
        opt.step()
        losses.append(float(loss["quality"]))
    assert losses[-1] < losses[0] - 1.0


def test_soft_decision_matches_hard_rule_when_cold(processor):
    D = 481
    days = np.arange(D)
    juice = 0.5 - 0.0001 * (days - 300) ** 2 / 100
    ratio_ok = np.where(days >= 280, 1.0, 0.5)  # acid drops at day 280 -> ratio passes 10
    curves = {
        "weight_g": np.full(D, 180.0), "juice_frac": juice, "brix": np.full(D, 11.0),
        "acid": 11.0 / (12.0 * ratio_ok + 0.0), "retention": np.exp(-0.001 * days),
    }  # fmt: skip
    hard = decide({k: v[None, :] for k, v in curves.items()}, np.array([1e5]), days, np.array([200]), processor)
    t = {k: torch.tensor(v[None, :], dtype=torch.float32) for k, v in curves.items()}
    cold = CFG.model_copy(update={"soft_rule_temperature": 0.001, "soft_ratio_scale": 0.01})
    soft = soft_decision(t, torch.tensor([200 + processor.booking_lead_days]), processor, cold)
    assert abs(float(soft[0]) - hard.day[0]) <= 2


def test_forecaster_fit_predict_save_load(tables, processor, tmp_path):
    f = MaturationNetForecaster(CFG, processor, log=lambda _: None, val_max_plot_seasons=20).fit(tables)
    assert len(f.history) == CFG.max_epochs and np.isfinite(f.best_val_regret_)
    scored = backtest(tables, f, "val", processor, margin=f.val_margin_)
    assert 0 <= summarize(scored).iloc[0]["regret_mean"] <= 1

    f.save(tmp_path / "model.pt")
    g = MaturationNetForecaster.load(tmp_path / "model.pt", processor)
    issues = tables.issues[tables.issues["split"] == "val"].head(30)
    a, b = f.predict(tables, issues), g.predict(tables, issues)
    for k in a.curves:
        np.testing.assert_allclose(a.curves[k], b.curves[k], rtol=1e-5, atol=1e-5)
    assert g.val_margin_ == f.val_margin_


def test_predictions_ignore_future_weather(tables, processor):
    f = MaturationNetForecaster(CFG.model_copy(update={"max_epochs": 1}), processor, log=lambda _: None,
                                val_max_plot_seasons=10).fit(tables)  # fmt: skip
    issues = tables.issues[tables.issues["split"] == "val"].groupby("ps_id").nth(1).head(5)
    for i in range(len(issues)):
        row = issues.iloc[[i]]
        base = f.predict(tables, row)  # same batch size as below: float results then match bit for bit
        idx = tables.weather.index_of(row["issue_date"].iloc[0])
        values = tables.weather.values.copy()
        values[:, idx:, :] += 4.0
        other = tables.with_weather(tables.weather.with_values(values))
        pred = f.predict(other, row)
        for k in base.curves:
            np.testing.assert_array_equal(pred.curves[k][0], base.curves[k][0])
