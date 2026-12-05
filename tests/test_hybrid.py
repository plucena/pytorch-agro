"""MaturationNet as a correction to B3 (milestone 7b)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pytorch_agro.config import ModelConfig
from pytorch_agro.models.curve_baseline import CurveBaseline
from pytorch_agro.models.hybrid import b3_curves_torch, b3_param_vector
from pytorch_agro.train import MaturationNetForecaster

CFG = ModelConfig(hidden=16, decoder_hidden=32, dropout=0.0, max_epochs=2, eval_every=1, batch_size=16,
                  learning_rate=0.0005, lambda_date=0.0)  # fmt: skip


@pytest.fixture(scope="module")
def b3(tables):
    return CurveBaseline().fit(tables)


@pytest.fixture(scope="module")
def hybrid(tables, processor, b3):
    f = MaturationNetForecaster(CFG, processor, kind="hybrid", log=lambda _: None, val_max_plot_seasons=None)
    f.b3 = b3
    return f.fit(tables)


def test_torch_curves_match_numpy(b3):
    vc = next(iter(b3.curves_.values()))
    G = np.linspace(0, 5000, 481)
    rng = np.random.default_rng(0)
    for _ in range(3):
        theta = rng.normal(0, 0.1, 6)
        ref = b3.curves_at(vc, G, theta, np.arange(481))
        got = b3_curves_torch(torch.tensor(b3_param_vector(vc))[None], torch.tensor(theta, dtype=torch.float32)[None],
                              torch.tensor(G, dtype=torch.float32)[None])  # fmt: skip
        for k in ref:
            np.testing.assert_allclose(got[k][0].numpy(), ref[k], rtol=2e-4, atol=2e-4)


def test_untrained_hybrid_reproduces_b3(tables, processor, b3):
    f = MaturationNetForecaster(CFG, processor, kind="hybrid", log=lambda _: None)
    f.b3 = b3
    f._build(tables)
    issues = tables.issues[tables.issues["split"] == "val"].head(16)
    a, b = f.predict(tables, issues), b3.predict(tables, issues)
    for k in a.curves:
        np.testing.assert_allclose(a.curves[k], b.curves[k], rtol=1e-4, atol=1e-3)


def test_corrections_are_bounded(tables, processor, b3, normalizer):
    from pytorch_agro.data.collate import collate_issues
    from pytorch_agro.data.dataset import IssueDataset
    from pytorch_agro.models.hybrid import CUM_GDD, B3Augment, HybridNet

    f = MaturationNetForecaster(CFG, processor, kind="hybrid", log=lambda _: None)
    f.b3 = b3
    f._build(tables)
    model: HybridNet = f.model
    with torch.no_grad():
        for layer in (model.theta_head, model.decoder[-1]):
            layer.weight.normal_(0, 50.0)
            layer.bias.normal_(0, 50.0)
    ds = B3Augment(IssueDataset(tables, "val", f.normalizer), b3, tables)
    batch = collate_issues([ds[i] for i in range(8)])
    with torch.no_grad():
        out = model(batch)
    assert torch.all(out["delta_theta"].abs() <= 2.0 * model.prior_sd + 1e-6)
    base = b3_curves_torch(batch["b3_params"], batch["b3_theta"] + out["delta_theta"],
                           batch["daily"][..., CUM_GDD] * model.cum_gdd_std + model.cum_gdd_mean)  # fmt: skip
    assert torch.all((out["juice_frac"] - base["juice_frac"]).abs() <= 0.01 + 1e-5)
    assert torch.all((out["brix"] - base["brix"]).abs() <= 0.2 + 1e-4)
    assert torch.all(torch.diff(out["retention"], dim=1) <= 1e-6)


def test_training_never_returns_worse_than_b3_on_val(hybrid):
    first = hybrid.history[0]
    assert first["epoch"] == 0
    assert hybrid.best_val_regret_ <= first["val_regret"] + 1e-12


def test_hybrid_save_load_round_trip(hybrid, tables, processor, tmp_path):
    hybrid.save(tmp_path / "h.pt")
    g = MaturationNetForecaster.load(tmp_path / "h.pt", processor)
    assert g.kind == "hybrid" and g.name == "hybrid_net"
    issues = tables.issues[tables.issues["split"] == "val"].head(20)
    a, b = hybrid.predict(tables, issues), g.predict(tables, issues)
    for k in a.curves:
        np.testing.assert_allclose(a.curves[k], b.curves[k], rtol=1e-5, atol=1e-5)


def test_hybrid_predictions_ignore_future_weather(hybrid, tables):
    issues = tables.issues[tables.issues["split"] == "val"].groupby("ps_id").nth(1).head(4)
    for i in range(len(issues)):
        row = issues.iloc[[i]]
        base = hybrid.predict(tables, row)
        idx = tables.weather.index_of(row["issue_date"].iloc[0])
        values = tables.weather.values.copy()
        values[:, idx:, :] += 4.0
        other = hybrid.predict(tables.with_weather(tables.weather.with_values(values)), row)
        for k in base.curves:
            np.testing.assert_array_equal(base.curves[k], other.curves[k])
