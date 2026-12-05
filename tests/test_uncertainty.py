"""Curve samples and the expected-value decision (ARCH.md §5.3, milestone 8)."""

from __future__ import annotations

import numpy as np
import pytest

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.rule import FEASIBLE, NO_FEASIBLE_DATE, decide
from pytorch_agro.evaluate import backtest, summarize
from pytorch_agro.models.curve_baseline import CurveBaseline
from pytorch_agro.uncertainty import B3Sampler, EVForecaster, NetSampler, ev_decide

DAYS = np.arange(0, 41)


def _curves(acid: np.ndarray, juice: np.ndarray | None = None) -> dict[str, np.ndarray]:
    D = len(DAYS)
    return {
        "weight_g": np.full(D, 150.0),
        "juice_frac": np.full(D, 0.5) if juice is None else juice,
        "brix": np.full(D, 12.0),
        "acid": acid,
        "retention": np.exp(-0.01 * DAYS),
    }


def _stack(*curves) -> dict[str, np.ndarray]:
    return {k: np.stack([c[k] for c in curves])[:, None, :] for k in curves[0]}  # (S, 1, D)


@pytest.fixture
def proc() -> ProcessorConfig:
    return ProcessorConfig(booking_lead_days=0, season_end_days=40)


def test_identical_samples_reduce_to_the_hard_rule(proc):
    acid = np.where(DAYS >= 15, 1.0, 1.5)  # ratio reaches 12 on day 15
    c = _curves(acid)
    day, status, q, p_nf = ev_decide(_stack(c, c, c), np.array([1000.0]), DAYS, np.array([0]), proc)
    hard = decide({k: v[None, :] for k, v in c.items()}, np.array([1000.0]), DAYS, np.array([0]), proc)
    assert day[0] == hard.day[0] == 15
    assert status[0] == FEASIBLE and p_nf[0] == 0.0
    assert q[0].tolist() == [15, 15, 15]


def test_expected_value_waits_when_feasibility_is_uncertain(proc):
    """Half the samples pass the ratio limit on day 15, half on day 20: J falls 1% a day,
    and an infeasible load earns nothing, so waiting for day 20 is worth more."""
    early = _curves(np.where(DAYS >= 15, 1.0, 1.5))
    late = _curves(np.where(DAYS >= 20, 1.0, 1.5))
    day, status, q, _ = ev_decide(_stack(early, late), np.array([1000.0]), DAYS, np.array([0]), proc)
    assert day[0] == 20 and status[0] == FEASIBLE
    assert q[0, 0] <= 16 and q[0, 2] >= 19


def test_flag_when_most_samples_have_no_feasible_date(proc):
    never = _curves(np.full(len(DAYS), 2.0))
    ok = _curves(np.where(DAYS >= 15, 1.0, 1.5))
    day, status, _, p_nf = ev_decide(_stack(never, never, ok), np.array([1000.0]), DAYS, np.array([0]), proc)
    assert status[0] == NO_FEASIBLE_DATE and p_nf[0] == pytest.approx(2 / 3)


def test_net_sampler_spread_widens_around_the_mean():
    class Member:
        def __init__(self, level):
            self.level = level

        def predict(self, tables, issues, scenario):
            from pytorch_agro.models.base import CurvePrediction

            c = {k: np.full((len(issues), 3), self.level, dtype=np.float32)
                 for k in ("weight_g", "juice_frac", "brix", "acid", "retention")}  # fmt: skip
            c["retention"] = np.full((len(issues), 3), 0.5, dtype=np.float32)
            return CurvePrediction(days=np.arange(3), curves=c, fruits_per_ha=np.ones(len(issues)))

    class Tables:
        class cfg:
            class scenarios:
                offsets = [2, 3]

    import pandas as pd

    out, _ = NetSampler([Member(1.0), Member(3.0)]).sample(Tables, pd.DataFrame({"x": [0]}), [0.0, 1.0, 2.0], np.arange(3))
    juice = {c: out[c]["juice_frac"][:, 0, 0] for c in out}
    assert np.allclose(juice[0.0], 2.0)
    assert sorted(set(juice[1.0].round(4))) == [1.0, 3.0]
    assert sorted(set(juice[2.0].round(4))) == [0.0, 4.0]


@pytest.fixture(scope="module")
def b3(tables):
    return CurveBaseline().fit(tables)


def test_b3_sampler_shapes_and_zero_spread(b3, tables):
    issues = tables.issues[tables.issues["split"] == "val"].head(3)
    days = tables.curves.days
    out, fruits = B3Sampler(b3, n_theta=2).sample(tables, issues, [0.0, 1.0], days)
    S = len(tables.cfg.scenarios.offsets) * 2
    assert out[1.0]["brix"].shape == (S, 3, len(days))
    zero = out[0.0]["brix"]
    np.testing.assert_allclose(zero[0::2], zero[1::2])  # θ draws collapse to the MAP estimate
    assert np.all(np.isfinite(fruits))


def test_ev_forecaster_tunes_and_scores(b3, tables, processor):
    ev = EVForecaster(B3Sampler(b3, n_theta=2), processor, log=lambda _: None)
    grid = ev.tune(tables, spreads=(1.0, 2.0), margins=(0.0, 0.75))
    assert len(grid) == 4 and (ev.spread_, ev.margin_) in set(zip(grid["spread"], grid["margin"]))
    scored = backtest(tables, ev, "val", processor, prediction=ev.val_predictions_)
    s = summarize(scored).iloc[0]
    assert 0 <= s["regret_mean"] <= 1 and 0 <= s["p10_p90_coverage"] <= 1
    assert (scored["pred_day"] >= scored["tau_day"] + processor.booking_lead_days).all()
    assert scored["p_no_feasible"].between(0, 1).all()


def test_ev_decisions_ignore_future_weather(b3, tables, processor):
    ev = EVForecaster(B3Sampler(b3, n_theta=2), processor, log=lambda _: None)
    issues = tables.issues[tables.issues["split"] == "val"].groupby("ps_id").nth(1).head(3)
    for i in range(len(issues)):
        row = issues.iloc[[i]]
        base = ev.predict(tables, row)
        idx = tables.weather.index_of(row["issue_date"].iloc[0])
        values = tables.weather.values.copy()
        values[:, idx:, :] -= 3.0
        other = ev.predict(tables.with_weather(tables.weather.with_values(values)), row)
        assert base.day[0] == other.day[0]
        np.testing.assert_array_equal(base.date_quantiles, other.date_quantiles)


# ---------------------------------------------------------------------- milestone 8b


def test_intervals_use_real_limits_not_the_margin(proc):
    """A margin that makes every day look infeasible must not empty the date intervals."""
    c = _curves(np.where(DAYS >= 15, 1.0, 1.5))  # true ratio 12 from day 15
    strict = proc.model_copy(update={"ratio_min": 30.0})
    day, status, q, p_nf = ev_decide(_stack(c, c), np.array([1000.0]), DAYS, np.array([0]), strict, proc)
    assert p_nf[0] == 0.0 and q[0].tolist() == [15, 15, 15]  # intervals describe the true best day
    assert status[0] == NO_FEASIBLE_DATE  # the decision itself still uses the margin


def test_interval_spread_is_calibrated_separately(b3, tables, processor):
    ev = EVForecaster(B3Sampler(b3, n_theta=2), processor, log=lambda _: None)
    grid = ev.tune(tables, spreads=(0.5, 2.0, 4.0), margins=(0.0, 0.75))
    cov = grid.groupby("spread")["p10_p90_coverage"].mean()
    assert ev.interval_spread_ == float((cov - 0.8).abs().idxmin())
    issues = tables.issues[tables.issues["split"] == "val"].reset_index(drop=True)
    preds = ev.predict_grid(tables, issues, sorted({ev.spread_, ev.interval_spread_}), [ev.margin_])
    np.testing.assert_array_equal(ev.val_predictions_.day, preds[(ev.spread_, ev.margin_)].day)
    np.testing.assert_array_equal(ev.val_predictions_.date_quantiles, preds[(ev.interval_spread_, ev.margin_)].date_quantiles)


@pytest.fixture(scope="module")
def hybrid(tables, processor, b3):
    from pytorch_agro.config import ModelConfig
    from pytorch_agro.train import MaturationNetForecaster

    cfg = ModelConfig(hidden=16, decoder_hidden=32, dropout=0.0, max_epochs=1, eval_every=1, batch_size=16)
    f = MaturationNetForecaster(cfg, processor, kind="hybrid", log=lambda _: None, val_max_plot_seasons=20)
    f.b3 = b3
    return f.fit(tables)


def test_hybrid_sampler_centre_matches_the_hybrid(hybrid, tables):
    from pytorch_agro.uncertainty import HybridSampler

    issues = tables.issues[tables.issues["split"] == "val"].head(6).reset_index(drop=True)
    days = tables.curves.days
    out, fruits = HybridSampler(hybrid, n_theta=2).sample(tables, issues, [0.0, 1.0], days)
    S = len(tables.cfg.scenarios.offsets) * 2
    assert out[1.0]["brix"].shape == (S, 6, len(days)) and np.all(np.isfinite(fruits))
    k0 = tables.cfg.scenarios.offsets[0]
    ref = hybrid.predict(tables, issues, scenario=k0)
    for key in ("weight_g", "juice_frac", "brix", "acid", "retention"):
        np.testing.assert_allclose(out[0.0][key][0], ref.curves[key], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out[0.0][key][0], out[0.0][key][1])  # zero spread: θ draws collapse
    assert not np.allclose(out[1.0]["brix"][0], out[1.0]["brix"][1])


def test_hybrid_ev_ignores_future_weather(hybrid, tables, processor):
    from pytorch_agro.uncertainty import HybridSampler

    ev = EVForecaster(HybridSampler(hybrid, n_theta=2), processor, log=lambda _: None)
    row = tables.issues[tables.issues["split"] == "val"].groupby("ps_id").nth(1).head(1).reset_index(drop=True)
    base = ev.predict(tables, row)
    idx = tables.weather.index_of(row["issue_date"].iloc[0])
    values = tables.weather.values.copy()
    values[:, idx:, :] += 4.0
    other = ev.predict(tables.with_weather(tables.weather.with_values(values)), row)
    assert base.day[0] == other.day[0]
    np.testing.assert_array_equal(base.date_quantiles, other.date_quantiles)


def test_draws_do_not_depend_on_the_batch(b3, hybrid, tables):
    """An issue date gets the same curve samples alone or inside any batch (seeded by its own identity)."""
    from pytorch_agro.uncertainty import HybridSampler

    issues = tables.issues[tables.issues["split"] == "val"].head(6).reset_index(drop=True)
    days = tables.curves.days
    for sampler in (B3Sampler(b3, n_theta=2), HybridSampler(hybrid, n_theta=2)):
        batch, _ = sampler.sample(tables, issues, [1.0], days)
        for i in (0, 4):
            alone, _ = sampler.sample(tables, issues.iloc[[i]].reset_index(drop=True), [1.0], days)
            for key in ("brix", "acid", "retention"):
                np.testing.assert_allclose(alone[1.0][key][:, 0], batch[1.0][key][:, i], rtol=1e-5, atol=1e-6)
