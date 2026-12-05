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
