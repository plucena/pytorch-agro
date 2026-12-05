"""Baselines B0-B3 and decision safety margins (ARCH.md §5.4, milestone 5)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from pytorch_agro.data.schema import TARGET_VALUES
from pytorch_agro.evaluate import backtest, predict_split, summarize, tune_margin
from pytorch_agro.models.base import CurvePrediction, DatePrediction
from pytorch_agro.models.baselines import CalendarBaseline, GbmBaseline, GddBaseline
from pytorch_agro.models.curve_baseline import CurveBaseline


@pytest.fixture(scope="module")
def fitted(tables):
    return {
        "b0": CalendarBaseline().fit(tables),
        "b1": GddBaseline().fit(tables),
        "b2": GbmBaseline(max_train_issues=2000).fit(tables),
        "b3": CurveBaseline().fit(tables),
    }


@pytest.mark.parametrize("key", ["b0", "b1", "b2", "b3"])
def test_baselines_score_on_val(fitted, tables, processor, key):
    scored = backtest(tables, fitted[key], "val", processor)
    s = summarize(scored).iloc[0]
    assert len(scored) == (tables.issues["split"] == "val").sum()
    assert 0.0 <= s["regret_mean"] <= 1.0
    assert (scored["pred_day"] >= scored["tau_day"] + processor.booking_lead_days).all()


def test_calendar_is_constant_per_variety(fitted, tables):
    issues = tables.issues[tables.issues["split"] == "val"]
    pred = fitted["b0"].predict(tables, issues)
    variety = tables.plots.set_index("ps_id").loc[issues["ps_id"], "variety"].to_numpy()
    for v in np.unique(variety):
        assert len(np.unique(pred.day[variety == v])) == 1


def test_curve_baseline_curves_are_sane(fitted, tables):
    issues = tables.issues[tables.issues["split"] == "val"].head(50)
    pred = fitted["b3"].predict(tables, issues)
    assert isinstance(pred, CurvePrediction)
    c = pred.curves
    assert np.isfinite(np.stack(list(c.values()))).all()
    assert (np.diff(c["retention"], axis=1) <= 1e-6).all()
    assert (c["retention"] <= 1.0).all() and (c["acid"] > 0).all()
    true = tables.curves.curves_for(tables.curves.rows(issues["ps_id"]))
    assert np.sqrt(np.mean((c["juice_frac"] - true["juice_frac"]) ** 2)) < 0.05
    assert np.sqrt(np.mean((c["brix"] - true["brix"]) ** 2)) < 1.5


def test_curve_baseline_ignores_samples_not_yet_available(fitted, tables):
    """Rewriting the values of samples whose lab results arrive after τ changes nothing."""
    val = tables.issues[tables.issues["split"] == "val"]
    issues = val.groupby("ps_id").nth(2).head(4)  # one mid-season issue date per plot-season
    before = fitted["b3"].predict(tables, issues)

    other = copy.copy(tables)
    other.samples = dict(tables.samples)
    for ps, tau in zip(issues["ps_id"], issues["tau_day"]):
        days, avail, values, trees = other.samples[ps]
        late = avail > tables.issue_date(ps, tau)
        values = values.copy()
        values[late] = values[late] * 1.5 + 1.0
        other.samples[ps] = (days, avail, values, trees)
    after = fitted["b3"].predict(other, issues)
    for k in before.curves:
        np.testing.assert_array_equal(before.curves[k], after.curves[k])
    assert len(TARGET_VALUES) == values.shape[1]


def test_tuned_margin_never_hurts_val(fitted, tables, processor):
    for key in ("b1", "b3"):
        issues, pred = predict_split(tables, fitted[key], "val")
        margin, grid = tune_margin(tables, issues, pred, processor)
        assert margin in grid["margin"].tolist()
        assert grid.loc[grid["margin"] == margin, "regret_mean"].iloc[0] <= grid["regret_mean"].iloc[0] + 1e-12


def test_margin_moves_dates_later(fitted, tables, processor):
    issues, pred = predict_split(tables, fitted["b3"], "val")
    base = backtest(tables, fitted["b3"], "val", processor, margin=0.0, prediction=pred)
    safer = backtest(tables, fitted["b3"], "val", processor, margin=2.0, prediction=pred)
    assert (safer["pred_day"] >= base["pred_day"]).mean() > 0.95
    date_pred = DatePrediction(day=issues["tau_day"].to_numpy() + 30)
    shifted = backtest(tables, None, "val", processor, margin=6, prediction=date_pred)
    expected = np.clip(issues["tau_day"] + 36, issues["tau_day"] + processor.booking_lead_days, processor.season_end_days)
    np.testing.assert_array_equal(shifted["pred_day"], expected)
