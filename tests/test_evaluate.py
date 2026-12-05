"""Backtest scoring (ARCH.md §6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytorch_agro.cli import main
from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.oracle import CurveTable, oracle_for_issues
from pytorch_agro.evaluate import backtest, lead_bucket, score_issues, summarize, write_report
from pytorch_agro.models.base import CurvePrediction, DatePrediction
from pytorch_agro.models.reference import OracleCurves, ShiftedOracle

DAYS = np.arange(100, 121)


def _table(juice_by_ps: dict[str, np.ndarray], acid_by_ps: dict[str, np.ndarray] | None = None) -> CurveTable:
    """Tiny curve table: J(d) is proportional to the juice fraction (weight, retention fixed)."""
    rows = []
    for ps, juice in juice_by_ps.items():
        acid = (acid_by_ps or {}).get(ps, np.full(len(DAYS), 1.0))
        for d, j, a in zip(DAYS, juice, acid):
            rows.append({"ps_id": ps, "day": d, "gdd": 0.0, "weight_g": 200.0, "juice_frac": j,
                         "brix": 12.0, "acid": a, "retention": 1.0})  # fmt: skip
    return CurveTable.from_frame(pd.DataFrame(rows))


@pytest.fixture
def proc() -> ProcessorConfig:
    return ProcessorConfig(booking_lead_days=2, season_end_days=120)


@pytest.fixture
def toy(proc):
    # P1: juice peaks at day 110 (0.60) and falls 0.01 a day on either side.
    # P2: acid too high on every day -> no feasible date.
    juice = 0.60 - 0.01 * np.abs(DAYS - 110)
    table = _table({"P1": juice, "P2": np.full(len(DAYS), 0.55)}, {"P2": np.full(len(DAYS), 2.0)})
    fruits = pd.Series({"P1": 1000.0, "P2": 1000.0})
    issues = pd.DataFrame({"ps_id": ["P1", "P1", "P2"], "tau_day": [100, 112, 100]})
    issues = oracle_for_issues(table, fruits, issues, proc)
    return table, fruits, issues


def test_oracle_rows_of_toy(toy):
    _, _, issues = toy
    assert issues["t_star_day"].tolist()[:2] == [110, 114]  # after day 112 the best allowed day is 114
    assert issues["oracle_status"].tolist() == ["feasible", "feasible", "no_feasible_date"]


def test_regret_values_by_hand(toy, proc):
    table, fruits, issues = toy
    scored = score_issues(issues, DatePrediction(day=np.array([105, 114, 100])), table, fruits, proc)
    # J = 1000 fruit * 200 g / 1000 * juice. Pick 105 -> juice 0.55 vs 0.60 at the best day.
    assert scored["regret"].iloc[0] == pytest.approx(1 - 0.55 / 0.60)
    assert scored["regret"].iloc[1] == pytest.approx(0.0)
    assert np.isnan(scored["regret"].iloc[2])  # oracle infeasible: no regret
    assert scored["abs_day_error"].tolist()[:2] == [5, 0]


def test_date_prediction_is_clipped_to_the_window(toy, proc):
    table, fruits, issues = toy
    scored = score_issues(issues, DatePrediction(day=np.array([50, 500, 100])), table, fruits, proc)
    assert scored["pred_day"].tolist() == [102, 120, 102]


def test_infeasible_pick_is_capped(proc):
    """A pick breaking the limits never beats the oracle, whatever infeasible_value is."""
    juice = np.full(len(DAYS), 0.50)
    juice[15:] = 0.60  # higher J late...
    acid = np.full(len(DAYS), 1.0)
    acid[15:] = 2.0  # ...but ratio 6 there: infeasible
    table = _table({"P1": juice}, {"P1": acid})
    fruits = pd.Series({"P1": 1000.0})
    full_credit = proc.model_copy(update={"infeasible_value": 1.0})
    issues = oracle_for_issues(table, fruits, pd.DataFrame({"ps_id": ["P1"], "tau_day": [100]}), full_credit)
    scored = score_issues(issues, DatePrediction(day=np.array([118])), table, fruits, full_credit)
    assert scored["violates_limits"].iloc[0]
    assert scored["regret"].iloc[0] == pytest.approx(0.0)  # capped at J*, not rewarded above it
    zero = score_issues(issues, DatePrediction(day=np.array([118])), table, fruits, proc)
    assert zero["regret"].iloc[0] == pytest.approx(1.0)


def test_flags_scored_against_oracle(toy, proc):
    table, fruits, issues = toy
    pred = CurvePrediction(days=DAYS, curves=table.curves_for(table.rows(issues["ps_id"])), fruits_per_ha=np.full(3, 1e3))
    scored = score_issues(issues, pred, table, fruits, proc)
    s = summarize(scored).iloc[0]
    assert s["flag_precision"] == 1.0 and s["flag_recall"] == 1.0
    assert s["violation_rate"] == 0.0  # the only violation was unavoidable
    assert s["regret_mean"] == 0.0
    assert scored["rmse_juice_frac"].max() == 0.0


def test_lead_buckets():
    assert lead_bucket(np.array([7, 8, 30, 31, 60, 61, 121]), 7).tolist() == [
        "asap", "<=30", "<=30", "31-60", "31-60", "61-120", ">120",
    ]  # fmt: skip


def test_processor_rejects_bad_infeasible_value():
    with pytest.raises(ValueError):
        ProcessorConfig(infeasible_value=1.5)


# ------------------------------------------------------------------ on generated data


def test_oracle_backtest_has_zero_regret(tables, processor):
    scored = backtest(tables, OracleCurves(), "val", processor)
    s = summarize(scored).iloc[0]
    assert s["regret_mean"] == 0.0
    assert s["date_mae"] == 0.0
    assert s["violation_rate"] == 0.0
    assert np.isnan(s["flag_recall"]) or s["flag_recall"] == 1.0


@pytest.mark.parametrize("shift", [-21, 14, 30])
def test_shifted_oracle_regret_is_nonnegative(tables, processor, shift):
    scored = backtest(tables, ShiftedOracle(shift), "val", processor)
    regret = scored["regret"].dropna()
    assert (regret >= -1e-9).all()
    assert regret.mean() > 0


def test_report_files(tables, processor, tmp_path):
    scored = backtest(tables, ShiftedOracle(14), "val", processor)
    report = write_report(tmp_path, "oracle_shift_+14", "val", scored, {"note": "test"})
    text = report.read_text()
    for section in ("## Overall", "## By lead_bucket", "## By variety", "## By hlb", "## By cohort"):
        assert section in text
    assert (tmp_path / "per_issue.parquet").exists() and (tmp_path / "summary.json").exists()


def test_cli_refuses_test_split_without_final(span):
    with pytest.raises(SystemExit, match="--final"):
        main(["backtest", "--data", str(span["dir"]), "--method", "oracle_curves", "--split", "test"])
