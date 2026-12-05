"""Shared harvest rule (ARCH.md §1.3) on hand-built curves."""

from __future__ import annotations

import numpy as np
import pytest

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.rule import FEASIBLE, NO_FEASIBLE_DATE, NO_WINDOW, constraint_violation, decide

DAYS = np.arange(0, 21)


def curves(n: int = 1, **overrides: np.ndarray) -> dict[str, np.ndarray]:
    """Flat curves that meet every default limit (ratio 12, juice 0.5, brix 12)."""
    base = {
        "weight_g": np.full((n, len(DAYS)), 150.0),
        "juice_frac": np.full((n, len(DAYS)), 0.5),
        "brix": np.full((n, len(DAYS)), 12.0),
        "acid": np.full((n, len(DAYS)), 1.0),
        "retention": np.ones((n, len(DAYS))),
    }
    base.update({k: np.atleast_2d(v).astype(float) for k, v in overrides.items()})
    return base


@pytest.fixture
def cfg() -> ProcessorConfig:
    return ProcessorConfig(booking_lead_days=3, season_end_days=20)


def test_never_recommends_before_issue_plus_lead(cfg):
    # J peaks on day 2, but the issue date is day 5: the earliest allowed day is 8.
    weight = 150.0 - np.abs(DAYS - 2) * 5.0
    dec = decide(curves(weight_g=weight), np.array([1000.0]), DAYS, np.array([5]), cfg)
    assert dec.status[0] == FEASIBLE
    assert dec.day[0] == 8


def test_picks_peak_inside_window(cfg):
    weight = 150.0 - np.abs(DAYS - 12) * 5.0
    dec = decide(curves(weight_g=weight), np.array([1000.0]), DAYS, np.array([0]), cfg)
    assert dec.day[0] == 12


def test_ties_go_to_earliest_day(cfg):
    dec = decide(curves(), np.array([1000.0]), DAYS, np.array([0]), cfg)
    assert dec.day[0] == 3


def test_infeasible_peak_is_skipped(cfg):
    # The biggest J (day 15) has juice below the limit; the best feasible day is chosen instead.
    weight = 100.0 + DAYS * 5.0
    juice = np.where(DAYS >= 15, 0.40, 0.50)
    dec = decide(curves(weight_g=weight, juice_frac=juice), np.array([1000.0]), DAYS, np.array([0]), cfg)
    assert dec.status[0] == FEASIBLE
    assert dec.day[0] == 14


def test_no_feasible_date_returns_least_bad_day(cfg):
    acid = np.full(len(DAYS), 2.0)
    acid[10] = 1.3  # ratio 12/1.3 = 9.2 is the closest to the limit of 10
    dec = decide(curves(acid=acid), np.array([1000.0]), DAYS, np.array([0]), cfg)
    assert dec.status[0] == NO_FEASIBLE_DATE
    assert dec.day[0] == 10


def test_no_window_when_issue_is_past_season_end(cfg):
    dec = decide(curves(), np.array([1000.0]), DAYS, np.array([19]), cfg)
    assert dec.status[0] == NO_WINDOW
    assert dec.day[0] == -1
    assert np.isnan(dec.value[0])


def test_solids_objective_prefers_higher_brix():
    cfg = ProcessorConfig(objective="solids", booking_lead_days=0, season_end_days=20, ratio_max=30)
    brix = np.full(len(DAYS), 12.0)
    brix[7] = 14.0
    dec = decide(curves(brix=brix), np.array([1000.0]), DAYS, np.array([0]), cfg)
    assert dec.day[0] == 7


def test_violation_is_zero_exactly_when_limits_hold(cfg):
    c = curves(3)
    c["acid"][1] = 2.0  # ratio 6
    c["juice_frac"][2] = 0.3
    v = constraint_violation(c, cfg)
    assert np.all(v[0] == 0)
    assert np.all(v[1] > 0) and np.all(v[2] > 0)


def test_batched_rows_are_independent(cfg):
    weight = np.stack([150.0 - np.abs(DAYS - p) * 5.0 for p in (5, 12, 18)])
    dec = decide(curves(3, weight_g=weight), np.full(3, 1000.0), DAYS, np.array([0, 0, 0]), cfg)
    assert dec.day.tolist() == [5, 12, 18]
