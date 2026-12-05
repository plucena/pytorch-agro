"""Shared harvest rule (ARCH.md §1.3).

Every method, and the oracle, turns maturation curves into a date through `decide`.
Curves are arrays of shape (N, D): N plot-seasons (or issue dates) by D candidate days.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from pytorch_agro.config import ProcessorConfig

CURVE_KEYS = ("weight_g", "juice_frac", "brix", "acid", "retention")

FEASIBLE = "feasible"
NO_FEASIBLE_DATE = "no_feasible_date"
NO_WINDOW = "no_window"


@dataclass(frozen=True)
class Decisions:
    day: np.ndarray  # (N,) chosen day since bloom; -1 when there is no candidate window
    status: np.ndarray  # (N,) FEASIBLE | NO_FEASIBLE_DATE | NO_WINDOW
    value: np.ndarray  # (N,) objective J on the chosen day under the curves given; nan if no window


def objective_values(
    curves: Mapping[str, np.ndarray], fruits_per_ha: np.ndarray, cfg: ProcessorConfig
) -> np.ndarray:
    """J(d) per hectare: juice kg (default) or soluble-solids kg."""
    fruits = np.asarray(fruits_per_ha, dtype=float)[..., None]
    yield_kg = fruits * curves["retention"] * curves["weight_g"] / 1000.0
    juice_kg = yield_kg * curves["juice_frac"]
    if cfg.objective == "juice":
        return juice_kg
    return juice_kg * curves["brix"] / 100.0


def constraint_violation(curves: Mapping[str, np.ndarray], cfg: ProcessorConfig) -> np.ndarray:
    """Normalized quality-limit violation; 0 exactly when every limit is met."""
    brix = curves["brix"]
    juice = curves["juice_frac"]
    ratio = brix / np.maximum(curves["acid"], 1e-6)
    return (
        np.maximum(cfg.ratio_min - ratio, 0.0) / cfg.ratio_min
        + np.maximum(ratio - cfg.ratio_max, 0.0) / cfg.ratio_max
        + np.maximum(cfg.juice_min - juice, 0.0) / cfg.juice_min
        + np.maximum(cfg.brix_min - brix, 0.0) / cfg.brix_min
    )


def decide(
    curves: Mapping[str, np.ndarray],
    fruits_per_ha: np.ndarray,
    days: np.ndarray,
    tau: np.ndarray,
    cfg: ProcessorConfig,
) -> Decisions:
    """Apply the harvest rule.

    days: (D,) ascending days since bloom for the curve columns.
    tau:  (N,) issue day since bloom. Candidates are days in [tau + lead, season_end].
    """
    days = np.asarray(days)
    tau = np.atleast_1d(np.asarray(tau))
    start = tau + cfg.booking_lead_days
    window = (days[None, :] >= start[:, None]) & (days[None, :] <= cfg.season_end_days)

    J = objective_values(curves, fruits_per_ha, cfg)
    viol = constraint_violation(curves, cfg)
    feasible = window & (viol <= 0.0)

    # np.argmax / np.argmin return the first index on ties, i.e. the earliest day.
    idx_feasible = np.argmax(np.where(feasible, J, -np.inf), axis=1)
    idx_least_bad = np.argmin(np.where(window, viol, np.inf), axis=1)
    has_feasible = feasible.any(axis=1)
    has_window = window.any(axis=1)

    idx = np.where(has_feasible, idx_feasible, idx_least_bad)
    rows = np.arange(len(idx))
    day = np.where(has_window, days[idx], -1)
    status = np.where(has_feasible, FEASIBLE, np.where(has_window, NO_FEASIBLE_DATE, NO_WINDOW))
    value = np.where(has_window, J[rows, idx], np.nan)
    return Decisions(day=day, status=status, value=value)
