"""Reference "methods" that read the hidden truth. They check the scoring code, never real use.

- OracleCurves: the true curves and true fruit load. Its regret must be exactly 0.
- ShiftedOracle: the oracle's date moved by a fixed number of days, giving a known amount of error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytorch_agro.models.base import CurvePrediction, DatePrediction


def _true_fruits(tables, ps_ids) -> np.ndarray:
    truth = pd.read_parquet(tables.root / "truth.parquet", columns=["ps_id", "fruits_per_ha"]).set_index("ps_id")
    return truth.loc[ps_ids, "fruits_per_ha"].to_numpy()


class OracleCurves:
    name = "oracle_curves"
    uses_truth = True

    def predict(self, tables, issues: pd.DataFrame) -> CurvePrediction:
        rows = tables.curves.rows(issues["ps_id"])
        return CurvePrediction(
            days=tables.curves.days,
            curves=tables.curves.curves_for(rows),
            fruits_per_ha=_true_fruits(tables, issues["ps_id"]),
        )


class ShiftedOracle:
    uses_truth = True

    def __init__(self, shift_days: int):
        self.shift_days = shift_days
        self.name = f"oracle_shift_{shift_days:+d}"

    def predict(self, tables, issues: pd.DataFrame) -> DatePrediction:
        return DatePrediction(day=issues["t_star_day"].to_numpy() + self.shift_days)
