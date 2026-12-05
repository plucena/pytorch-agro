"""What a forecasting method returns for a set of issue dates (ARCH.md §5).

Curve methods return maturation curves; the shared harvest rule turns them into dates.
Date methods (diagnostic only, e.g. B2) return a date directly and cannot flag
"no feasible date".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CurvePrediction:
    days: np.ndarray  # (D,) days since bloom for the curve columns
    curves: dict[str, np.ndarray]  # CURVE_KEYS -> (N, D)
    fruits_per_ha: np.ndarray  # (N,) the method's estimate of fruit at set per hectare
    date_quantiles: np.ndarray | None = None  # (N, 3) P10/P50/P90 of the recommended day, if available


@dataclass(frozen=True)
class DatePrediction:
    day: np.ndarray  # (N,) recommended day since bloom
    date_quantiles: np.ndarray | None = None


class Forecaster(Protocol):
    name: str

    def predict(self, tables, issues: pd.DataFrame) -> CurvePrediction | DatePrediction:
        """Forecast for each row of `issues` (columns ps_id, tau_day, issue_date, ...), in order.

        A method may use only what `tables.item(...)` exposes at each issue date, plus what it
        learned from the train split.
        """
        ...
