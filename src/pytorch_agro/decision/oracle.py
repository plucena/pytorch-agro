"""Oracle: the shared harvest rule applied to the noise-free curves (ARCH.md §1.3).

For each issue date τ the oracle gives the best date still possible at τ, t*_τ, over the
same candidate window the forecast uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.rule import CURVE_KEYS, decide

CHUNK = 20_000


@dataclass(frozen=True)
class CurveTable:
    """Noise-free curves as dense arrays: one row per plot-season, one column per day."""

    ps_ids: np.ndarray
    days: np.ndarray
    arrays: dict[str, np.ndarray]  # key -> (N, D)
    row_of: dict[str, int]

    @classmethod
    def from_frame(cls, curves: pd.DataFrame) -> CurveTable:
        curves = curves.sort_values(["ps_id", "day"], ignore_index=True)
        ps_ids = curves["ps_id"].unique()
        days = curves.loc[curves["ps_id"] == ps_ids[0], "day"].to_numpy().astype(int)
        n, d = len(ps_ids), len(days)
        if len(curves) != n * d:
            raise ValueError("every plot-season needs the same day range")
        keys = CURVE_KEYS + ("gdd",)
        arrays = {k: curves[k].to_numpy(np.float32).reshape(n, d) for k in keys}
        return cls(ps_ids=ps_ids, days=days, arrays=arrays, row_of={p: i for i, p in enumerate(ps_ids)})

    @classmethod
    def from_parquet(cls, path: Path) -> CurveTable:
        return cls.from_frame(pd.read_parquet(path))

    def rows(self, ps_ids) -> np.ndarray:
        return np.array([self.row_of[p] for p in ps_ids])

    def curves_for(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        return {k: self.arrays[k][rows] for k in CURVE_KEYS}


def oracle_for_issues(
    table: CurveTable, fruits_per_ha: pd.Series, issues: pd.DataFrame, processor: ProcessorConfig
) -> pd.DataFrame:
    """issues: ps_id, tau_day. fruits_per_ha: true fruit at set, indexed by ps_id.

    Returns issues with t_star_day, oracle_status and j_star (true J at t*_τ).
    """
    if issues["tau_day"].min() + processor.booking_lead_days < table.days[0]:
        raise ValueError("curves.parquet starts after the earliest candidate day")
    out = issues.copy()
    t_star = np.empty(len(issues), dtype=int)
    status = np.empty(len(issues), dtype=object)
    j_star = np.empty(len(issues))
    for start in range(0, len(issues), CHUNK):
        part = issues.iloc[start : start + CHUNK]
        rows = table.rows(part["ps_id"])
        dec = decide(
            table.curves_for(rows),
            fruits_per_ha.loc[part["ps_id"]].to_numpy(),
            table.days,
            part["tau_day"].to_numpy(),
            processor,
        )
        sl = slice(start, start + len(part))
        t_star[sl], status[sl], j_star[sl] = dec.day, dec.status, dec.value
    out["t_star_day"] = t_star
    out["oracle_status"] = status
    out["j_star"] = j_star
    out["lead_days"] = out["t_star_day"] - out["tau_day"]
    return out
