"""Read method inputs only through `SyntheticTables.item`, which enforces availability at τ."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from pytorch_agro.data.schema import DAILY_CHANNELS, SAMPLE_FEATURES, STATIC_CATEGORICAL, STATIC_NUMERIC

CH = {c: i for i, c in enumerate(DAILY_CHANNELS)}
SF = {c: i for i, c in enumerate(SAMPLE_FEATURES)}
ST = {c: i for i, c in enumerate(STATIC_NUMERIC)}
CAT = {c: i for i, c in enumerate(STATIC_CATEGORICAL)}


def iter_items(tables, issues: pd.DataFrame, scenario="climatology") -> Iterator[tuple[int, dict]]:
    """Yield (position, raw item) for each issue row, in order. Raw = not normalized."""
    for pos, (ps_id, tau) in enumerate(zip(issues["ps_id"], issues["tau_day"])):
        yield pos, tables.item(ps_id, int(tau), scenario)


def season_cum_gdd(tables, ps_id: str) -> np.ndarray:
    """Cumulative GDD from the observed weather of a whole (past) season: training use only."""
    return tables.item(ps_id, tables.season_days + 1)["daily"][:, CH["cum_gdd"]]


def season_labels(tables, split: str = "train") -> pd.DataFrame:
    """Season-level best day per plot-season: the oracle at its first issue date (feasible only)."""
    i = tables.issues[(tables.issues["split"] == split) & (tables.issues["issue_idx"] == 0)]
    i = i[i["oracle_status"] == "feasible"]
    variety = tables.plots.set_index("ps_id")["variety"]
    return i.assign(variety=variety.loc[i["ps_id"]].to_numpy())[["ps_id", "variety", "t_star_day"]]


def variety_of(tables, ps_ids) -> np.ndarray:
    return tables.plots.set_index("ps_id").loc[list(ps_ids), "variety"].to_numpy()
