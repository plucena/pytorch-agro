"""Issue-date schedule (ARCH.md §1.4).

Issue dates come only from the bloom date and the variety group, never from the hidden
maturity point or the best day. Lead time is computed afterwards, for reporting only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytorch_agro.config import DataConfig, ProcessorConfig


def issue_schedule(plots: pd.DataFrame, cfg: DataConfig, processor: ProcessorConfig) -> pd.DataFrame:
    """One row per (plot-season, issue date): ps_id, issue_idx, tau_day, issue_date."""
    if cfg.issue_schedule is None:
        raise ValueError("data config has no issue_schedule section")
    sched = cfg.issue_schedule
    season_last = processor.season_end_days - processor.booking_lead_days
    first = plots["variety_group"].map(sched.first_issue_offset).to_numpy()
    last = np.minimum(plots["variety_group"].map(sched.last_issue_offset).to_numpy(), season_last)
    taus = [np.arange(f, lo + 1, sched.interval_days) for f, lo in zip(first, last)]
    counts = np.array([len(t) for t in taus])
    out = pd.DataFrame(
        {
            "ps_id": np.repeat(plots["ps_id"].to_numpy(), counts),
            "issue_idx": np.concatenate([np.arange(c) for c in counts]),
            "tau_day": np.concatenate(taus).astype(int),
        }
    )
    bloom = np.repeat(plots["bloom_date"].to_numpy(), counts)
    out["issue_date"] = bloom + pd.to_timedelta(out["tau_day"], unit="D").to_numpy()
    confirmed = np.repeat(plots["bloom_available_from"].to_numpy(), counts)
    if (out["issue_date"].to_numpy() < confirmed).any():
        raise ValueError("an issue date falls before the bloom date is confirmed")
    return out
