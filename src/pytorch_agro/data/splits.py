"""Farm cohorts × crop-year splits with embargo years (ARCH.md §4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_agro.config import DataConfig
from pytorch_agro.synth.rng import stream

OOD = "OOD"


def assign_cohorts(farms: pd.DataFrame, cfg: DataConfig, seed: int) -> dict[str, str]:
    """Stratified by region, so every cohort covers every region. Farms in the OOD region get OOD."""
    rng = stream(seed, "cohorts")
    names = list(cfg.cohorts)
    shares = np.array([cfg.cohorts[c] for c in names])
    out: dict[str, str] = {}
    for region, group in farms.groupby("region", sort=True):
        ids = group["farm_id"].to_numpy()
        if region == cfg.ood_region:
            out.update({f: OOD for f in ids})
            continue
        ids = ids[rng.permutation(len(ids))]
        bounds = np.round(np.cumsum(shares) * len(ids)).astype(int)
        start = 0
        for name, end in zip(names, bounds):
            out.update({f: name for f in ids[start:end]})
            start = end
    return out


def year_split(crop_year: int, cfg: DataConfig) -> str | None:
    for name, (lo, hi) in cfg.crop_years.items():
        if lo <= crop_year <= hi:
            return name
    return None


def row_split(cohort: str, crop_year: int, cfg: DataConfig) -> str | None:
    """The split a plot-season belongs to, or None if it is unused (embargo, or cohort not allowed)."""
    split = year_split(crop_year, cfg)
    if split is None:
        return None
    if cohort == OOD:
        return "test_ood" if split == "test" else None
    return split if split in cfg.cohort_use[cohort] else None


def splits_payload(farm_cohort: dict[str, str], cfg: DataConfig) -> dict:
    return {
        "farm_cohort": farm_cohort,
        "cohort_use": {k: list(v) for k, v in cfg.cohort_use.items()},
        "crop_years": {k: list(v) for k, v in cfg.crop_years.items()},
        "embargo": list(cfg.embargo),
        "ood_region": cfg.ood_region,
    }


def write_splits(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def label_plot_seasons(plots: pd.DataFrame, farm_cohort: dict[str, str], cfg: DataConfig) -> pd.DataFrame:
    """Return `plots` with `cohort` and `split` columns (split is None for unused rows)."""
    out = plots.copy()
    out["cohort"] = out["farm_id"].map(farm_cohort)
    out["split"] = [row_split(c, y, cfg) for c, y in zip(out["cohort"], out["crop_year"])]
    return out
