"""Noisy, dated observations (ARCH.md §3.5).

Schedules (sample days, dropout, grower harvest) come only from bloom, variety group and
their own random streams, so they never depend on the hidden maturity point or t*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytorch_agro.config import SynthConfig
from pytorch_agro.synth.maturation import TrueCurves
from pytorch_agro.synth.rng import stream


def grower_harvest_day(cfg: SynthConfig, groups: np.ndarray) -> np.ndarray:
    o = cfg.observation
    rng = stream(cfg.seed, "grower_harvest")
    base = np.array([o.grower_harvest_days[g] for g in groups], dtype=float)
    return np.clip(np.round(base + rng.normal(0.0, o.grower_harvest_sd, len(groups))), 1, cfg.season_days).astype(int)


def sample_schedule(cfg: SynthConfig, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled sample days (N, K) since bloom (-1 = beyond the season) and visit mask (N, K)."""
    o = cfg.observation
    rng = stream(cfg.seed, "sample_schedule")
    n = len(groups)
    k_max = (cfg.season_days - min(o.first_sample_offset.values())) // o.interval_days + 1
    jitter = rng.integers(-o.jitter_days, o.jitter_days + 1, size=(n, k_max))
    visited = rng.random((n, k_max)) >= o.dropout
    first = np.array([o.first_sample_offset[g] for g in groups])
    days = first[:, None] + o.interval_days * np.arange(k_max)[None, :] + jitter
    in_season = (np.arange(k_max)[None, :] * o.interval_days + first[:, None]) <= cfg.season_days
    days = np.where(in_season, np.clip(days, 1, cfg.season_days), -1)
    return days, visited & in_season


def observe_samples(
    cfg: SynthConfig,
    ps: pd.DataFrame,
    curves: TrueCurves,
    bloom_dates: pd.Series,
    sample_days: np.ndarray,
    visited: np.ndarray,
    harvest_day: np.ndarray | None,
    key: str = "0",
) -> pd.DataFrame:
    """`key` names the chunk, so each chunk of plot-seasons gets its own random streams."""
    o = cfg.observation
    noise = stream(cfg.seed, "sample_noise", key)
    trees_rng = stream(cfg.seed, "marked_trees", key)
    lab_rng = stream(cfg.seed, "lab_delay", key)
    n, k_max = sample_days.shape
    rows = np.arange(n)

    # Marked trees: follow each tree's fruit through every scheduled date (visited or not), so the
    # counts stay consistent over time. Dropped fruit is counted at the next actual visit.
    n_trees = o.marked_trees
    load = ps["_fruits_per_tree"].to_numpy()
    r = o.tree_load_dispersion
    on_tree = trees_rng.negative_binomial(r, r / (r + load[:, None]), size=(n, n_trees)).astype(np.int64)
    prev_ret = np.ones(n)
    on_ground = np.zeros((n, n_trees), dtype=np.int64)

    if harvest_day is not None:
        visited = visited & (sample_days <= harvest_day[:, None])

    out: list[pd.DataFrame] = []
    for k in range(k_max):
        valid = sample_days[:, k] >= 0
        d = np.where(valid, sample_days[:, k], 0)
        ret = curves.retention[rows, d].astype(float)
        p_keep = np.where(valid, np.clip(ret / np.maximum(prev_ret, 1e-9), 0.0, 1.0), 1.0)
        survivors = trees_rng.binomial(on_tree, p_keep[:, None])
        on_ground += trees_rng.binomial(on_tree - survivors, o.drop_detect_prob)
        on_tree = survivors
        prev_ret = np.where(valid, ret, prev_ret)

        v = visited[:, k]
        counted = np.round(on_tree * (1.0 + noise.normal(0.0, o.count_rel_sd, on_tree.shape)))
        drop_count = on_ground.sum(1)
        on_ground[v] = 0  # collected at the visit

        w = curves.weight_g[rows, d] * np.exp(noise.normal(0.0, o.weight_rel_sd, n))
        j = curves.juice_frac[rows, d] + noise.normal(0.0, o.juice_sd, n)
        b = curves.brix[rows, d] + noise.normal(0.0, o.brix_sd, n)
        a = np.maximum(curves.acid[rows, d] + noise.normal(0.0, o.acid_sd, n), 0.05)
        delay = lab_rng.integers(o.lab_delay_days[0], o.lab_delay_days[1] + 1, size=n)

        if not v.any():
            continue
        sel = np.flatnonzero(v)
        sample_date = bloom_dates.to_numpy()[sel] + pd.to_timedelta(d[sel], unit="D")
        frame = pd.DataFrame(
            {
                "ps_id": ps["ps_id"].to_numpy()[sel],
                "sample_idx": k,
                "day": d[sel],
                "sample_date": sample_date,
                "available_from": sample_date + pd.to_timedelta(delay[sel], unit="D"),
                "weight_g": w[sel],
                "juice_frac": j[sel],
                "brix": b[sel],
                "acid": a[sel],
                "fruit_count_mean": counted[sel].mean(1),
                "fruit_drop_count": drop_count[sel].astype(float),
                "n_marked_trees": n_trees,
            }
        )
        out.append(frame)

    samples = pd.concat(out, ignore_index=True).sort_values(["ps_id", "day"], ignore_index=True)
    value_cols = ["weight_g", "juice_frac", "brix", "acid", "fruit_count_mean", "fruit_drop_count"]
    missing = noise.random((len(samples), len(value_cols))) < o.missing_value_rate
    for i, c in enumerate(value_cols):
        samples.loc[missing[:, i], c] = np.nan
    if not cfg.observe_retention:
        samples[["fruit_count_mean", "fruit_drop_count"]] = np.nan
        samples["n_marked_trees"] = 0
    return samples


def observe_static(cfg: SynthConfig, ps: pd.DataFrame, bloom_dates: pd.Series) -> pd.DataFrame:
    """Plot-season measurements with their availability dates."""
    o = cfg.observation
    rng = stream(cfg.seed, "static_obs")
    n = len(ps)
    year = ps["crop_year"].astype(str)
    leaf_sampled = pd.to_datetime(year + "-" + o.leaf_sample_month_day)
    leaf_delay = rng.integers(o.leaf_lab_delay_days[0], o.leaf_lab_delay_days[1] + 1, size=n)
    return pd.DataFrame(
        {
            "leaf_n_g_kg": ps["_leaf_n"].to_numpy() + rng.normal(0.0, o.leaf_n_obs_sd, n),
            "leaf_n_available_from": leaf_sampled + pd.to_timedelta(leaf_delay, unit="D"),
            "hlb_incidence": np.clip(ps["_hlb"].to_numpy() + rng.normal(0.0, o.hlb_obs_sd, n), 0.0, 1.0),
            "hlb_available_from": pd.to_datetime(year + "-" + o.hlb_survey_month_day),
            "cvc_incidence": ps["_cvc"].to_numpy(),
            "crop_load_fruits_per_tree": ps["_fruits_per_tree"].to_numpy()
            * np.exp(rng.normal(0.0, o.crop_load_rel_sd, n)),
            "crop_load_available_from": bloom_dates + pd.to_timedelta(o.crop_load_offset_days, unit="D"),
            "bloom_available_from": bloom_dates + pd.to_timedelta(cfg.phenology.bloom_confirm_days, unit="D"),
        },
        index=ps.index,
    )
