"""Bloom dates (ARCH.md §3.3) and growing degree-days."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytorch_agro.config import PhenologyCfg, SynthConfig
from pytorch_agro.synth.rng import stream
from pytorch_agro.synth.weather import FarmWeather


def daily_gdd(tmean: np.ndarray, cfg: PhenologyCfg) -> np.ndarray:
    return np.clip(np.minimum(tmean, cfg.gdd_cap) - cfg.gdd_base, 0.0, None)


def _rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Sum over the `window` days ending on each day (inclusive), along the last axis."""
    c = np.cumsum(x, axis=-1, dtype=float)
    out = c.copy()
    out[..., window:] = c[..., window:] - c[..., :-window]
    return out


def farm_bloom_index(weather: FarmWeather, crop_years: list[int], cfg: PhenologyCfg) -> np.ndarray:
    """Weather-date index of the main bloom per farm and crop year, shape (F, Y).

    Bloom = the rain trigger after the dry winter + bloom_lag_days.
    """
    rain = weather.rain_mm
    rain_window = _rolling_sum(rain, cfg.trigger_window_days)
    dry = (rain < cfg.dry_day_mm).astype(float)
    dry_before = np.zeros_like(dry)
    dry_before[:, 1:] = _rolling_sum(dry, cfg.dry_lookback_days)[:, :-1]  # days strictly before
    triggered = rain_window > cfg.trigger_rain_mm
    after_dry = triggered & (dry_before >= cfg.dry_days_required)

    F = rain.shape[0]
    out = np.empty((F, len(crop_years)), dtype=int)
    for j, y in enumerate(crop_years):
        start = weather.date_index(pd.Timestamp(f"{y}-{cfg.bloom_earliest}"))
        fallback = weather.date_index(pd.Timestamp(f"{y}-{cfg.fallback_earliest}"))
        default = weather.date_index(pd.Timestamp(f"{y}-{cfg.default_bloom}"))
        for f in range(F):
            hit = np.flatnonzero(after_dry[f, start:default])
            if hit.size:
                out[f, j] = start + hit[0]
                continue
            hit = np.flatnonzero(triggered[f, fallback:default])
            out[f, j] = fallback + hit[0] if hit.size else default
    return out + cfg.bloom_lag_days


def plot_bloom_index(
    cfg: SynthConfig, farm_bloom: np.ndarray, farm_idx: np.ndarray, year_idx: np.ndarray, irrigated: np.ndarray
) -> np.ndarray:
    """Plot-level bloom = farm trigger + plot noise; irrigated plots bloom earlier and more spread."""
    p = cfg.phenology
    rng = stream(cfg.seed, "bloom")
    n = len(farm_idx)
    noise = np.clip(np.round(rng.normal(0.0, p.plot_noise_sd, n)), -p.plot_noise_max, p.plot_noise_max)
    advance = rng.integers(p.irrigated_advance_days[0], p.irrigated_advance_days[1] + 1, size=n)
    extra = np.round(rng.normal(0.0, p.irrigated_extra_sd, n))
    shift = noise + np.where(irrigated, -advance + extra, 0)
    return farm_bloom[farm_idx, year_idx] + shift.astype(int)
