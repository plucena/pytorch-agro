"""Daily model channels derived from composed weather (ARCH.md §2).

Derived features for future days are computed from the same scenario the model sees,
never from the weather that actually happened.
"""

from __future__ import annotations

import numpy as np

from pytorch_agro.config import FeatureCfg
from pytorch_agro.data.schema import DAILY_CHANNELS, WEATHER_VARS
from pytorch_agro.data.scenarios import ComposedWeather

_V = {v: i for i, v in enumerate(WEATHER_VARS)}


def daily_channels(w: ComposedWeather, cfg: FeatureCfg, season_days: int) -> np.ndarray:
    """(D, C) channels for days 0..season_days since bloom, in DAILY_CHANNELS order."""
    P = cfg.pre_bloom_days
    x = w.values.astype(np.float64)
    tmean, tmax, rain, et0 = (x[:, _V[k]] for k in ("tmean", "tmax", "rain_mm", "et0_mm"))

    gdd = np.clip(np.minimum(tmean, cfg.gdd_cap) - cfg.gdd_base, 0.0, None)
    deficit = et0 - rain
    hot = (tmax > cfg.hot_day_c).astype(float)
    c = np.cumsum(rain)
    n = cfg.rain_window_days
    rain_window = c.copy()
    rain_window[n:] = c[n:] - c[:-n]

    s = slice(P, P + season_days + 1)
    D = season_days + 1
    out = {
        **{v: x[s, i] for i, v in enumerate(WEATHER_VARS)},
        "gdd": gdd[s],
        "cum_gdd": np.cumsum(gdd[s]),
        "deficit_mm": deficit[s],
        "cum_deficit_mm": np.cumsum(deficit[s]),
        "hot_day": hot[s],
        "cum_hot_days": np.cumsum(hot[s]),
        "rain_window_mm": rain_window[s],
        "observed": w.observed[s].astype(float),
        "day_frac": np.arange(D) / season_days,
    }
    return np.stack([out[ch] for ch in DAILY_CHANNELS], axis=1).astype(np.float32)
