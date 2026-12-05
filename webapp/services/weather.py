"""A plot-season's observed weather, read through pytorch_agro.

The whole weather file loads once per process (about 1 s): reading it in full is faster than
filtering one farm out of the Parquet file.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings

from pytorch_agro.config import load_data_config
from pytorch_agro.data.features import daily_channels
from pytorch_agro.data.scenarios import WeatherStore
from pytorch_agro.data.schema import DAILY_CHANNELS

SEASON_DAYS = 480


@lru_cache(maxsize=2)
def _store(data_dir: str) -> WeatherStore:
    return WeatherStore(pd.read_parquet(Path(data_dir) / "weather.parquet"))


def season_weather(farm_id: str, bloom_date) -> pd.DataFrame:
    """Daily observed weather and derived channels, days 0..480 since bloom.

    These are the season's real records (a past season being browsed). Forecasts use only the
    weather known at their issue date; that is handled by the model service, not here.
    """
    cfg = load_data_config(settings.DATA_CONFIG)
    store = _store(str(settings.DATA_DIR))
    bloom = pd.Timestamp(bloom_date)
    after_season = bloom + pd.Timedelta(days=SEASON_DAYS + 2)  # every day of the window is observed
    composed = store.compose(farm_id, bloom, after_season, "climatology", cfg, SEASON_DAYS)
    channels = daily_channels(composed, cfg.features, SEASON_DAYS)
    out = pd.DataFrame(channels, columns=list(DAILY_CHANNELS))
    out.insert(0, "day", np.arange(SEASON_DAYS + 1))
    out.insert(1, "date", bloom + pd.to_timedelta(out["day"], unit="D"))
    return out
