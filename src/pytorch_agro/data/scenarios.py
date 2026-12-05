"""Weather as known at an issue date: observed up to the day before, then a scenario (ARCH.md §1.4).

Scenarios are computed *as of* the issue date. Day t after the issue is filled from the same
farm's weather on the same calendar day k years earlier, with k in `analog_year_offsets`
(minimum 2). Because a crop window is shorter than two years, every source date lies before
bloom, and so before the issue date. Changing the real weather after the issue date therefore
cannot change any input.

- "climatology": the mean over all k, smoothed with a centered moving average.
- an int k: one analog year (used for uncertainty and as training augmentation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pytorch_agro.config import DataConfig
from pytorch_agro.data.schema import WEATHER_VARS

Scenario = str | int  # "climatology" or an analog-year offset k


@dataclass(frozen=True)
class ComposedWeather:
    values: np.ndarray  # (P + D, V) days -P..season_days since bloom
    observed: np.ndarray  # (P + D,) bool, True where the real weather was known at the issue date
    max_source_index: int  # latest weather-date index read for this item (for leakage audits)


class WeatherStore:
    def __init__(self, weather: pd.DataFrame):
        weather = weather.sort_values(["farm_id", "date"], ignore_index=True)
        self.farm_ids = weather["farm_id"].unique()
        self.farm_index = {f: i for i, f in enumerate(self.farm_ids)}
        self.dates = pd.DatetimeIndex(weather.loc[weather["farm_id"] == self.farm_ids[0], "date"])
        F, T = len(self.farm_ids), len(self.dates)
        if len(weather) != F * T:
            raise ValueError("weather must hold one complete daily series per farm")
        self.values = np.stack([weather[v].to_numpy(np.float32).reshape(F, T) for v in WEATHER_VARS], axis=-1)
        self._shift: dict[int, np.ndarray] = {}

    @property
    def start(self) -> pd.Timestamp:
        return self.dates[0]

    def index_of(self, date) -> int:
        return int((pd.Timestamp(date) - self.dates[0]).days)

    def shift_index(self, k: int) -> np.ndarray:
        """For each weather date, the index of the same calendar day k years earlier (-1 if before the start)."""
        if k not in self._shift:
            shifted = self.dates - pd.DateOffset(years=k)
            idx = (shifted - self.dates[0]).days.to_numpy()
            self._shift[k] = np.where(idx >= 0, idx, -1)
        return self._shift[k]

    def with_values(self, values: np.ndarray) -> WeatherStore:
        """A copy with replaced values (used by the invariance tests)."""
        clone = object.__new__(WeatherStore)
        clone.__dict__.update(self.__dict__)
        clone.values = values
        clone._shift = self._shift
        return clone

    def compose(
        self,
        farm_id: str,
        bloom_date,
        issue_date,
        scenario: Scenario,
        cfg: DataConfig,
        season_days: int,
    ) -> ComposedWeather:
        if cfg.scenarios is None or cfg.features is None:
            raise ValueError("data config needs scenarios and features sections")
        f = self.farm_index[farm_id]
        P = cfg.features.pre_bloom_days
        idx = self.index_of(bloom_date) - P + np.arange(P + season_days + 1)
        if idx[0] < 0 or idx[-1] >= len(self.dates):
            raise ValueError("weather does not cover this crop window")
        last_known = self.index_of(issue_date) - 1  # weather for day d is available on d + 1
        observed = idx <= last_known

        future = idx[~observed]
        values = self.values[f, idx].copy()
        max_source = int(idx[observed].max()) if observed.any() else -1
        if future.size:
            fill, src = self._scenario_values(f, future, scenario, cfg)
            values[~observed] = fill
            max_source = max(max_source, src)
        return ComposedWeather(values=values, observed=observed, max_source_index=max_source)

    def _scenario_values(self, f: int, future: np.ndarray, scenario: Scenario, cfg: DataConfig) -> tuple[np.ndarray, int]:
        assert cfg.scenarios is not None
        if scenario == "climatology":
            h = cfg.scenarios.climatology_smooth_days // 2
            ext = np.arange(future[0] - h, future[-1] + h + 1)
            stack = []
            src_max = -1
            for k in cfg.scenarios.offsets:
                src = self.shift_index(k)[ext]
                if (src < 0).any():
                    raise ValueError(f"not enough weather history for a {k}-year analog")
                stack.append(self.values[f, src])
                src_max = max(src_max, int(src.max()))
            mean = np.mean(stack, axis=0)
            kernel = np.ones(2 * h + 1) / (2 * h + 1)
            smooth = np.stack([np.convolve(mean[:, v], kernel, mode="valid") for v in range(mean.shape[1])], axis=1)
            return smooth.astype(np.float32), src_max
        k = int(scenario)
        if k not in cfg.scenarios.offsets:
            raise ValueError(f"analog offset {k} is outside {cfg.scenarios.analog_year_offsets}")
        src = self.shift_index(k)[future]
        if (src < 0).any():
            raise ValueError(f"not enough weather history for a {k}-year analog")
        return self.values[f, src], int(src.max())
