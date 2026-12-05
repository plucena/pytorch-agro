"""Daily weather: one continuous dated series per farm (ARCH.md §3.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from pytorch_agro.config import SynthConfig
from pytorch_agro.synth.rng import stream

DRY_SEASON_MONTHS = (5, 6, 7, 8, 9)
VARIABLES = ("tmin", "tmax", "tmean", "rain_mm", "rh_pct", "rs_mj_m2", "et0_mm")


@dataclass(frozen=True)
class FarmWeather:
    dates: pd.DatetimeIndex
    farm_ids: np.ndarray
    tmin: np.ndarray  # (F, T) float32, degC
    tmax: np.ndarray
    tmean: np.ndarray
    rain_mm: np.ndarray
    rh_pct: np.ndarray
    rs_mj_m2: np.ndarray
    et0_mm: np.ndarray

    def date_index(self, date: pd.Timestamp) -> int:
        return int((pd.Timestamp(date) - self.dates[0]).days)

    def to_frame(self) -> pd.DataFrame:
        F, T = self.tmean.shape
        data = {
            "farm_id": np.repeat(self.farm_ids, T),
            "date": np.tile(self.dates.values, F),
        }
        for v in VARIABLES:
            data[v] = getattr(self, v).reshape(-1)
        return pd.DataFrame(data)


def extraterrestrial_radiation(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """FAO-56 Ra in MJ m-2 day-1, shape (F, T)."""
    phi = np.deg2rad(lat_deg)[:, None]
    j = doy[None, :].astype(float)
    dr = 1.0 + 0.033 * np.cos(2 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )


def _ar1(rng: np.random.Generator, n: int, T: int, phi: float, sigma: float) -> np.ndarray:
    out = np.empty((n, T))
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - phi**2), size=(n, T))
    out[:, 0] = rng.normal(0.0, sigma, size=n)
    for t in range(1, T):
        out[:, t] = phi * out[:, t - 1] + eps[:, t]
    return out


def generate_weather(cfg: SynthConfig, farms: pd.DataFrame) -> FarmWeather:
    w = cfg.weather
    rng = stream(cfg.seed, "weather")
    dates = pd.date_range(cfg.weather_dates[0], cfg.weather_dates[1], freq="D")
    T = len(dates)
    F = len(farms)
    doy = dates.day_of_year.to_numpy()
    month = dates.month.to_numpy()
    year = dates.year.to_numpy()

    regions = sorted(cfg.regions)
    reg_idx = np.array([regions.index(r) for r in farms["region"]])
    reg = [cfg.regions[r] for r in farms["region"]]
    lat = farms["lat"].to_numpy()
    south = np.abs(lat) - 19.0

    # --- temperature
    t0 = (
        w.base_temp_sea_level
        - w.lat_gradient * south
        - w.lapse_rate * farms["altitude_m"].to_numpy()
        + np.array([r.temp_offset for r in reg])
    )
    amp = w.temp_amplitude + w.temp_amplitude_lat * south
    seasonal = t0[:, None] + amp[:, None] * np.cos(2 * np.pi * (doy[None, :] - 20) / 365.25)

    years = np.arange(year.min(), year.max() + 1)
    shifts = np.clip(rng.normal(0, w.year_shift_sigma, len(years)), -w.year_shift_max, w.year_shift_max)
    mid_year = np.array([(pd.Timestamp(f"{y}-07-01") - dates[0]).days for y in years])
    year_shift = np.interp(np.arange(T), mid_year, shifts)

    rho = w.regional_corr
    anomaly = np.sqrt(rho) * _ar1(rng, len(regions), T, w.temp_ar_phi, w.temp_ar_sigma)[reg_idx] + np.sqrt(
        1 - rho
    ) * _ar1(rng, F, T, w.temp_ar_phi, w.temp_ar_sigma)
    tmean = seasonal + year_shift[None, :] + anomaly

    # --- rain: two-state Markov occurrence (regionally correlated) + gamma amounts
    mi = month - 1
    dry_month = np.isin(month, DRY_SEASON_MONTHS)
    days_in_month = dates.days_in_month.to_numpy()
    rain_factor = np.array([r.rain_factor for r in reg])[:, None]
    dry_factor = np.where(dry_month[None, :], np.array([r.dry_season_rain_factor for r in reg])[:, None], 1.0)
    year_rain = rng.lognormal(0.0, w.year_rain_sigma, size=(len(regions), len(years)))
    year_factor = year_rain[reg_idx][:, year - years[0]]

    pi = np.clip(np.asarray(w.monthly_wet_frac)[mi][None, :] * np.sqrt(dry_factor), 0.02, 0.9)
    total = np.asarray(w.monthly_rain_mm)[mi][None, :] * rain_factor * dry_factor * year_factor
    mean_amount = total / (days_in_month[None, :] * pi)
    p_ww = pi + w.wet_persistence * (1.0 - pi)
    p_wd = (1.0 - p_ww) * pi / (1.0 - pi)

    z_reg = rng.normal(size=(len(regions), T))
    z_loc = rng.normal(size=(F, T))
    u = ndtr(np.sqrt(rho) * z_reg[reg_idx] + np.sqrt(1 - rho) * z_loc)
    wet = np.zeros((F, T), dtype=bool)
    wet[:, 0] = u[:, 0] < pi[:, 0]
    for t in range(1, T):
        p = np.where(wet[:, t - 1], p_ww[:, t], p_wd[:, t])
        wet[:, t] = u[:, t] < p
    amounts = rng.gamma(w.gamma_shape, mean_amount / w.gamma_shape)
    rain = np.where(wet, amounts, 0.0)

    # --- derived variables
    dryness = (1.0 + np.cos(2 * np.pi * (doy - 200) / 365.25)) / 2.0  # 1 in mid-July
    dtr = np.clip(w.dtr_base + w.dtr_dry_season * dryness[None, :] + w.dtr_wet_day * wet, 4.0, 18.0)
    tmax = tmean + dtr / 2.0
    tmin = tmean - dtr / 2.0
    rh = np.clip(75.0 + 12.0 * wet - 15.0 * dryness[None, :] + rng.normal(0, 4, (F, T)), 25.0, 100.0)
    ra = extraterrestrial_radiation(lat, doy)
    rs = np.minimum(0.16 * np.sqrt(dtr) * ra, 0.75 * ra)
    et0 = np.maximum(0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(dtr), 0.0)

    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return FarmWeather(
        dates=dates,
        farm_ids=farms["farm_id"].to_numpy(),
        tmin=f32(tmin),
        tmax=f32(tmax),
        tmean=f32(tmean),
        rain_mm=f32(rain),
        rh_pct=f32(rh),
        rs_mj_m2=f32(rs),
        et0_mm=f32(et0),
    )
