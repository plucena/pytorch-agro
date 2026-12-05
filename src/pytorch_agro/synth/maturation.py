"""Noise-free daily maturation curves from bloom to bloom + season_days (ARCH.md §3.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pytorch_agro.config import SynthConfig
from pytorch_agro.synth.phenology import daily_gdd
from pytorch_agro.synth.weather import FarmWeather


def logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class TrueCurves:
    """Arrays of shape (N, D) for days 0..season_days since bloom, plus per-row scalars."""

    gdd: np.ndarray
    weight_g: np.ndarray
    juice_frac: np.ndarray
    brix: np.ndarray
    acid: np.ndarray
    retention: np.ndarray
    maturity_gdd: np.ndarray  # (N,)
    water_stress: np.ndarray  # (N,) share of growth-phase days under water stress
    fruits_per_ha: np.ndarray  # (N,) fruit at set

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "weight_g": self.weight_g,
            "juice_frac": self.juice_frac,
            "brix": self.brix,
            "acid": self.acid,
            "retention": self.retention,
        }


def _window(arr: np.ndarray, farm_idx: np.ndarray, start: np.ndarray, length: int) -> np.ndarray:
    cols = start[:, None] + np.arange(length)[None, :]
    return arr[farm_idx[:, None], cols].astype(float)


def simulate_curves(cfg: SynthConfig, ps: pd.DataFrame, farms: pd.DataFrame, weather: FarmWeather) -> TrueCurves:
    """`ps` needs: farm_idx, bloom_idx, variety, rootstock, tree_age, irrigated, trees_per_ha,
    _leaf_n, _hlb, _fruits_per_tree."""
    m = cfg.maturation
    D = cfg.season_days + 1
    farm_idx = ps["farm_idx"].to_numpy()
    bloom = ps["bloom_idx"].to_numpy()

    tmean = _window(weather.tmean, farm_idx, bloom, D)
    tmax = _window(weather.tmax, farm_idx, bloom, D)
    rain = _window(weather.rain_mm, farm_idx, bloom, D)
    et0 = _window(weather.et0_mm, farm_idx, bloom, D)
    rain_prior = _window(weather.rain_mm, farm_idx, bloom - 6, D + 6)
    c = np.cumsum(rain_prior, axis=1)
    rain7 = c[:, 6:] - np.concatenate([np.zeros((len(ps), 1)), c[:, : D - 1]], axis=1)

    var = [cfg.varieties[v] for v in ps["variety"]]
    rs = [cfg.rootstocks[r] for r in ps["rootstock"]]
    col = lambda xs: np.array(xs, dtype=float)[:, None]  # noqa: E731

    M = col([v.gdd_maturity * r.maturity_factor for v, r in zip(var, rs)])
    G = np.cumsum(daily_gdd(tmean, cfg.phenology), axis=1)
    hlb = col(ps["_hlb"])
    leaf_n = col(ps["_leaf_n"])

    # --- soil water bucket (irrigated plots are topped up when the bucket runs low)
    clay = farms["clay_pct"].to_numpy()[farm_idx]
    cap = m.bucket_base_mm + m.bucket_per_clay_pct * clay
    irrigated = ps["irrigated"].to_numpy()
    S = 0.5 * cap
    rel = np.empty_like(rain)
    for d in range(D):
        S = S + rain[:, d]
        top_up = irrigated & (S < 0.5 * cap)
        S = np.where(top_up, 0.8 * cap, S)
        S = np.clip(S - m.kc * et0[:, d], 0.0, cap)
        rel[:, d] = S / cap
    growth_phase = (G >= m.growth_phase_frac[0] * M) & (G <= m.growth_phase_frac[1] * M)
    stressed = (rel < m.stress_threshold) & growth_phase
    tolerance = np.array([r.drought_tolerance for r in rs])
    water_stress = stressed.sum(1) / np.maximum(growth_phase.sum(1), 1) * (1.0 - 0.5 * tolerance)
    ws = water_stress[:, None]

    # --- fruit weight
    load = col(ps["_fruits_per_tree"])
    f_n = np.clip(1.0 - m.n_curvature * (leaf_n - m.n_opt) ** 2, m.n_floor, 1.0)
    f_load = np.clip((load / col([v.fruits_per_tree for v in var])) ** (-m.load_exponent), 0.8, 1.25)
    young = col(ps["tree_age"].to_numpy() < 6)
    wmax = (
        col([v.wmax_g * r.size_factor for v, r in zip(var, rs)])
        * (1.0 + m.young_tree_size_bonus * young)
        * f_n
        * (1.0 - m.water_stress_coef * ws)
        * f_load
        * (1.0 - m.hlb_weight_coef * hlb)
    )
    growth = logistic((G - m.weight_g50_frac * M) / (m.weight_s_frac * M))
    delta = m.juice_decline_delta_frac * M
    onset = m.weight_loss_onset_frac * M
    dehydration = 1.0 - m.weight_loss_max * np.clip((G - onset) / (m.weight_loss_ramp_frac * M), 0.0, 1.0)
    weight = wmax * growth * dehydration

    # --- juice content
    jpk = col([v.juice_peak for v in var]) * (1.0 - m.juice_stress_coef * ws) - m.juice_hlb_coef * hlb
    rise = m.juice_start + (jpk - m.juice_start) * logistic((G - m.juice_mid_frac * M) / (m.juice_s_frac * M))
    decline = m.juice_decline_rate * np.clip((G - M - delta) / M, 0.0, None)
    juice = np.clip(rise - decline, 0.15, 0.70)

    # --- Brix
    bmax = (
        col([v.brix_max + r.brix_offset for v, r in zip(var, rs)])
        - m.brix_excess_n_coef * np.clip(leaf_n - m.brix_excess_n_threshold, 0.0, None)
        - m.brix_hlb_coef * hlb
    )
    brix = m.brix_start + (bmax - m.brix_start) * logistic((G - m.brix_mid_frac * M) / (m.brix_s_frac * M))
    brix = brix - np.minimum(m.brix_rain_max, m.brix_rain_coef * rain7)

    # --- acidity
    a_inf = col([v.acid_final for v in var]) + m.acid_hlb_coef * hlb
    acid = a_inf + (m.acid_start - a_inf) * np.exp(-m.acid_decay * G / M)

    # --- retention (survival of fruit set)
    post = logistic((G - M) / (m.drop_post_s_frac * M))
    hazard = (m.drop_base + m.drop_post * post) * (1.0 + m.drop_hlb_mult * hlb)
    hazard = hazard + m.drop_hot_day * (tmax > m.hot_day_c) + m.drop_heavy_rain * ((rain > m.heavy_rain_mm) & (G > M))
    cum = np.cumsum(hazard, axis=1) - hazard[:, :1]
    retention = np.exp(-cum)

    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return TrueCurves(
        gdd=f32(G),
        weight_g=f32(weight),
        juice_frac=f32(juice),
        brix=f32(brix),
        acid=f32(acid),
        retention=f32(retention),
        maturity_gdd=M[:, 0],
        water_stress=water_stress,
        fruits_per_ha=ps["trees_per_ha"].to_numpy() * load[:, 0],
    )
