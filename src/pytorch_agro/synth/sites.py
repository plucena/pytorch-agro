"""Farms (location, soil), plots (variety, rootstock, management) and plot-seasons (ARCH.md §3.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytorch_agro.config import SynthConfig
from pytorch_agro.synth.rng import stream


def _choice_by_share(rng: np.random.Generator, shares: dict[str, float], size: int) -> np.ndarray:
    names = list(shares)
    p = np.array([shares[n] for n in names], dtype=float)
    return rng.choice(names, size=size, p=p / p.sum())


def make_farms(cfg: SynthConfig) -> pd.DataFrame:
    rng = stream(cfg.seed, "farms")
    n = cfg.n_farms
    region = _choice_by_share(rng, {k: r.share for k, r in cfg.regions.items()}, n)
    lat = np.empty(n)
    lon = np.empty(n)
    alt = np.empty(n)
    for name, r in cfg.regions.items():
        m = region == name
        k = int(m.sum())
        lat[m] = rng.uniform(*r.lat, size=k)
        lon[m] = rng.uniform(*r.lon, size=k)
        alt[m] = rng.uniform(*r.alt, size=k)

    soil = stream(cfg.seed, "soil")
    sand = 50.0 + 40.0 * soil.beta(2.0, 2.0, size=n)
    silt = soil.uniform(5.0, 15.0, size=n)
    clay = np.clip(100.0 - sand - silt, 3.0, None)
    om = np.clip(35.0 - 0.25 * (sand - 50.0) + soil.normal(0, 3, n), 8.0, 45.0)
    soil_n = np.clip(8.0 + 0.4 * om + soil.normal(0, 4, n), 3.0, 45.0)

    hlb = stream(cfg.seed, "hlb_farm")
    reg_init = np.array([cfg.regions[r].hlb_initial for r in region])
    reg_growth = np.array([cfg.regions[r].hlb_growth for r in region])

    return pd.DataFrame(
        {
            "farm_id": [f"F{i:04d}" for i in range(n)],
            "region": region,
            "lat": lat,
            "lon": lon,
            "altitude_m": alt,
            "sand_pct": sand,
            "clay_pct": clay,
            "organic_matter_g_dm3": om,
            "ph_cacl2": np.clip(soil.normal(5.6, 0.35, n), 4.6, 6.6),
            "cec_mmolc_dm3": np.clip(30.0 + 1.2 * clay + soil.normal(0, 8, n), 20.0, 120.0),
            "p_mg_dm3": np.clip(soil.lognormal(np.log(20.0), 0.5, n), 3.0, 120.0),
            "k_mmolc_dm3": np.clip(soil.lognormal(np.log(2.0), 0.4, n), 0.5, 6.0),
            "soil_n_mg_kg": soil_n,
            # hidden farm-level drivers (kept out of the model's inputs)
            "_hlb0": np.clip(reg_init * hlb.lognormal(0.0, 0.6, n), 0.0, 0.5),
            "_hlb_growth": reg_growth * hlb.lognormal(0.0, 0.3, n),
            "_hlb_removal": hlb.uniform(*cfg.management.hlb_removal_eff, size=n),
        }
    )


def make_plots(cfg: SynthConfig, farms: pd.DataFrame) -> pd.DataFrame:
    rng = stream(cfg.seed, "plots")
    lo, hi = cfg.plots_per_farm
    counts = rng.integers(lo, hi + 1, size=len(farms))
    farm_idx = np.repeat(np.arange(len(farms)), counts)
    n = len(farm_idx)
    within = np.concatenate([np.arange(c) for c in counts])

    variety = _choice_by_share(rng, {k: v.share for k, v in cfg.varieties.items()}, n)
    rootstock = _choice_by_share(rng, {k: r.share for k, r in cfg.rootstocks.items()}, n)
    planting = rng.integers(cfg.planting_years[0], cfg.planting_years[1] + 1, size=n)
    density = np.clip(350.0 + 15.0 * (planting - 1990) + rng.normal(0, 60, n), 300.0, 900.0)
    region = farms["region"].to_numpy()[farm_idx]
    irrigated_share = np.array([cfg.regions[r].irrigated_share for r in region])
    m = cfg.management

    return pd.DataFrame(
        {
            "plot_id": [f"{farms['farm_id'].iat[f]}-P{j}" for f, j in zip(farm_idx, within)],
            "farm_idx": farm_idx,
            "farm_id": farms["farm_id"].to_numpy()[farm_idx],
            "variety": variety,
            "variety_group": [cfg.varieties[v].group for v in variety],
            "rootstock": rootstock,
            "planting_year": planting,
            "trees_per_ha": np.round(density),
            "irrigated": rng.random(n) < irrigated_share,
            "n_splits": rng.integers(m.n_splits[0], m.n_splits[1] + 1, size=n),
            "_n_base": rng.uniform(*m.n_applied_kg_ha, size=n),
            "_cvc": rng.beta(1.0, 1.0 / m.cvc_mean - 1.0, size=n),
            "_hlb_plot_factor": rng.lognormal(0.0, 0.3, n),
        }
    )


def make_plot_seasons(cfg: SynthConfig, farms: pd.DataFrame, plots: pd.DataFrame) -> pd.DataFrame:
    """Year-by-year management state: N applied, leaf N, HLB progression, crop load."""
    rng = stream(cfg.seed, "plot_seasons")
    m = cfg.management
    years = range(cfg.crop_years[0], cfg.crop_years[1] + 1)
    age_lo, age_hi = cfg.tree_age_range
    rows: list[dict] = []

    for p in plots.to_dict("records"):
        farm = farms.iloc[p["farm_idx"]]
        var = cfg.varieties[p["variety"]]
        rs = cfg.rootstocks[p["rootstock"]]
        hlb = float(np.clip(farm["_hlb0"] * p["_hlb_plot_factor"], 0.0, m.hlb_max))
        r_eff = farm["_hlb_growth"] - 0.3 * farm["_hlb_removal"]
        prev_rel = 1.0
        for year in years:
            age = year - int(p["planting_year"])
            n_applied = max(0.0, p["_n_base"] + rng.normal(0.0, m.n_year_sd))
            leaf_n = (
                m.leaf_n_base
                + m.leaf_n_per_kg_n * n_applied
                + m.leaf_n_per_soil_n * farm["soil_n_mg_kg"]
                + rng.normal(0.0, m.leaf_n_sd)
            )
            age_factor = float(np.clip((age - 2) / 8.0, 0.05, 1.0))
            expected = var.fruits_per_tree * rs.load_factor * age_factor * (1.0 - 0.3 * hlb)
            rel = float(np.exp(rng.normal(0.0, m.load_year_sd)) * (1.0 - m.alternate_bearing * (prev_rel - 1.0)))
            rel = float(np.clip(rel, 0.3, 1.8))
            if age_lo <= age <= age_hi:
                rows.append(
                    {
                        "plot_id": p["plot_id"],
                        "crop_year": year,
                        "tree_age": age,
                        "n_applied_kg_ha": n_applied,
                        "_leaf_n": leaf_n,
                        "_hlb": hlb,
                        "_fruits_per_tree": expected * rel,
                    }
                )
            prev_rel = rel
            hlb = float(np.clip(hlb + r_eff * hlb * (1.0 - hlb) + 0.002, 0.0, m.hlb_max))

    ps = pd.DataFrame(rows).merge(plots, on="plot_id", how="left")
    ps.insert(0, "ps_id", [f"{pid}-{y}" for pid, y in zip(ps["plot_id"], ps["crop_year"])])
    return ps.reset_index(drop=True)
