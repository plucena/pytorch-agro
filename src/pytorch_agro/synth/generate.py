"""Run the whole synthetic generator and write the dataset (ARCH.md §3.7)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from pytorch_agro.config import DataConfig, ProcessorConfig, SynthConfig
from pytorch_agro.data.splits import assign_cohorts, label_plot_seasons, splits_payload, write_splits
from pytorch_agro.decision.rule import decide, objective_values
from pytorch_agro.synth.maturation import simulate_curves
from pytorch_agro.synth.observe import grower_harvest_day, observe_samples, observe_static, sample_schedule
from pytorch_agro.synth.phenology import farm_bloom_index, plot_bloom_index
from pytorch_agro.synth.sites import make_farms, make_plot_seasons, make_plots
from pytorch_agro.synth.weather import generate_weather

CHUNK = 2000
CURVE_COLUMNS = ("gdd", "weight_g", "juice_frac", "brix", "acid", "retention")

PLOT_COLUMNS = [
    "ps_id", "plot_id", "farm_id", "crop_year", "region", "lat", "lon", "altitude_m",
    "sand_pct", "clay_pct", "organic_matter_g_dm3", "ph_cacl2", "cec_mmolc_dm3", "p_mg_dm3",
    "k_mmolc_dm3", "soil_n_mg_kg", "variety", "variety_group", "rootstock", "planting_year",
    "tree_age", "trees_per_ha", "irrigated", "n_applied_kg_ha", "n_splits",
]  # fmt: skip


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, or -1 if the row has none."""
    return np.where(mask.any(axis=1), np.argmax(mask, axis=1), -1)


def generate(
    cfg: SynthConfig,
    processor: ProcessorConfig,
    data_cfg: DataConfig,
    out_root: Path,
    sanity_plots: bool = False,
) -> Path:
    t0 = time.time()
    out = Path(out_root) / cfg.version / cfg.variant
    out.mkdir(parents=True, exist_ok=True)

    farms = make_farms(cfg)
    plots = make_plots(cfg, farms)
    weather = generate_weather(cfg, farms)
    ps = make_plot_seasons(cfg, farms, plots)
    ps = ps.merge(farms.drop(columns=[c for c in farms if c.startswith("_")]), on="farm_id", how="left")

    years = list(range(cfg.crop_years[0], cfg.crop_years[1] + 1))
    farm_bloom = farm_bloom_index(weather, years, cfg.phenology)
    ps["bloom_idx"] = plot_bloom_index(
        cfg, farm_bloom, ps["farm_idx"].to_numpy(), ps["crop_year"].to_numpy() - years[0], ps["irrigated"].to_numpy()
    )
    if ps["bloom_idx"].min() < 6 or ps["bloom_idx"].max() + cfg.season_days >= len(weather.dates):
        raise ValueError("weather_dates do not cover every crop window; extend weather_dates")
    bloom_dates = pd.Series(weather.dates[ps["bloom_idx"].to_numpy()], index=ps.index, name="bloom_date")

    groups = ps["variety_group"].to_numpy()
    sample_days, visited = sample_schedule(cfg, groups)
    harvest = grower_harvest_day(cfg, groups) if cfg.observation.harvest_censored else None

    # --- curves, season-level oracle and samples, chunk by chunk
    season_proc = processor.model_copy(update={"booking_lead_days": 0})
    all_days = np.arange(cfg.season_days + 1)
    keep = all_days >= cfg.curve_start_day
    truth_parts, sample_parts = [], []
    writer: pq.ParquetWriter | None = None
    for i, start in enumerate(range(0, len(ps), CHUNK)):
        chunk = ps.iloc[start : start + CHUNK]
        curves = simulate_curves(cfg, chunk, farms, weather)
        dec = decide(curves.as_dict(), curves.fruits_per_ha, all_days, np.zeros(len(chunk), int), season_proc)
        J = objective_values(curves.as_dict(), curves.fruits_per_ha, processor)
        truth_parts.append(
            pd.DataFrame(
                {
                    "ps_id": chunk["ps_id"].to_numpy(),
                    "maturity_gdd": curves.maturity_gdd,
                    "leaf_n_true": chunk["_leaf_n"].to_numpy(),
                    "hlb_true": chunk["_hlb"].to_numpy(),
                    "fruits_per_tree_true": chunk["_fruits_per_tree"].to_numpy(),
                    "fruits_per_ha": curves.fruits_per_ha,
                    "water_stress": curves.water_stress,
                    "season_t_star_day": dec.day,
                    "season_status": dec.status,
                    "season_j_star": dec.value,
                    "season_j_max_unconstrained": J.max(axis=1),
                    "maturity_day": _first_true(curves.gdd >= curves.maturity_gdd[:, None]),
                }
            )
        )
        sample_parts.append(
            observe_samples(
                cfg,
                chunk,
                curves,
                bloom_dates.loc[chunk.index],
                sample_days[start : start + CHUNK],
                visited[start : start + CHUNK],
                None if harvest is None else harvest[start : start + CHUNK],
                key=str(i),
            )
        )
        n = len(chunk)
        table = pa.table(
            {
                "ps_id": np.repeat(chunk["ps_id"].to_numpy(), keep.sum()),
                "day": np.tile(all_days[keep], n).astype(np.int16),
                **{c: getattr(curves, c)[:, keep].reshape(-1) for c in CURVE_COLUMNS},
            }
        )
        if writer is None:
            writer = pq.ParquetWriter(out / "curves.parquet", table.schema)
        writer.write_table(table)
    assert writer is not None
    writer.close()

    truth = pd.concat(truth_parts, ignore_index=True)
    samples = pd.concat(sample_parts, ignore_index=True)

    # --- plot-season table (observable fields only) and splits
    static = observe_static(cfg, ps, bloom_dates)
    plots_out = pd.concat([ps[PLOT_COLUMNS], bloom_dates, static], axis=1)
    plots_out["grower_harvest_date"] = (
        bloom_dates + pd.to_timedelta(harvest, unit="D") if harvest is not None else pd.NaT
    )
    farm_cohort = assign_cohorts(farms, data_cfg, cfg.seed)
    plots_out = label_plot_seasons(plots_out, farm_cohort, data_cfg)

    plots_out.to_parquet(out / "plots.parquet", index=False)
    truth.to_parquet(out / "truth.parquet", index=False)
    samples.to_parquet(out / "samples.parquet", index=False)
    weather.to_frame().to_parquet(out / "weather.parquet", index=False)
    write_splits(out / "splits.json", splits_payload(farm_cohort, data_cfg))
    (out / "config_resolved.yaml").write_text(
        yaml.safe_dump({"synth": cfg.model_dump(mode="json"), "processor": processor.model_dump(mode="json")},
                       sort_keys=False),
        encoding="utf-8",
    )  # fmt: skip

    from pytorch_agro.synth.report import write_data_card

    write_data_card(out, cfg, plots_out, truth, samples, weather, elapsed_s=time.time() - t0)
    if sanity_plots:
        from pytorch_agro.synth.report import write_sanity_plots

        write_sanity_plots(out, cfg, processor, plots_out, truth)
    return out
