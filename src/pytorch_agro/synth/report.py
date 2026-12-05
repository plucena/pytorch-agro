"""DATA_CARD.md and sanity plots for a generated dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_agro.config import ProcessorConfig, SynthConfig
from pytorch_agro.decision.rule import FEASIBLE, objective_values
from pytorch_agro.synth.weather import FarmWeather


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, float | np.floating) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_data_card(
    out: Path,
    cfg: SynthConfig,
    plots: pd.DataFrame,
    truth: pd.DataFrame,
    samples: pd.DataFrame,
    weather: FarmWeather,
    elapsed_s: float,
) -> None:
    df = plots.merge(truth, on="ps_id")
    feasible = df["season_status"] == FEASIBLE

    by_variety = (
        df[feasible]
        .groupby(["variety_group", "variety"])
        .agg(
            n=("ps_id", "size"),
            t_star_p10=("season_t_star_day", lambda s: s.quantile(0.1)),
            t_star_median=("season_t_star_day", "median"),
            t_star_p90=("season_t_star_day", lambda s: s.quantile(0.9)),
            maturity_day_median=("maturity_day", "median"),
            juice_t_ha_median=("season_j_star", lambda s: s.median() / 1000),
        )
        .reset_index()
    )

    wf = weather.to_frame()
    wf["year"] = wf["date"].dt.year
    farm_region = plots.drop_duplicates("farm_id").set_index("farm_id")["region"]
    wf["region"] = wf["farm_id"].map(farm_region)
    full_years = wf[(wf["year"] >= cfg.crop_years[0]) & (wf["year"] <= cfg.crop_years[1])]
    annual = full_years.groupby(["region", "farm_id", "year"]).agg(rain=("rain_mm", "sum"), t=("tmean", "mean"))
    climate = (
        annual.groupby("region")
        .agg(rain_mm_year=("rain", "mean"), rain_mm_sd=("rain", "std"), tmean_c=("t", "mean"))
        .reset_index()
    )
    bloom_month = plots["bloom_date"].dt.month.value_counts(normalize=True).sort_index()

    split_counts = plots.groupby(["split", "cohort"], dropna=False).size().unstack(fill_value=0)

    text = f"""# Data card — synthetic orange maturation dataset

- **Version / variant:** {cfg.version} / {cfg.variant}
- **Seed:** {cfg.seed}
- **Generated in:** {elapsed_s:.0f} s
- **Farms / plots / plot-seasons:** {plots['farm_id'].nunique()} / {plots['plot_id'].nunique()} / {len(plots)}
- **Crop years:** {cfg.crop_years[0]}–{cfg.crop_years[1]}
- **Maturation samples:** {len(samples)} ({len(samples) / len(plots):.1f} per plot-season)
- **Retention observed (fruit counts):** {cfg.observe_retention}
- **Season-level oracle feasible:** {feasible.mean():.1%} of plot-seasons

All data is synthetic. Rules and parameters: `config_resolved.yaml`. Design: plans/ARCH.md §3.

## Files

| File | Content | Used by the model? |
|---|---|---|
| plots.parquet | static plot-season features, bloom date, availability dates, cohort, split | yes, subject to availability dates |
| weather.parquet | one daily series per farm | yes, up to the issue date |
| samples.parquet | noisy maturation samples and fruit counts, with `available_from` | yes, subject to `available_from` |
| truth.parquet | hidden drivers and the season-level best day | **no**: evaluation only |
| curves.parquet | noise-free daily curves from day {cfg.curve_start_day} | **no**: oracle and evaluation only |
| splits.json | farm cohorts, crop-year splits, embargo years | split logic |

## Season-level best day (oracle at bloom, no booking lead), by variety

Days since bloom; feasible plot-seasons only.

{_md_table(by_variety)}

## Climate by region (crop-year span)

{_md_table(climate)}

## Bloom month (share of plot-seasons)

{_md_table(bloom_month.rename("share").reset_index().rename(columns={"bloom_date": "month"}))}

## Plot-seasons per split and cohort

{_md_table(split_counts.reset_index().rename(columns={"split": "split"}).astype({"split": str}))}
"""
    (out / "DATA_CARD.md").write_text(text, encoding="utf-8")


def write_sanity_plots(
    out: Path, cfg: SynthConfig, processor: ProcessorConfig, plots: pd.DataFrame, truth: pd.DataFrame, n: int = 6
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sanity = out / "sanity"
    sanity.mkdir(exist_ok=True)
    df = plots.merge(truth, on="ps_id")
    picks = (
        df[df["season_status"] == FEASIBLE]
        .groupby("variety_group", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), n // 3), random_state=cfg.seed))
    )
    ids = set(picks["ps_id"])
    curves = pd.read_parquet(out / "curves.parquet", filters=[("ps_id", "in", list(ids))])

    panels = [
        ("weight_g", "Fruit weight (g)"),
        ("juice_frac", "Juice fraction"),
        ("brix", "Brix (°Bx)"),
        ("ratio", "Brix / acidity"),
        ("retention", "Retention"),
        ("J", "J: juice kg/ha"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row in picks.itertuples():
        c = curves[curves["ps_id"] == row.ps_id].sort_values("day")
        c = c.assign(ratio=c["brix"] / c["acid"])
        c["J"] = objective_values(
            {k: c[k].to_numpy()[None, :] for k in ["weight_g", "juice_frac", "brix", "acid", "retention"]},
            np.array([row.fruits_per_ha]),
            processor,
        )[0]
        label = f"{row.variety} {row.crop_year} HLB {row.hlb_true:.0%}"
        for ax, (key, title) in zip(axes.flat, panels):
            (line,) = ax.plot(c["day"], c[key], lw=1.2, label=label)
            ax.axvline(row.season_t_star_day, color=line.get_color(), ls=":", lw=0.8)
            ax.set_title(title)
            ax.set_xlabel("days since bloom")
    axes.flat[3].axhline(processor.ratio_min, color="grey", lw=0.8)
    axes.flat[1].axhline(processor.juice_min, color="grey", lw=0.8)
    axes.flat[5].legend(fontsize=7)
    fig.suptitle("Noise-free curves; dotted line = season-level best day")
    fig.tight_layout()
    fig.savefig(sanity / "curves.png", dpi=110)
    plt.close(fig)

    feasible = df[df["season_status"] == FEASIBLE]
    fig, ax = plt.subplots(figsize=(9, 5))
    for variety, g in feasible.groupby("variety"):
        ax.hist(g["season_t_star_day"], bins=40, alpha=0.5, label=variety)
    ax.set_xlabel("best day since bloom")
    ax.set_ylabel("plot-seasons")
    ax.legend()
    fig.tight_layout()
    fig.savefig(sanity / "t_star_hist.png", dpi=110)
    plt.close(fig)
