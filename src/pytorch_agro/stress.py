"""Stress tests (ARCH.md §3.6, §6): fit on the reference simulator, score unchanged on every variant.

Each method is fitted on the reference train split and its safety margin is tuned on the
reference val split. It is then scored, with that margin, on the same split of every variant.
A method whose regret holds up across variants is learning orange maturation rather than
the reference simulator's formulas.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from pytorch_agro.config import DataConfig, ProcessorConfig
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.evaluate import backtest, predict_split, summarize, tune_margin

COLUMNS = ("regret_mean", "regret_p90", "violation_rate", "flag_recall", "date_mae", "hit_14", "oracle_feasible")


def run_stress(
    variant_dirs: dict[str, Path],
    methods: dict[str, Callable[[], object]],
    processor: ProcessorConfig,
    data_cfg: DataConfig,
    split: str = "val",
    reference: str = "reference",
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """One row per (variant, method) with the summary metrics, the margin used, and timings."""
    if reference not in variant_dirs:
        raise ValueError(f"the variant set must include {reference!r}")
    ref = SyntheticTables(variant_dirs[reference], data_cfg, processor)

    fitted = {}
    for name, factory in methods.items():
        t0 = time.time()
        method = factory()
        if hasattr(method, "fit"):
            method.fit(ref)
        if hasattr(method, "tune"):  # expected-value method: spreads and margin tuned on reference val
            method.tune(ref)
            margin, pred = 0.0, method.val_predictions_
        else:
            issues, pred = predict_split(ref, method, "val")
            margin, _ = tune_margin(ref, issues, pred, processor)
        fitted[name] = (method, margin, pred)
        log(f"[{name}] fitted on {reference} train, margin {margin} from {reference} val ({time.time() - t0:.0f} s)")

    rows = []
    for variant, root in variant_dirs.items():
        tables = ref if variant == reference else SyntheticTables(root, data_cfg, processor)
        for name, (method, margin, ref_val_pred) in fitted.items():
            t0 = time.time()
            reuse = ref_val_pred if (variant == reference and split == "val") else None
            scored = backtest(tables, method, split, processor, margin=margin, prediction=reuse)
            s = summarize(scored).iloc[0]
            rows.append({"variant": variant, "method": name, "margin": margin, "issues": len(scored),
                         **{c: s[c] for c in COLUMNS}})  # fmt: skip
            log(f"[{variant}] {name}: regret {s['regret_mean']:.3f} ({time.time() - t0:.0f} s)")
        del tables
    return pd.DataFrame(rows)


def ranking_stability(results: pd.DataFrame, reference: str = "reference") -> pd.DataFrame:
    """Per variant: method ranks by regret and Kendall's tau against the reference ranking."""
    regret = results.pivot(index="method", columns="variant", values="regret_mean")
    ranks = regret.rank(axis=0, method="min")
    out = []
    for v in regret.columns:
        tau = kendalltau(ranks[reference], ranks[v]).statistic if len(ranks) > 1 else np.nan
        best = regret[v].idxmin()
        out.append({"variant": v, "kendall_tau_vs_reference": tau, "best_method": best,
                    "ranking": " < ".join(regret[v].sort_values().index)})  # fmt: skip
    return pd.DataFrame(out)


def _md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    df = df.reset_index() if df.index.name else df
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = [fmt.format(v) if isinstance(v, float | np.floating) and not np.isnan(v) else ("" if isinstance(v, float) else str(v)) for v in row]
        body.append("| " + " | ".join(cells) + " |")
    return head + "\n" + "\n".join(body)


def write_stress_report(out_dir: Path, results: pd.DataFrame, split: str, reference: str = "reference") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "stress_results.csv", index=False)
    order = [reference] + sorted(v for v in results["variant"].unique() if v != reference)
    regret = results.pivot(index="method", columns="variant", values="regret_mean")[order]
    viol = results.pivot(index="method", columns="variant", values="violation_rate")[order]
    delta = regret.sub(regret[reference], axis=0)
    margins = results.drop_duplicates("method").set_index("method")["margin"]
    feasible = results.drop_duplicates("variant").set_index("variant")["oracle_feasible"][order]

    text = f"""# Stress tests — {split} split

Every method is fitted on the **{reference}** train split, with its safety margin tuned on {reference} val,
then scored unchanged on each variant. Margins used: {", ".join(f"{m} = {v}" for m, v in margins.items())}.

## Mean regret

{_md(regret.rename_axis("method"))}

## Change in regret versus {reference}

{_md(delta.rename_axis("method"), "{:+.3f}")}

## Avoidable violation rate

{_md(viol.rename_axis("method"))}

## Ranking stability

{_md(ranking_stability(results, reference))}

## Share of issue dates with a feasible best day

{_md(feasible.to_frame("oracle_feasible").T.rename_axis("scope"))}
"""
    path = out_dir / "STRESS.md"
    path.write_text(text, encoding="utf-8")
    return path
