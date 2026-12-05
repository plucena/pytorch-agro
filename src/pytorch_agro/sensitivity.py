"""Retention (fruit-drop) sensitivity analysis (ARCH.md §6, milestone 7c).

Without fruit counts (`observe_retention: false`), B3 can't fit fruit drop from data. Its variety
retention curves fall back to a default hazard prior (base rate plus a post-maturity rate), and the
plot's drop-scale parameter stays at its prior. This module multiplies that prior's drop rates by
a set of factors and reports how the recommendations and regret change.

Two decisions are reported for each factor:
- "fixed margin": the safety margin tuned on val at factor 1, as a user who trusts the prior would,
- "retuned margin": the margin re-tuned on val for that factor (how much a margin can absorb).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.evaluate import backtest, predict_split, summarize, tune_margin
from pytorch_agro.models.curve_baseline import CurveBaseline

FACTORS = (0.5, 0.75, 1.0, 1.5, 2.0)


def scale_drop(b3: CurveBaseline, factor: float) -> CurveBaseline:
    """A copy of B3 whose variety fruit-drop rates (base and post-maturity) are multiplied by `factor`."""
    out = copy.deepcopy(b3)
    for vc in out.curves_.values():
        vc.r = vc.r.copy()
        vc.r[:2] = vc.r[:2] * factor
    out.name = f"b3_drop_x{factor:g}"
    return out


def run_retention_sensitivity(
    tables,
    processor: ProcessorConfig,
    factors: Sequence[float] = FACTORS,
    b3: CurveBaseline | None = None,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary per factor, per-issue recommended days per factor) on the val split."""
    if 1.0 not in factors:
        raise ValueError("factors must include 1.0 (the unscaled prior)")
    b3 = b3 or CurveBaseline().fit(tables)
    preds = {}
    for f in factors:
        model = scale_drop(b3, f)
        preds[f] = predict_split(tables, model, "val")
        log(f"predicted val with drop prior x{f:g}")
    issues, base_pred = preds[1.0]
    base_margin, _ = tune_margin(tables, issues, base_pred, processor)

    rows, days = [], {}
    base_days = None
    for f in factors:
        issues, pred = preds[f]
        retuned, _ = tune_margin(tables, issues, pred, processor)
        fixed = backtest(tables, None, "val", processor, margin=base_margin, prediction=pred)
        re = backtest(tables, None, "val", processor, margin=retuned, prediction=pred)
        days[f] = fixed["pred_day"].to_numpy()
        if f == 1.0:
            base_days = days[f]
        sf, sr = summarize(fixed).iloc[0], summarize(re).iloc[0]
        rows.append(
            {
                "drop_factor": f,
                "regret_fixed_margin": sf["regret_mean"],
                "violations_fixed_margin": sf["violation_rate"],
                "regret_retuned_margin": sr["regret_mean"],
                "retuned_margin": retuned,
                "date_mae": sf["date_mae"],
                "rmse_retention": sf["rmse_retention"],
            }
        )
    summary = pd.DataFrame(rows)
    shift = {f: days[f] - base_days for f in factors}
    summary["mean_shift_days"] = [float(np.mean(shift[f])) for f in factors]
    summary["share_moved_over_7_days"] = [float(np.mean(np.abs(shift[f]) > 7)) for f in factors]
    summary.attrs["fixed_margin"] = base_margin
    per_issue = issues[["ps_id", "issue_idx", "tau_day", "t_star_day"]].copy()
    for f in factors:
        per_issue[f"pred_day_x{f:g}"] = days[f]
    return summary, per_issue


def write_sensitivity_report(out_dir: Path, summary: pd.DataFrame, reference: dict | None, data: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "retention_sensitivity.csv", index=False)
    cols = ["drop_factor", "regret_fixed_margin", "violations_fixed_margin", "regret_retuned_margin",
            "retuned_margin", "mean_shift_days", "share_moved_over_7_days", "rmse_retention"]  # fmt: skip
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)
    body = "\n".join(
        "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |"
        for _, r in summary.iterrows()
    )
    ref = ""
    if reference:
        ref = (
            f"\nFor comparison, B3 **with** fruit counts on the reference data: regret {reference['regret']:.3f} "
            f"(margin {reference['margin']}), retention RMSE {reference['rmse_retention']:.3f}.\n"
        )
    text = f"""# Retention sensitivity — B3 without fruit counts

Data: `{data}` (`observe_retention: false`), val split. The fixed margin ({summary.attrs.get("fixed_margin")})
was tuned on val with the unscaled drop prior (factor 1).

{head}
{body}
{ref}"""
    path = out_dir / "RETENTION.md"
    path.write_text(text, encoding="utf-8")
    return path
