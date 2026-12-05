"""Fixed backtest: score every scheduled issue date against the oracle (ARCH.md §6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.oracle import CurveTable
from pytorch_agro.decision.rule import (
    CURVE_KEYS,
    FEASIBLE,
    NO_FEASIBLE_DATE,
    constraint_violation,
    decide,
    objective_values,
)
from pytorch_agro.models.base import CurvePrediction, DatePrediction

CHUNK = 20_000
LEAD_BUCKETS = ("asap", "<=30", "31-60", "61-120", ">120")
HLB_BUCKETS = ((0.0, 0.05, "<5%"), (0.05, 0.15, "5-15%"), (0.15, 0.30, "15-30%"), (0.30, 1.01, ">=30%"))


def lead_bucket(lead_days: np.ndarray, booking_lead: int) -> np.ndarray:
    """'asap' when the best day is the earliest allowed day; otherwise by days from issue to best day."""
    lead = np.asarray(lead_days)
    return np.select(
        [lead <= booking_lead, lead <= 30, lead <= 60, lead <= 120],
        ["asap", "<=30", "31-60", "61-120"],
        default=">120",
    )


def hlb_bucket(hlb: np.ndarray) -> np.ndarray:
    out = np.empty(len(hlb), dtype=object)
    for lo, hi, name in HLB_BUCKETS:
        out[(hlb >= lo) & (hlb < hi)] = name
    return out


def decision_processor(processor: ProcessorConfig, ratio_margin: float) -> ProcessorConfig:
    """Limits a method decides with: the real ratio limit raised by a safety margin."""
    return processor.model_copy(update={"ratio_min": processor.ratio_min + ratio_margin})


def score_issues(
    issues: pd.DataFrame,
    prediction: CurvePrediction | DatePrediction,
    table: CurveTable,
    true_fruits_per_ha: pd.Series,
    processor: ProcessorConfig,
    margin: float = 0.0,
) -> pd.DataFrame:
    """Per-issue metrics. `issues` must carry the oracle columns (t_star_day, oracle_status, j_star).

    margin: the method's safety margin. For curve predictions it raises the ratio limit the method
    decides with; for date predictions it is a number of days added to the date. Scoring always
    uses the processor's real limits.
    """
    decide_with = decision_processor(processor, margin)
    n = len(issues)
    out = issues.reset_index(drop=True).copy()
    days = table.days
    is_curve = isinstance(prediction, CurvePrediction)
    is_decision = hasattr(prediction, "status") and not is_curve  # uncertainty.DecisionPrediction
    if is_curve and not np.array_equal(prediction.days, days):
        raise ValueError("predicted curves must use the same day grid as curves.parquet")

    pred_day = np.empty(n, dtype=int)
    pred_status = np.empty(n, dtype=object)
    realized = np.empty(n)
    j_true_at_pick = np.empty(n)
    violates = np.empty(n, dtype=bool)
    curve_rmse = {k: np.full(n, np.nan) for k in CURVE_KEYS}

    for start in range(0, n, CHUNK):
        sl = slice(start, min(start + CHUNK, n))
        part = out.iloc[sl]
        rows = table.rows(part["ps_id"])
        true = table.curves_for(rows)
        tau = part["tau_day"].to_numpy()

        if is_curve:
            pc = {k: v[sl] for k, v in prediction.curves.items()}
            dec = decide(pc, prediction.fruits_per_ha[sl], days, tau, decide_with)
            pred_day[sl], pred_status[sl] = dec.day, dec.status
            window = (days[None, :] >= (tau + processor.booking_lead_days)[:, None]) & (
                days[None, :] <= processor.season_end_days
            )
            for k in CURVE_KEYS:
                err = np.where(window, pc[k] - true[k], np.nan)
                curve_rmse[k][sl] = np.sqrt(np.nanmean(err**2, axis=1))
        elif is_decision:
            earliest = tau + processor.booking_lead_days
            pred_day[sl] = np.clip(prediction.day[sl], earliest, processor.season_end_days)
            pred_status[sl] = prediction.status[sl]
        else:
            earliest = tau + processor.booking_lead_days
            pred_day[sl] = np.clip(np.rint(prediction.day[sl] + margin), earliest, processor.season_end_days)
            pred_status[sl] = FEASIBLE

        col = np.clip(pred_day[sl] - days[0], 0, len(days) - 1)
        r = np.arange(len(part))
        J = objective_values(true, true_fruits_per_ha.loc[part["ps_id"]].to_numpy(), processor)
        viol = constraint_violation(true, processor)
        j_true_at_pick[sl] = J[r, col]
        violates[sl] = viol[r, col] > 0
        # A pick that breaks the true limits earns at most infeasible_value · J*, so regret is never negative.
        j_star = part["j_star"].to_numpy()
        capped = processor.infeasible_value * np.minimum(J[r, col], np.where(np.isnan(j_star), J[r, col], j_star))
        realized[sl] = np.where(violates[sl], capped, J[r, col])

    oracle_feasible = (out["oracle_status"] == FEASIBLE).to_numpy()
    out["pred_day"] = pred_day
    out["pred_status"] = pred_status
    out["j_true_at_pick"] = j_true_at_pick
    out["realized_value"] = realized
    out["violates_limits"] = violates
    out["regret"] = np.where(oracle_feasible, (out["j_star"] - realized) / out["j_star"], np.nan)
    out["abs_day_error"] = np.where(oracle_feasible, np.abs(pred_day - out["t_star_day"]), np.nan)
    out["flagged"] = pred_status == NO_FEASIBLE_DATE
    out["lead_bucket"] = lead_bucket(out["lead_days"], processor.booking_lead_days)
    for k, v in curve_rmse.items():
        out[f"rmse_{k}"] = v
    quantiles = prediction.date_quantiles
    if is_decision:
        out["p_no_feasible"] = prediction.p_no_feasible
    if quantiles is not None:
        out["pred_p10"], out["pred_p50"], out["pred_p90"] = quantiles[:, 0], quantiles[:, 1], quantiles[:, 2]
    return out


def summarize(scored: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Aggregate per-issue metrics overall or per group."""

    def agg(g: pd.DataFrame) -> pd.Series:
        feas = g[g["oracle_status"] == FEASIBLE]
        no_feas = g["oracle_status"] == NO_FEASIBLE_DATE
        flagged = g["flagged"]
        res = {
            "issues": len(g),
            "oracle_feasible": len(feas) / max(len(g), 1),
            "regret_mean": feas["regret"].mean(),
            "regret_median": feas["regret"].median(),
            "regret_p90": feas["regret"].quantile(0.9),
            "violation_rate": feas["violates_limits"].mean(),  # avoidable: a feasible date existed
            "flag_rate": flagged.mean(),
            "flag_precision": (flagged & no_feas).sum() / flagged.sum() if flagged.any() else np.nan,
            "flag_recall": (flagged & no_feas).sum() / no_feas.sum() if no_feas.any() else np.nan,
            "date_mae": feas["abs_day_error"].mean(),
            "hit_7": (feas["abs_day_error"] <= 7).mean(),
            "hit_14": (feas["abs_day_error"] <= 14).mean(),
        }
        for k in CURVE_KEYS:
            col = f"rmse_{k}"
            if col in g and g[col].notna().any():
                res[col] = g[col].mean()
        if "pred_p10" in g:
            inside = (feas["t_star_day"] >= feas["pred_p10"]) & (feas["t_star_day"] <= feas["pred_p90"])
            res["p10_p90_coverage"] = inside.mean()
            res["p10_p90_width"] = (feas["pred_p90"] - feas["pred_p10"]).mean()
        return pd.Series(res)

    if not by:
        return agg(scored).to_frame("all").T.rename_axis("scope")
    return scored.groupby(by, dropna=False, observed=True).apply(agg, include_groups=False)


BREAKDOWNS = {
    "lead_bucket": ["lead_bucket"],
    "variety": ["variety_group", "variety"],
    "region": ["region"],
    "hlb": ["hlb_bucket"],
    "cohort": ["cohort"],
}


def attach_breakdown_columns(scored: pd.DataFrame, plots: pd.DataFrame) -> pd.DataFrame:
    extra = plots[["ps_id", "variety", "region", "hlb_incidence"]]
    out = scored.drop(columns=[c for c in ("variety", "region") if c in scored]).merge(extra, on="ps_id", how="left")
    out["hlb_bucket"] = pd.Categorical(
        hlb_bucket(out["hlb_incidence"].to_numpy()), categories=[b[2] for b in HLB_BUCKETS], ordered=True
    )
    out["lead_bucket"] = pd.Categorical(out["lead_bucket"], categories=LEAD_BUCKETS, ordered=True)
    return out


def _fmt_table(df: pd.DataFrame) -> str:
    cols = ["issues", "regret_mean", "regret_p90", "violation_rate", "flag_rate", "flag_recall", "date_mae", "hit_14"]
    cols += [c for c in df.columns if c.startswith(("rmse_", "p10_p90"))]
    df = df[[c for c in cols if c in df.columns]].reset_index()
    header = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    lines = []
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(df.columns, row):
            if isinstance(v, float | np.floating):
                cells.append("" if np.isnan(v) else (f"{v:.0f}" if c == "issues" else f"{v:.3f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return header + "\n" + "\n".join(lines)


def write_report(out_dir: Path, method: str, split: str, scored: pd.DataFrame, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(out_dir / "per_issue.parquet", index=False)
    overall = summarize(scored)
    sections = [f"## Overall\n\n{_fmt_table(overall)}"]
    for name, cols in BREAKDOWNS.items():
        if all(c in scored for c in cols):
            sections.append(f"## By {name}\n\n{_fmt_table(summarize(scored, cols))}")
    (out_dir / "summary.json").write_text(
        json.dumps({"method": method, "split": split, **meta, "overall": overall.iloc[0].to_dict()}, indent=2,
                   default=float),
        encoding="utf-8",
    )  # fmt: skip
    text = (
        f"# Backtest — {method} on {split}\n\n"
        + "\n".join(f"- **{k}:** {v}" for k, v in meta.items())
        + "\n\nRegret is (J(t*_τ) − V(t̂)) / J(t*_τ) on issue dates whose oracle is feasible; "
        "a pick that breaks the true limits earns at most `infeasible_value` × J(t*_τ). "
        "`violation_rate` counts only avoidable violations (a feasible date existed). "
        "`asap` = the best day is the earliest allowed day.\n\n"
        + "\n\n".join(sections)
        + "\n"
    )
    path = out_dir / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


RATIO_MARGINS = tuple(np.round(np.arange(0.0, 3.01, 0.25), 2))
DAY_OFFSETS = tuple(range(0, 91, 3))


def predict_split(tables, forecaster, split: str):
    if tables.curves is None:
        raise ValueError("backtest needs curves.parquet (load tables with load_curves=True)")
    issues = tables.issues[tables.issues["split"] == split].reset_index(drop=True)
    if issues.empty:
        raise ValueError(f"split {split!r} has no issue dates")
    return issues, forecaster.predict(tables, issues)


def _true_fruits(tables) -> pd.Series:
    return pd.read_parquet(tables.root / "truth.parquet", columns=["ps_id", "fruits_per_ha"]).set_index("ps_id")[
        "fruits_per_ha"
    ]


def tune_margin(tables, issues, prediction, processor: ProcessorConfig) -> tuple[float, pd.DataFrame]:
    """Pick the safety margin with the lowest mean regret (use on val only)."""
    grid = RATIO_MARGINS if isinstance(prediction, CurvePrediction) else DAY_OFFSETS
    fruits = _true_fruits(tables)
    rows = []
    for m in grid:
        s = summarize(score_issues(issues, prediction, tables.curves, fruits, processor, margin=float(m))).iloc[0]
        rows.append({"margin": float(m), "regret_mean": s["regret_mean"], "violation_rate": s["violation_rate"]})
    table = pd.DataFrame(rows)
    return float(table.loc[table["regret_mean"].idxmin(), "margin"]), table


def backtest(
    tables, forecaster, split: str, processor: ProcessorConfig, margin: float = 0.0, prediction=None
) -> pd.DataFrame:
    """Run a method on every scheduled issue date of a split and score it."""
    if prediction is None:
        issues, prediction = predict_split(tables, forecaster, split)
    else:
        issues = tables.issues[tables.issues["split"] == split].reset_index(drop=True)
    scored = score_issues(issues, prediction, tables.curves, _true_fruits(tables), processor, margin=margin)
    return attach_breakdown_columns(scored, tables.plots)
