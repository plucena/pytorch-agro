"""Batch prediction runs (W6), executed by a Django-Q2 worker (`python manage.py qcluster`).

A run predicts every issue date of a test split (optionally one cohort) with hybrid_v1 and scores it
exactly like `agro backtest`: the same library calls, with the oracle recomputed for the run's limits.
"""

from __future__ import annotations

import math
import traceback

import pandas as pd
from django.conf import settings
from django.utils import timezone

from forecasts.models import Prediction, PredictionRun
from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.oracle import oracle_for_issues
from pytorch_agro.evaluate import attach_breakdown_columns, score_issues, summarize
from pytorch_agro.uncertainty import EVForecaster
from services.model_service import ModelService

CHUNK = 1000
BREAKDOWNS = {"cohort": ["cohort"], "lead_bucket": ["lead_bucket"], "hlb": ["hlb_bucket"],
              "variety": ["variety_group", "variety"]}  # fmt: skip


def _clean(value):
    """JSON-safe: NaN and infinities become None, numpy scalars become Python numbers."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def select_issues(service: ModelService, split: str, cohort: str = "") -> pd.DataFrame:
    """The issue dates of a split (and cohort) in the app's scope."""
    if split not in settings.APP_SPLITS:
        raise ValueError(f"split must be one of {settings.APP_SPLITS}")
    i = service.tables.issues
    i = i[(i["split"] == split) & i["ps_id"].isin(service.in_scope)]
    if cohort:
        i = i[i["cohort"] == cohort]
    return i.reset_index(drop=True)


def predict_and_score(service: ModelService, issues: pd.DataFrame, mode: str, processor: ProcessorConfig) -> pd.DataFrame:
    """One chunk, scored like `agro backtest` (fixed margin) or the expected-value backtest."""
    if mode == "ev":
        cfg = service.ev_settings
        ev = EVForecaster(service.sampler, processor, log=lambda _: None)
        ev.spread_, ev.margin_, ev.interval_spread_ = cfg["decision_spread"], cfg["ratio_margin"], cfg["interval_spread"]
        pred = ev.predict(service.tables, issues)
        scored = score_issues(issues, pred, service.tables.curves, service.true_fruits, processor)
    else:
        pred = service.model.predict(service.tables, issues)
        scored = score_issues(issues, pred, service.tables.curves, service.true_fruits, processor, margin=service.margin)
    return attach_breakdown_columns(scored, service.tables.plots)


def summaries(scored: pd.DataFrame) -> tuple[dict, dict]:
    overall = {k: _clean(v) for k, v in summarize(scored).iloc[0].to_dict().items()}
    groups = {name: _records(summarize(scored, cols).reset_index()) for name, cols in BREAKDOWNS.items()}
    return overall, groups


def _prediction_rows(run: PredictionRun, scored: pd.DataFrame, bloom: pd.Series) -> list[Prediction]:
    rows = []
    has_q = "pred_p10" in scored
    for r in scored.itertuples(index=False):
        rows.append(Prediction(
            run=run, ps_id=r.ps_id, issue_idx=int(r.issue_idx), tau_day=int(r.tau_day),
            issue_date=pd.Timestamp(r.issue_date).date(), recommended_day=int(r.pred_day),
            recommended_date=(bloom[r.ps_id] + pd.Timedelta(days=int(r.pred_day))).date(), status=r.pred_status,
            p10_day=_clean(r.pred_p10) if has_q else None, p50_day=_clean(r.pred_p50) if has_q else None,
            p90_day=_clean(r.pred_p90) if has_q else None,
            p_no_feasible=_clean(r.p_no_feasible) if hasattr(r, "p_no_feasible") else None,
            oracle_day=int(r.t_star_day), oracle_status=r.oracle_status, oracle_j=_clean(r.j_star),
            realized_value=_clean(r.realized_value), regret=_clean(r.regret), violates_limits=bool(r.violates_limits),
            abs_day_error=_clean(r.abs_day_error), lead_bucket=str(r.lead_bucket), cohort=r.cohort, variety=r.variety,
            region=r.region, hlb_bucket=str(r.hlb_bucket),
        ))  # fmt: skip
    return rows


def run_batch(run_id: int) -> None:
    run = PredictionRun.objects.get(pk=run_id)
    run.status, run.started_at = "running", timezone.now()
    run.save(update_fields=["status", "started_at"])
    try:
        service = ModelService.get()
        processor = ProcessorConfig.model_validate(run.processor)
        issues = select_issues(service, run.split, run.cohort)
        if issues.empty:
            raise ValueError(f"no forecast dates in split {run.split}"
                             + (f", cohort {run.cohort}" if run.cohort else "") + ": nothing to score")  # fmt: skip
        issues = oracle_for_issues(service.tables.curves, service.true_fruits, issues, processor)
        run.n_issues = len(issues)
        run.save(update_fields=["n_issues"])
        bloom = service.tables.plots.set_index("ps_id")["bloom_date"]
        parts = []
        for start in range(0, len(issues), CHUNK):
            part = predict_and_score(service, issues.iloc[start : start + CHUNK].reset_index(drop=True), run.mode, processor)
            Prediction.objects.bulk_create(_prediction_rows(run, part, bloom), batch_size=2000)
            parts.append(part)
            run.n_done = start + len(part)
            run.save(update_fields=["n_done"])
        run.summary, run.breakdowns = summaries(pd.concat(parts, ignore_index=True))
        run.status, run.finished_at = "done", timezone.now()
        run.save(update_fields=["summary", "breakdowns", "status", "finished_at"])
    except ValueError as exc:  # an expected problem with the run itself: a plain message is enough
        run.status, run.finished_at, run.error = "failed", timezone.now(), str(exc)
        run.save(update_fields=["status", "finished_at", "error"])
        return
    except Exception:
        run.status, run.finished_at, run.error = "failed", timezone.now(), traceback.format_exc()
        run.save(update_fields=["status", "finished_at", "error"])
        raise
