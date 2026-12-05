"""Batch runs (W6): create, follow, inspect, download; plus the comparison with the final report."""

from __future__ import annotations

import csv

import pandas as pd
from django.conf import settings
from django.http import StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods
from django_q.tasks import async_task
from pydantic import ValidationError

from forecasts.models import MODES, PredictionRun
from forecasts.views import EDITABLE, processor_from
from orchards.models import Farm
from services import charts
from services.model_service import ModelService

CSV_FIELDS = ["ps_id", "issue_idx", "tau_day", "issue_date", "recommended_day", "recommended_date", "status",
              "p10_day", "p50_day", "p90_day", "p_no_feasible", "oracle_day", "oracle_status", "oracle_j",
              "realized_value", "regret", "violates_limits", "abs_day_error", "lead_bucket", "cohort", "variety",
              "region", "hlb_bucket"]  # fmt: skip
FINAL_METHOD = {"fixed": "hybrid_net", "ev": "hybrid_ev"}


def default_processor():
    from pytorch_agro.config import load_processor_config

    return load_processor_config(settings.PROCESSOR_CONFIG)


def cohorts_by_split() -> dict[str, list[str]]:
    """Which farm cohorts actually have plot-seasons in each split (OOD farms are only in test_ood)."""
    from orchards.models import PlotSeason

    pairs = PlotSeason.objects.order_by("split", "farm__cohort").values_list("split", "farm__cohort").distinct()
    out: dict[str, list[str]] = {}
    for split, cohort in pairs:
        out.setdefault(split, []).append(cohort)
    return out


def create_run(split: str, cohort: str, mode: str, processor) -> PredictionRun:
    if split not in settings.APP_SPLITS:
        raise ValueError(f"split must be one of {', '.join(settings.APP_SPLITS)}")
    if mode not in dict(MODES):
        raise ValueError("mode must be 'fixed' or 'ev'")
    available = cohorts_by_split().get(split, [])
    if cohort and cohort not in available:
        where = [s for s, cs in cohorts_by_split().items() if cohort in cs]
        hint = f"; cohort {cohort} is only in {', '.join(where)}" if where else ""
        raise ValueError(f"split {split} has no plot-seasons in cohort {cohort} (it has {', '.join(available) or 'none'}){hint}")
    run = PredictionRun.objects.create(split=split, cohort=cohort, mode=mode, processor=processor.model_dump(),
                                       model_name=settings.MODEL_DIR.name)  # fmt: skip
    async_task("forecasts.tasks.run_batch", run.pk, task_name=f"run-{run.pk}")
    return run


def final_report_reference(run: PredictionRun) -> dict | None:
    """The final report's numbers for the same model, decision mode, split and cohort, with default limits."""
    path = settings.FINAL_REPORT_MARKER.parent / "final_results.csv"
    if not path.exists() or run.processor != default_processor().model_dump():
        return None
    r = pd.read_csv(path)
    scope = f"cohort {run.cohort}" if run.cohort else "all"
    rows = r[(r["method"] == FINAL_METHOD[run.mode]) & (r["variant"] == "reference") & (r["split"] == run.split)
             & (r["scope"] == scope)]  # fmt: skip
    if rows.empty:
        return None
    ref = rows.iloc[0].to_dict()
    out = {"regret_mean": ref["regret_mean"], "issues": int(ref["issues"]), "method": FINAL_METHOD[run.mode]}
    if run.summary:
        out["match"] = abs((run.summary.get("regret_mean") or 0) - ref["regret_mean"]) < 1e-9 and run.n_issues == out["issues"]
    out["note"] = ("The final report's expected-value results were computed before the per-issue seeding fix (W5), "
                   "so small differences are expected." if run.mode == "ev" else "")  # fmt: skip
    return out


@require_http_methods(["GET", "POST"])
def run_list(request):
    default = default_processor()
    error = None
    if request.method == "POST":
        try:
            processor, _ = processor_from(request.POST, default)
            run = create_run(request.POST.get("split", "test"), request.POST.get("cohort", ""),
                             request.POST.get("mode", "fixed"), processor)  # fmt: skip
            return redirect("run_detail", run_id=run.pk)
        except (ValueError, ValidationError) as exc:
            error = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
    return render(request, "forecasts/run_list.html", {
        "runs": PredictionRun.objects.all()[:50],
        "splits": settings.APP_SPLITS,
        "cohorts": list(Farm.objects.order_by("cohort").values_list("cohort", flat=True).distinct()),
        "cohorts_by_split": cohorts_by_split(),
        "modes": MODES,
        "limits": default.model_dump(),
        "editable": list(EDITABLE),
        "error": error,
    }, status=400 if error else 200)  # fmt: skip


def run_detail(request, run_id: int):
    from django.utils import timezone

    run = get_object_or_404(PredictionRun, pk=run_id)
    context = {"run": run, "final": final_report_reference(run) if run.status == "done" else None,
               "waiting_seconds": (timezone.now() - run.created_at).total_seconds()}  # fmt: skip
    if run.status == "done":
        context["chart"] = charts.run_charts(run.breakdowns)
    template = "forecasts/_run_body.html" if request.htmx else "forecasts/run_detail.html"
    return render(request, template, context)


def run_csv(request, run_id: int):
    run = get_object_or_404(PredictionRun, pk=run_id)

    class Echo:
        def write(self, value):
            return value

    writer = csv.writer(Echo())
    rows = run.predictions.order_by("ps_id", "issue_idx").values_list(*CSV_FIELDS)
    stream = (writer.writerow(r) for r in [CSV_FIELDS, *rows.iterator()])
    response = StreamingHttpResponse(stream, content_type="text/csv")
    response["Content-Disposition"] = f'attachment; filename="run-{run.pk}-{run.split}-{run.mode}.csv"'
    return response


def service_status() -> dict:
    return {"model_loaded": ModelService.loaded()}
