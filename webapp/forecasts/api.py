"""JSON API (W6). Local app, no authentication; CSRF is not checked for these endpoints."""

from __future__ import annotations

import json

from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST
from pydantic import ValidationError

from forecasts.models import PredictionRun
from forecasts.runs import create_run, default_processor
from forecasts.views import processor_from
from orchards.models import PlotSeason
from services.model_service import ModelService, OutOfScope


def _body(request) -> dict:
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("the JSON body must be an object")
    return data


def _error(message: str, status: int = 400) -> JsonResponse:
    return JsonResponse({"error": message}, status=status)


class _Params(dict):
    """processor_from reads params.get(name); a dict of JSON values works once they're strings."""

    def get(self, key, default=None):
        value = super().get(key, default)
        return None if value is None else str(value)


@csrf_exempt
@require_POST
def forecast(request):
    """POST {"ps_id", "tau_day" | "issue_date", "mode": "fixed"|"ev", "processor": {...}, "curves": bool}."""
    try:
        data = _body(request)
        ps = PlotSeason.objects.filter(ps_id=data.get("ps_id")).first()
        if ps is None:
            return _error("unknown or out-of-scope ps_id", 404)
        if "tau_day" in data:
            tau = int(data["tau_day"])
        elif "issue_date" in data:
            import pandas as pd

            tau = (pd.Timestamp(data["issue_date"]).date() - ps.bloom_date).days
        else:
            return _error("give tau_day or issue_date")
        service = ModelService.get()
        processor, changed = processor_from(_Params(data.get("processor") or {}), service.processor)
        mode = data.get("mode", "fixed")
        if mode not in ("fixed", "ev"):
            return _error("mode must be 'fixed' or 'ev'")
        f = service.forecast_ev(ps.ps_id, tau, processor) if mode == "ev" else service.forecast(ps.ps_id, tau, processor)
    except (ValueError, TypeError) as exc:
        return _error(str(exc))
    except ValidationError as exc:
        return _error(f"invalid processor settings: {exc.errors()[0]['msg']}")
    except OutOfScope as exc:
        return _error(str(exc))
    out = {
        "ps_id": f.ps_id, "tau_day": f.tau_day, "issue_date": f.issue_date.date().isoformat(), "mode": f.mode,
        "recommended_day": f.day, "recommended_date": f.recommended_date.date().isoformat(), "status": f.status,
        "expected_juice_kg_ha": f.value, "safety_margin": f.margin, "processor": f.processor, "custom_limits": changed,
    }  # fmt: skip
    if f.ev:
        q = f.ev.date_quantiles
        out["best_day_range"] = {"p10_day": q[0], "p50_day": q[1], "p90_day": q[2],
                                 "p10_date": f.date_of(q[0]).date().isoformat(),
                                 "p90_date": f.date_of(q[2]).date().isoformat()}  # fmt: skip
        out["p_no_feasible"] = f.ev.p_no_feasible
    if data.get("curves"):
        out["curves"] = {"days": f.days.tolist(), **{k: v.tolist() for k, v in f.curves.items()}}
    return JsonResponse(out)


@csrf_exempt
@require_POST
def runs(request):
    """POST {"split": "test"|"test_ood", "cohort": "", "mode": "fixed"|"ev", "processor": {...}} -> run id."""
    try:
        data = _body(request)
        processor, _ = processor_from(_Params(data.get("processor") or {}), default_processor())
        run = create_run(data.get("split", "test"), data.get("cohort", ""), data.get("mode", "fixed"), processor)
    except ValidationError as exc:
        return _error(f"invalid processor settings: {exc.errors()[0]['msg']}")
    except (ValueError, TypeError) as exc:
        return _error(str(exc))
    run.refresh_from_db()
    return JsonResponse(run_json(run), status=202)


@require_GET
def run_status(request, run_id: int):
    return JsonResponse(run_json(get_object_or_404(PredictionRun, pk=run_id)))


def run_json(run: PredictionRun) -> dict:
    return {
        "id": run.pk, "status": run.status, "mode": run.mode, "split": run.split, "cohort": run.cohort,
        "model": run.model_name, "processor": run.processor, "n_issues": run.n_issues, "n_done": run.n_done,
        "summary": run.summary, "error": run.error or None,
        "csv": f"/runs/{run.pk}/predictions.csv" if run.status == "done" else None,
    }  # fmt: skip
