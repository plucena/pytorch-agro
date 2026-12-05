from __future__ import annotations

import pandas as pd
from django.http import HttpResponseBadRequest
from django.shortcuts import get_object_or_404, render
from pydantic import ValidationError

from orchards.models import PlotSeason
from pytorch_agro.config import ProcessorConfig
from services import charts
from services.model_service import ModelService, OutOfScope

# Processor settings a user may change in the forecast panel (season_end_days stays fixed).
EDITABLE = {"ratio_min": float, "ratio_max": float, "juice_min": float, "brix_min": float,
            "booking_lead_days": int, "infeasible_value": float, "objective": str}  # fmt: skip


def processor_from(params, default: ProcessorConfig) -> tuple[ProcessorConfig, list[str]]:
    """Processor settings from query parameters; returns the settings and the names that differ from default."""
    values = default.model_dump()
    for name, cast in EDITABLE.items():
        raw = params.get(name)
        if raw not in (None, ""):
            try:
                values[name] = cast(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number") from exc
    processor = ProcessorConfig.model_validate(values)
    changed = [n for n in EDITABLE if getattr(processor, n) != getattr(default, n)]
    return processor, changed


def truth_requested(params) -> bool:
    """The truth overlay is on unless switched off (the form sends a hidden 0 before the checkbox's 1)."""
    values = params.getlist("truth")
    return values[-1] != "0" if values else True


def forecast_panel(request, ps_id: str):
    """HTMX fragment: hybrid_v1's forecast for one plot-season at one issue day."""
    ps = get_object_or_404(PlotSeason, ps_id=ps_id)
    service = ModelService.get()
    try:
        processor, changed = processor_from(request.GET, service.processor)
    except (ValueError, ValidationError) as exc:
        message = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
        return render(request, "forecasts/_forecast_error.html", {"message": f"Invalid processor settings: {message}"},
                      status=400)  # fmt: skip
    lo, hi = service.tau_range(ps_id, processor)
    raw = request.GET.get("tau")
    if raw is None:
        first = ps.issue_dates.order_by("issue_idx").first()
        tau = first.tau_day if first else lo
    elif raw.lstrip("-").isdigit():
        tau = int(raw)
    else:
        return HttpResponseBadRequest("tau must be a whole number of days since bloom")
    mode = request.GET.get("mode", "fixed")
    if mode not in ("fixed", "ev"):
        return HttpResponseBadRequest("mode must be 'fixed' or 'ev'")
    try:
        f = service.forecast_ev(ps_id, tau, processor) if mode == "ev" else service.forecast(ps_id, tau, processor)
    except OutOfScope as exc:
        return render(request, "forecasts/_forecast_error.html",
                      {"message": f"{exc}. Choose a day between {lo} and {hi}"}, status=400)  # fmt: skip

    show_truth = truth_requested(request.GET)
    truth = service.truth(f) if show_truth else None
    samples = pd.DataFrame(list(ps.samples.values("day", "sample_date", "available_from", "brix", "acid",
                                                  "juice_frac", "weight_g")))  # fmt: skip
    known = samples[pd.to_datetime(samples["available_from"]) <= f.issue_date] if len(samples) else samples
    pick = {
        "ratio": f.at(f.ratio, f.day),
        "juice": f.at(f.curves["juice_frac"], f.day),
        "brix": f.at(f.curves["brix"], f.day),
        "weight": f.at(f.curves["weight_g"], f.day),
        "retention": f.at(f.curves["retention"], f.day),
        "tons": f.value / 1000,
    }
    return render(request, "forecasts/_forecast_panel.html", {
        "f": f,
        "ps": ps,
        "pick": pick,
        "truth": truth,
        "oracle_date": (f.bloom_date + pd.Timedelta(days=truth.t_star_day)) if truth else None,
        "interval": (
            {"p10": f.date_of(f.ev.date_quantiles[0]), "p50": f.date_of(f.ev.date_quantiles[1]),
             "p90": f.date_of(f.ev.date_quantiles[2]), "width": f.ev.date_quantiles[2] - f.ev.date_quantiles[0]}
            if f.ev else None
        ),  # fmt: skip
        "changed": changed,
        "n_known": len(known),
        "last_known": known["sample_date"].max() if len(known) else None,
        "n_samples": len(samples),
        "chart": charts.forecast_charts(f, samples, truth),
        "lo": lo,
        "hi": hi,
    })  # fmt: skip
