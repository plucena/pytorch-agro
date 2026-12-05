from __future__ import annotations

import pandas as pd
from django.http import HttpResponseBadRequest
from django.shortcuts import get_object_or_404, render

from orchards.models import PlotSeason
from services import charts
from services.model_service import ModelService, OutOfScope


def forecast_panel(request, ps_id: str):
    """HTMX fragment: hybrid_v1's forecast for one plot-season at one issue day."""
    ps = get_object_or_404(PlotSeason, ps_id=ps_id)
    service = ModelService.get()
    lo, hi = service.tau_range(ps_id)
    raw = request.GET.get("tau")
    if raw is None:
        first = ps.issue_dates.order_by("issue_idx").first()
        tau = first.tau_day if first else lo
    elif raw.lstrip("-").isdigit():
        tau = int(raw)
    else:
        return HttpResponseBadRequest("tau must be a whole number of days since bloom")
    try:
        f = service.forecast(ps_id, tau)
    except OutOfScope as exc:
        return render(request, "forecasts/_forecast_error.html", {"message": str(exc), "lo": lo, "hi": hi}, status=400)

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
        "n_known": len(known),
        "last_known": known["sample_date"].max() if len(known) else None,
        "n_samples": len(samples),
        "chart": charts.forecast_charts(f, samples),
        "lo": lo,
        "hi": hi,
    })  # fmt: skip
