"""Farm simulation pages and API (W7)."""

from __future__ import annotations

import datetime as dt

from django.db.models import Count, Min
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, render
from pydantic import ValidationError

from forecasts.views import processor_from, truth_requested
from orchards.models import Farm
from services import charts
from services.farm_simulation import date_range, default_date, simulate_farm
from services.model_service import ModelService


def farm_list(request):
    farms = Farm.objects.annotate(n=Count("plot_seasons"), first_bloom=Min("plot_seasons__bloom_date")).order_by("farm_id")
    region = request.GET.get("region", "")
    q = request.GET.get("q", "").strip()
    if region:
        farms = farms.filter(region=region)
    if q:
        farms = farms.filter(farm_id__icontains=q)
    regions = list(Farm.objects.order_by("region").values_list("region", flat=True).distinct())
    return render(request, "farms/farm_list.html", {"farms": farms, "regions": regions, "region": region, "q": q})


def _parse(request, farm: Farm):
    """Simulated date, mode, truth flag and processor from the query string; raises ValueError."""
    service = ModelService.get()
    processor, changed = processor_from(request.GET, service.processor)
    lo, hi = date_range(farm, processor)
    raw = request.GET.get("date", "")
    try:
        today = dt.date.fromisoformat(raw) if raw else default_date(farm)
    except ValueError as exc:
        raise ValueError("date must look like 2023-05-01") from exc
    if not lo <= today <= hi:
        raise ValueError(f"choose a date between {lo} and {hi}: this farm has no season to show outside that range")
    mode = request.GET.get("mode", "fixed")
    if mode not in ("fixed", "ev"):
        raise ValueError("mode must be 'fixed' or 'ev'")
    return today, mode, truth_requested(request.GET), processor, changed, (lo, hi)


def farm_detail(request, farm_id: str):
    farm = get_object_or_404(Farm, farm_id=farm_id)
    service = ModelService.get()
    lo, hi = date_range(farm, service.processor)
    raw = request.GET.get("date", "")
    try:
        start = dt.date.fromisoformat(raw) if raw else default_date(farm)
    except ValueError:
        start = default_date(farm)
    return render(request, "farms/farm_detail.html", {
        "farm": farm, "lo": lo, "hi": hi, "start": min(max(start, lo), hi),
        "initial_mode": "ev" if request.GET.get("mode") == "ev" else "fixed",
        "limits": service.processor.model_dump(),
    })  # fmt: skip


def farm_results(request, farm_id: str):
    farm = get_object_or_404(Farm, farm_id=farm_id)
    try:
        today, mode, with_truth, processor, changed, (lo, hi) = _parse(request, farm)
    except (ValueError, ValidationError) as exc:
        message = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
        return render(request, "forecasts/_forecast_error.html", {"message": message}, status=400)
    sim = simulate_farm(farm, today, mode, processor, with_truth)
    return render(request, "farms/_farm_results.html", {
        "sim": sim, "mode": mode, "truth": with_truth, "changed": changed,
        "calendar": charts.farm_calendar(sim), "weather": charts.farm_weather(sim.weather),
        "prev": max(lo, today - dt.timedelta(days=14)), "next": min(hi, today + dt.timedelta(days=14)),
    })  # fmt: skip


def api_farm_forecast(request, farm_id: str):
    """GET /api/farms/<farm_id>/forecast?date=YYYY-MM-DD&mode=fixed|ev&truth=0|1 (+ processor fields)."""
    farm = Farm.objects.filter(farm_id=farm_id).first()
    if farm is None:
        return JsonResponse({"error": "unknown farm"}, status=404)
    try:
        today, mode, with_truth, processor, changed, _ = _parse(request, farm)
    except (ValueError, ValidationError) as exc:
        message = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
        return JsonResponse({"error": message}, status=400)
    sim = simulate_farm(farm, today, mode, processor, with_truth)
    seasons = []
    for s in sim.seasons:
        row = {"ps_id": s.ps.ps_id, "variety": s.ps.variety, "crop_year": s.ps.crop_year, "state": s.state,
               "days_since_bloom": s.tau, "samples_known": s.samples_known, "cum_gdd": s.cum_gdd}  # fmt: skip
        if s.forecast:
            f = s.forecast
            row.update({"recommended_date": f.recommended_date.date().isoformat(), "days_to_pick": s.days_to_pick,
                        "status": f.status, "expected_juice_kg_ha": f.value})  # fmt: skip
            if f.ev:
                row["best_day_range"] = [f.date_of(f.ev.date_quantiles[0]).date().isoformat(),
                                         f.date_of(f.ev.date_quantiles[2]).date().isoformat()]  # fmt: skip
                row["p_no_feasible"] = f.ev.p_no_feasible
        if s.truth:
            row["truth"] = {"best_day": s.truth.t_star_day, "status": s.truth.status, "regret": s.truth.regret}
        seasons.append(row)
    return JsonResponse({"farm_id": farm.farm_id, "date": today.isoformat(), "mode": mode, "custom_limits": changed,
                         "hidden_future_seasons": sim.hidden_future, "seasons": seasons})  # fmt: skip
