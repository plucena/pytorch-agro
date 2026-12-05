from __future__ import annotations

from functools import lru_cache

import pandas as pd
from django.conf import settings
from django.core.paginator import Paginator
from django.db.models import Count
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.cache import cache_control

from orchards.models import HLB_BUCKETS, SPLITS, Farm, PlotSeason
from services import charts
from services.model_card import load_data_summary, load_model_card
from services.weather import season_weather

SORTS = {
    "ps_id": "ps_id", "crop_year": "crop_year", "variety": "variety", "region": "farm__region",
    "hlb": "hlb_incidence", "-hlb": "-hlb_incidence", "bloom": "bloom_date",
}  # fmt: skip
SORT_LABELS = [
    ("ps_id", "plot-season id"), ("crop_year", "crop year"), ("variety", "variety"), ("region", "region"),
    ("bloom", "bloom date"), ("hlb", "Huanglongbing (HLB), lowest first"), ("-hlb", "Huanglongbing (HLB), highest first"),
]  # fmt: skip
PAGE_SIZE = 50


def home(request):
    card = load_model_card(settings.MODEL_DIR)
    data = load_data_summary(settings.DATA_DIR, settings.APP_SPLITS)
    return render(request, "home.html", {
        "card": card,
        "data": data,
        "imported": PlotSeason.objects.count(),
        "final_report_done": settings.FINAL_REPORT_MARKER.exists(),
        "final_report_marker": settings.FINAL_REPORT_MARKER,
    })  # fmt: skip


@lru_cache(maxsize=1)
def _plotly_js() -> str:
    from plotly.offline import get_plotlyjs

    return get_plotlyjs()


@cache_control(max_age=86400, public=True)
def plotly_js(request):
    """plotly.js bundled with the installed plotly package: the charts work offline."""
    return HttpResponse(_plotly_js(), content_type="application/javascript")


def _distinct(model, field: str) -> list:
    """Distinct values of one field. The explicit order_by replaces the model's default ordering, which
    Django would otherwise add to SELECT DISTINCT (one value per row instead of per distinct value)."""
    return list(model.objects.order_by(field).values_list(field, flat=True).distinct())


def _filter_options() -> dict:
    return {
        "splits": SPLITS,
        "cohorts": _distinct(Farm, "cohort"),
        "regions": _distinct(Farm, "region"),
        "varieties": _distinct(PlotSeason, "variety"),
        "crop_years": _distinct(PlotSeason, "crop_year"),
        "hlb_buckets": [name for name, _, _ in HLB_BUCKETS],
        "sorts": SORT_LABELS,
    }


def _filtered(params) -> tuple:
    qs = PlotSeason.objects.select_related("farm").annotate(n_samples=Count("samples"))
    active = {}
    for key, field in (("split", "split"), ("cohort", "farm__cohort"), ("region", "farm__region"),
                       ("variety", "variety")):  # fmt: skip
        if value := params.get(key):
            qs = qs.filter(**{field: value})
            active[key] = value
    if (year := params.get("crop_year")) and year.isdigit():
        qs = qs.filter(crop_year=int(year))
        active["crop_year"] = year
    if hlb := params.get("hlb"):
        bucket = next((b for b in HLB_BUCKETS if b[0] == hlb), None)
        if bucket:
            qs = qs.filter(hlb_incidence__gte=bucket[1], hlb_incidence__lt=bucket[2])
            active["hlb"] = hlb
    if q := params.get("q", "").strip():
        qs = qs.filter(ps_id__icontains=q)
        active["q"] = q
    sort = params.get("sort", "ps_id")
    qs = qs.order_by(SORTS.get(sort, "ps_id"), "ps_id")
    return qs, active, sort


def plot_list(request):
    qs, active, sort = _filtered(request.GET)
    page = Paginator(qs, PAGE_SIZE).get_page(request.GET.get("page"))
    farms = (
        qs.values("farm__farm_id", "farm__region", "farm__lat", "farm__lon").annotate(n=Count("id")).order_by()
    )
    farm_map = charts.farm_map(
        [{"farm_id": f["farm__farm_id"], "region": f["farm__region"], "lat": f["farm__lat"], "lon": f["farm__lon"],
          "n": f["n"]} for f in farms]  # fmt: skip
    )
    query = request.GET.copy()
    query.pop("page", None)
    context = {
        "page": page, "total": qs.count(), "active": active, "sort": sort, "farm_map": farm_map,
        "query": query.urlencode(), "options": _filter_options(), "imported": PlotSeason.objects.exists(),
    }  # fmt: skip
    template = "orchards/_plot_results.html" if request.htmx else "orchards/plot_list.html"
    return render(request, template, context)


def plot_detail(request, ps_id: str):
    ps = get_object_or_404(PlotSeason.objects.select_related("farm"), ps_id=ps_id)
    samples = pd.DataFrame(
        list(ps.samples.values("day", "sample_date", "available_from", "weight_g", "juice_frac", "brix", "acid",
                               "fruit_count_mean", "fruit_drop_count"))  # fmt: skip
    )
    card = load_model_card(settings.MODEL_DIR)
    limits = card.processor or {}
    weather = season_weather(ps.farm.farm_id, ps.bloom_date)
    season_end = weather["date"].iloc[-1].date()
    totals = {
        "gdd": weather["cum_gdd"].iloc[-1],
        "rain": weather["rain_mm"].sum(),
        "hot_days": int(weather["hot_day"].sum()),
        "mean_temp": weather["tmean"].mean(),
    }
    issue_dates = list(ps.issue_dates.values("issue_idx", "tau_day", "issue_date"))
    processor = card.processor or {}
    tau_min = (ps.bloom_available_from - ps.bloom_date).days
    tau_max = processor.get("season_end_days", 480) - processor.get("booking_lead_days", 7)
    avail = pd.to_datetime(samples["available_from"]) if len(samples) else pd.Series([], dtype="datetime64[ns]")
    for d in issue_dates:
        d["samples_known"] = int((avail <= pd.Timestamp(d["issue_date"])).sum())
    return render(request, "orchards/plot_detail.html", {
        "ps": ps,
        "farm": ps.farm,
        "samples": samples.astype(object).where(samples.notna(), None).to_dict("records"),  # NaN shows as a dash
        "n_samples": len(samples),
        "sample_charts": charts.sample_charts(samples, limits) if len(samples) else "",
        "weather_charts": charts.weather_charts(weather),
        "totals": totals,
        "season_end": season_end,
        "issue_dates": issue_dates,
        "limits": limits,
        "tau_min": tau_min,
        "tau_max": tau_max,
        "first_tau": _initial_tau(request, issue_dates, tau_min, tau_max),
        "initial_mode": "ev" if request.GET.get("mode") == "ev" else "fixed",
    })  # fmt: skip


def _initial_tau(request, issue_dates, lo: int, hi: int) -> int:
    """The forecast day to open with: ?tau= if valid, else the first scheduled date."""
    raw = request.GET.get("tau", "")
    if raw.isdigit() and lo <= int(raw) <= hi:
        return int(raw)
    return issue_dates[0]["tau_day"] if issue_dates else lo
