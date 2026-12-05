"""Plotly figure builders. Each returns an HTML fragment; plotly.js itself is served once by the app."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ORANGE = "#f28c28"
GREEN = "#2f9e6e"
BLUE = "#2f6db5"
GREY = "#8a94a3"
REGION_COLORS = {
    "norte": "#f28c28", "noroeste": "#d9480f", "centro": "#2f6db5",
    "sul": "#2f9e6e", "sudoeste": "#7c4dbd", "triangulo_mineiro": "#c2255c",
}  # fmt: skip
CONFIG = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
LAYOUT = dict(
    template="plotly_white",
    font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Inter, sans-serif", size=12, color="#1f2933"),
    margin=dict(l=50, r=20, t=40, b=40),
    hoverlabel=dict(bgcolor="white"),
)


def _html(fig: go.Figure, div_id: str) -> str:
    """The chart's HTML, with a fresh element id on every render.

    HTMX "settles" a swap by giving a new element the old element's classes when both share an id, then
    restoring the new element's own classes about 20 ms later. That restore removes the `js-plotly-plot`
    class Plotly has just added, and every Plotly layout rule depends on it: titles, axis labels,
    legends and the toolbar then fall outside the chart. A unique id keeps HTMX from pairing the two.
    """
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG, div_id=f"{div_id}-{uuid.uuid4().hex[:8]}")


def farm_map(farms: Sequence[dict]) -> str:
    """farms: dicts with farm_id, region, lat, lon, n (plot-seasons shown)."""
    fig = go.Figure()
    df = pd.DataFrame(farms)
    if not df.empty:
        for region, g in df.groupby("region"):
            fig.add_trace(
                go.Scattergeo(
                    lat=g["lat"], lon=g["lon"], mode="markers", name=region.replace("_", " ").title(),
                    marker=dict(size=6 + 1.2 * g["n"] ** 0.5, color=REGION_COLORS.get(region, GREY), opacity=0.85,
                                line=dict(width=0.8, color="white")),
                    customdata=g[["farm_id", "n"]],
                    hovertemplate="%{customdata[0]}<br>%{customdata[1]} plot-seasons<extra>" + region + "</extra>",
                )  # fmt: skip
            )
    # The whole citrus belt stays in view whatever the filter, so the map doesn't jump around.
    fig.update_geos(
        projection_type="mercator", center=dict(lat=-21.4, lon=-48.8), lataxis_range=[-24.2, -18.7],
        lonaxis_range=[-51.6, -46.0], showland=True, landcolor="#f3efe7", showocean=True, oceancolor="#dbe9f6",
        showrivers=True, rivercolor="#9cc3e6", showcountries=True, countrycolor="#b8b2a7", showlakes=True,
        lakecolor="#dbe9f6", resolution=50, bgcolor="rgba(0,0,0,0)",
    )  # fmt: skip
    fig.update_layout(**{**LAYOUT, "margin": dict(l=10, r=10, t=40, b=10)}, height=460,
                      title="Farms in the selection (marker size: plot-seasons)",
                      legend=dict(orientation="v", x=1.0, y=0.5, title_text="Region"))  # fmt: skip
    return _html(fig, "farm-map")


def sample_charts(samples: pd.DataFrame, limits: dict) -> str:
    """Maturation samples of one season. samples: day, sample_date, weight_g, juice_frac, brix, acid,
    fruit_count_mean."""
    fig = make_subplots(
        rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.09, horizontal_spacing=0.09,
        subplot_titles=("Brix (°Bx)", "Acidity (%)", "Brix / acid ratio", "Juice fraction", "Fruit weight (g)",
                        "Fruit on marked trees (mean count)"),
    )  # fmt: skip
    s = samples.copy()
    s["ratio"] = s["brix"] / s["acid"]
    hover = "day %{x} · %{customdata}<br>%{y:.3f}<extra></extra>"
    dates = s["sample_date"].astype(str)
    panels = [
        ("brix", 1, 1, ORANGE), ("acid", 1, 2, BLUE), ("ratio", 2, 1, ORANGE),
        ("juice_frac", 2, 2, GREEN), ("weight_g", 3, 1, GREY), ("fruit_count_mean", 3, 2, GREEN),
    ]  # fmt: skip
    for col, r, c, color in panels:
        ok = s[col].notna()
        fig.add_trace(
            go.Scatter(x=s.loc[ok, "day"], y=s.loc[ok, col], mode="lines+markers", name=col, customdata=dates[ok],
                       line=dict(color=color, width=2), marker=dict(size=6), hovertemplate=hover, showlegend=False),
            row=r, col=c,
        )  # fmt: skip
    if limits:
        fig.add_hrect(y0=limits["ratio_min"], y1=limits["ratio_max"], fillcolor=GREEN, opacity=0.08, line_width=0,
                      row=2, col=1)  # fmt: skip
        for y in (limits["ratio_min"], limits["ratio_max"]):
            fig.add_hline(y=y, line=dict(color=GREEN, dash="dash", width=1), row=2, col=1)
        fig.add_hline(y=limits["juice_min"], line=dict(color=GREEN, dash="dash", width=1), row=2, col=2)
        fig.add_hline(y=limits["brix_min"], line=dict(color=GREEN, dash="dash", width=1), row=1, col=1)
    for c in (1, 2):
        fig.update_xaxes(title_text="days since bloom", row=3, col=c)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=50, r=20, t=90, b=40)}, height=760,
                      title=dict(text="Maturation samples <span style='font-size:12px;color:#6b7785'>"
                                      "(dashed: processor limits; shaded: accepted ratio range)</span>", y=0.98))  # fmt: skip
    return _html(fig, "sample-charts")


def weather_charts(weather: pd.DataFrame) -> str:
    """weather: day, date, tmean, rain_mm, cum_gdd, cum_deficit_mm (days 0..480 since bloom)."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=("Heat: daily mean temperature and accumulated GDD", "Water: daily rain and accumulated deficit"),
    )  # fmt: skip
    dates = weather["date"].dt.strftime("%Y-%m-%d")
    fig.add_trace(go.Scatter(x=weather["day"], y=weather["tmean"], name="mean temperature (°C)", customdata=dates,
                             line=dict(color="#e8a87c", width=1),
                             hovertemplate="%{customdata}: %{y:.1f} °C<extra></extra>"),
                  row=1, col=1, secondary_y=False)  # fmt: skip
    fig.add_trace(go.Scatter(x=weather["day"], y=weather["cum_gdd"], name="accumulated GDD", customdata=dates,
                             line=dict(color=ORANGE, width=2.5),
                             hovertemplate="%{customdata}: %{y:.0f} GDD<extra></extra>"),
                  row=1, col=1, secondary_y=True)  # fmt: skip
    fig.add_trace(go.Bar(x=weather["day"], y=weather["rain_mm"], name="rain (mm)", marker_color=BLUE, customdata=dates,
                         hovertemplate="%{customdata}: %{y:.1f} mm<extra></extra>"),
                  row=2, col=1, secondary_y=False)  # fmt: skip
    fig.add_trace(go.Scatter(x=weather["day"], y=weather["cum_deficit_mm"], name="accumulated deficit (ET0 − rain, mm)",
                             customdata=dates, line=dict(color="#c2255c", width=2),
                             hovertemplate="%{customdata}: %{y:.0f} mm<extra></extra>"),
                  row=2, col=1, secondary_y=True)  # fmt: skip
    fig.update_yaxes(title_text="°C", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="GDD", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="mm/day", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="mm", row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="days since bloom", row=2, col=1)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=50, r=20, t=90, b=40)}, height=580,
                      title=dict(text="Season weather (observed)", y=0.98),
                      legend=dict(orientation="h", y=-0.14))  # fmt: skip
    return _html(fig, "weather-charts")


TRUTH = "#1b7f4c"


def _band(fig, x, lo, hi, color, name, row, col, legend=False):
    """A shaded P10-P90 band."""
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"),
                  row=row, col=col)  # fmt: skip
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=f"rgba({r},{g},{b},0.15)", name=name, showlegend=legend, legendgroup=name,
                             hoverinfo="skip"), row=row, col=col)  # fmt: skip


def forecast_charts(f, samples: pd.DataFrame, truth=None) -> str:
    """Forecast panel: J(d) on top, then the predicted curves with the plot's samples.

    truth (optional, synthetic data only): services.model_service.Truth, drawn as dashed green lines with
    the oracle's best day.

    f: services.model_service.Forecast. samples: day, sample_date, available_from, brix, acid, juice_frac,
    weight_g. Samples whose lab result was available by the issue date are drawn filled; later ones hollow.
    """
    p = f.processor
    days = f.days
    fig = make_subplots(
        rows=3, cols=3, vertical_spacing=0.09, horizontal_spacing=0.07,
        specs=[[{"colspan": 3}, None, None], [{}, {}, {}], [{}, {}, {}]],
        row_heights=[0.38, 0.31, 0.31],
        subplot_titles=("Expected juice per hectare if harvested on each day (kg/ha)", "Brix (°Bx)", "Acidity (%)",
                        "Brix / acid ratio", "Juice fraction", "Fruit weight (g)", "Fruit retention (share on tree)"),
    )  # fmt: skip
    dates = (f.bloom_date + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")

    # --- J(d): feasible vs not, under the real limits
    feasible = (
        (f.ratio >= p["ratio_min"]) & (f.ratio <= p["ratio_max"]) & (f.curves["juice_frac"] >= p["juice_min"])
        & (f.curves["brix"] >= p["brix_min"])
    )  # fmt: skip
    in_window = (days >= f.window_start) & (days <= p["season_end_days"])
    for mask, name, style in (
        (feasible & in_window, "meets the limits", dict(color=ORANGE, width=3)),
        (~feasible & in_window, "fails a limit", dict(color=GREY, width=2, dash="dot")),
        (~in_window, "before the booking window", dict(color="#c9c3b8", width=1.5)),
    ):
        fig.add_trace(go.Scatter(x=days, y=np.where(mask, f.juice_kg_ha, np.nan), name=name, line=style,
                                 customdata=dates, connectgaps=False,
                                 hovertemplate="day %{x} · %{customdata}<br>%{y:,.0f} kg/ha<extra>" + name + "</extra>"),
                      row=1, col=1)  # fmt: skip
    fig.add_vrect(x0=days[0], x1=f.window_start, fillcolor="#8a94a3", opacity=0.08, line_width=0, row=1, col=1)
    if f.ev is not None:
        lo, hi = f.ev.bands["juice_kg_ha"]
        _band(fig, days, lo, hi, "#2f6db5", "J range across samples (P10–P90)", 1, 1, legend=True)
        fig.add_trace(go.Scatter(x=days, y=f.ev.expected_value, name="expected value (rejection risk counted)",
                                 line=dict(color="#7c4dbd", width=2.2), customdata=dates,
                                 hovertemplate="day %{x} · %{customdata}<br>expected %{y:,.0f} kg/ha<extra></extra>"),
                      row=1, col=1)  # fmt: skip
        q10, _, q90 = f.ev.date_quantiles
        fig.add_vrect(x0=q10, x1=q90, fillcolor=ORANGE, opacity=0.12, line_width=0, row=1, col=1,
                      annotation_text="best day, 80% range", annotation_position="top left",
                      annotation_font_size=10)  # fmt: skip
    if truth is not None:
        fig.add_trace(go.Scatter(x=truth.days, y=truth.juice_kg_ha, name="true (simulator)", legendgroup="truth",
                                 line=dict(color=TRUTH, width=1.8, dash="dash"), customdata=dates,
                                 hovertemplate="day %{x} · %{customdata}<br>true %{y:,.0f} kg/ha<extra></extra>"),
                      row=1, col=1)  # fmt: skip
        if truth.status == "feasible":
            fig.add_trace(go.Scatter(x=[truth.t_star_day], y=[truth.j_star], mode="markers", name="true best day",
                                     marker=dict(size=12, color=TRUTH, symbol="diamond", line=dict(width=1, color="white")),
                                     hovertemplate=f"true best day: {truth.t_star_day}<br>%{{y:,.0f}} kg/ha<extra></extra>"),
                          row=1, col=1)  # fmt: skip
    fig.add_trace(go.Scatter(x=[f.day], y=[f.value], mode="markers+text", name="recommended",
                             marker=dict(size=14, color=ORANGE, symbol="star", line=dict(width=1, color="white")),
                             text=[f"harvest {f.recommended_date:%Y-%m-%d}"], textposition="top center",
                             hovertemplate=f"recommended: day {f.day}<br>%{{y:,.0f}} kg/ha<extra></extra>"),
                  row=1, col=1)  # fmt: skip

    # --- curves with samples
    s = samples.copy()
    if len(s):
        s["ratio"] = s["brix"] / s["acid"]
        known = pd.to_datetime(s["available_from"]) <= f.issue_date
    panels = [("brix", "brix", 2, 1), ("acid", "acid", 2, 2), ("ratio", None, 2, 3), ("juice_frac", "juice_frac", 3, 1),
              ("weight_g", "weight_g", 3, 2), ("retention", None, 3, 3)]  # fmt: skip
    for key, sample_col, r, c in panels:
        y = f.ratio if key == "ratio" else f.curves[key]
        if f.ev is not None:
            _band(fig, days, *f.ev.bands[key], "#2f6db5", "forecast range (P10–P90)", r, c, legend=(r, c) == (2, 1))
        fig.add_trace(go.Scatter(x=days, y=y, mode="lines", line=dict(color=BLUE, width=2.2), name="forecast",
                                 showlegend=(r, c) == (2, 1), legendgroup="forecast", customdata=dates,
                                 hovertemplate="day %{x} · %{customdata}<br>forecast %{y:.3f}<extra></extra>"),
                      row=r, col=c)  # fmt: skip
        if truth is not None:
            ty = truth.ratio if key == "ratio" else truth.curves[key]
            fig.add_trace(go.Scatter(x=truth.days, y=ty, mode="lines", line=dict(color=TRUTH, width=1.6, dash="dash"),
                                     name="true (simulator)", showlegend=False, legendgroup="truth", customdata=dates,
                                     hovertemplate="day %{x} · %{customdata}<br>true %{y:.3f}<extra></extra>"),
                          row=r, col=c)  # fmt: skip
        col = "ratio" if key == "ratio" else sample_col
        if col and len(s):
            for mask, label, marker in (
                (known, "samples known at the forecast date", dict(size=7, color=GREEN)),
                (~known, "later samples (not used)", dict(size=7, color="rgba(0,0,0,0)", line=dict(width=1.3, color=GREY))),
            ):
                ok = mask & s[col].notna()
                fig.add_trace(go.Scatter(x=s.loc[ok, "day"], y=s.loc[ok, col], mode="markers", marker=marker, name=label,
                                         showlegend=(r, c) == (2, 1), legendgroup=label,
                                         customdata=s.loc[ok, "sample_date"].astype(str),
                                         hovertemplate="sample %{customdata} (day %{x})<br>%{y:.3f}<extra>" + label + "</extra>"),
                              row=r, col=c)  # fmt: skip
    fig.add_hrect(y0=p["ratio_min"], y1=p["ratio_max"], fillcolor=GREEN, opacity=0.07, line_width=0, row=2, col=3)
    fig.add_hline(y=p["ratio_min"], line=dict(color=GREEN, dash="dash", width=1), row=2, col=3)
    fig.add_hline(y=p["ratio_min"] + f.margin, line=dict(color=ORANGE, dash="dot", width=1), row=2, col=3,
                  annotation_text=f"decision limit (+{f.margin:g} margin)", annotation_font_size=10,
                  annotation_position="bottom right")  # fmt: skip
    fig.add_hline(y=p["juice_min"], line=dict(color=GREEN, dash="dash", width=1), row=3, col=1)
    fig.add_hline(y=p["brix_min"], line=dict(color=GREEN, dash="dash", width=1), row=2, col=1)

    # forecast date and recommendation on every panel
    for r, c in [(1, 1), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]:
        fig.add_vline(x=f.tau_day, line=dict(color="#1f2933", dash="dash", width=1), row=r, col=c)
        fig.add_vline(x=f.day, line=dict(color=ORANGE, dash="dot", width=1.5), row=r, col=c)
        if truth is not None and truth.status == "feasible":
            fig.add_vline(x=truth.t_star_day, line=dict(color=TRUTH, dash="dot", width=1.2), row=r, col=c)
    fig.add_annotation(x=f.tau_day, y=1, yref="y domain", xref="x", text="forecast date", showarrow=False,
                       xanchor="right", yanchor="top", font=dict(size=10, color="#1f2933"), row=1, col=1)  # fmt: skip
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="days since bloom", row=3, col=c)
    fig.update_xaxes(title_text="days since bloom", row=1, col=1)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=55, r=20, t=50, b=40)}, height=980,
                      legend=dict(orientation="h", y=-0.06, x=0))  # fmt: skip
    return _html(fig, "forecast-charts")


def run_charts(breakdowns: dict) -> str:
    """Batch-run regret by lead time, Huanglongbing (HLB) level and cohort."""
    order = {"lead_bucket": ["asap", "<=30", "31-60", "61-120", ">120"], "hlb": ["<5%", "5-15%", "15-30%", ">=30%"]}
    panels = [("lead_bucket", "lead_bucket", "Regret by days from forecast to best day"),
              ("hlb", "hlb_bucket", "Regret by Huanglongbing (HLB) level"),
              ("cohort", "cohort", "Regret by farm cohort")]  # fmt: skip
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[2] for p in panels], horizontal_spacing=0.08)
    for c, (name, key, _) in enumerate(panels, start=1):
        rows = {r[key]: r for r in breakdowns.get(name, [])}
        labels = [k for k in order.get(name, sorted(rows)) if k in rows]
        values = [100 * (rows[k]["regret_mean"] or 0) for k in labels]
        counts = [rows[k]["issues"] for k in labels]
        fig.add_trace(go.Bar(x=labels, y=values, marker_color=ORANGE, customdata=counts, showlegend=False,
                             text=[f"{v:.1f}%" for v in values], textposition="outside",
                             hovertemplate="%{x}: %{y:.2f}% regret<br>%{customdata} issue dates<extra></extra>"),
                      row=1, col=c)  # fmt: skip
        fig.update_yaxes(title_text="regret (%)" if c == 1 else None, rangemode="tozero", row=1, col=c)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=50, r=20, t=60, b=50)}, height=380)
    return _html(fig, "run-charts")


def farm_calendar(sim) -> str:
    """Farm harvest calendar on the simulated date: one row per active plot-season."""
    rows = [s for s in sim.active if s.forecast is not None]
    fig = go.Figure()
    if not rows:
        return ""
    labels = [f"{s.ps.plot_id.split('-')[-1]} · {s.ps.variety} {s.ps.crop_year}" for s in rows]
    today = pd.Timestamp(sim.today)
    starts = [s.forecast.bloom_date + pd.Timedelta(days=s.forecast.window_start) for s in rows]
    ends = [s.forecast.bloom_date + pd.Timedelta(days=s.forecast.processor["season_end_days"]) for s in rows]
    # candidate window: from today + booking lead to the end of the season
    fig.add_trace(go.Bar(y=labels, x=[(e - st).days * 86400000 for st, e in zip(starts, ends)], base=starts,
                         orientation="h", marker_color="rgba(138,148,163,0.18)", name="candidate days",
                         hovertemplate="candidate days %{base|%Y-%m-%d} – %{x}<extra></extra>"))  # fmt: skip
    if sim.mode == "ev":
        lo = [s.forecast.date_of(s.forecast.ev.date_quantiles[0]) for s in rows]
        hi = [s.forecast.date_of(s.forecast.ev.date_quantiles[2]) for s in rows]
        fig.add_trace(go.Bar(y=labels, x=[(h - l).days * 86400000 for l, h in zip(lo, hi)], base=lo, orientation="h",
                             marker_color="rgba(242,140,40,0.35)", name="best day, 80% range",
                             customdata=[[l.strftime("%Y-%m-%d"), h.strftime("%Y-%m-%d")] for l, h in zip(lo, hi)],
                             hovertemplate="best day likely %{customdata[0]} – %{customdata[1]}<extra></extra>"))  # fmt: skip
    rec = [s.forecast.recommended_date for s in rows]
    status = [s.forecast.status for s in rows]
    fig.add_trace(go.Scatter(
        y=labels, x=rec, mode="markers", name="recommended harvest",
        marker=dict(size=15, symbol=["star" if st == "feasible" else "x" for st in status],
                    color=[ORANGE if st == "feasible" else "#b42318" for st in status], line=dict(width=1, color="white")),
        customdata=[[d.strftime("%Y-%m-%d"), (d - today).days, st, s.forecast.value / 1000]
                    for d, st, s in zip(rec, status, rows)],
        hovertemplate="%{customdata[0]} (in %{customdata[1]} days)<br>%{customdata[2]} · %{customdata[3]:.1f} t/ha<extra></extra>",
    ))  # fmt: skip
    truths = [(lab, s.forecast.bloom_date + pd.Timedelta(days=s.truth.t_star_day)) for lab, s in zip(labels, rows)
              if s.truth is not None and s.truth.status == "feasible"]  # fmt: skip
    if truths:
        fig.add_trace(go.Scatter(y=[t[0] for t in truths], x=[t[1] for t in truths], mode="markers",
                                 name="true best day (synthetic)",
                                 marker=dict(size=11, symbol="diamond", color=TRUTH, line=dict(width=1, color="white")),
                                 hovertemplate="true best day %{x|%Y-%m-%d}<extra></extra>"))  # fmt: skip
    fig.add_vline(x=today, line=dict(color="#1f2933", dash="dash", width=1.2))
    fig.add_annotation(x=today, y=1.02, yref="paper", text="today", showarrow=False, font=dict(size=11))
    fig.update_xaxes(type="date", title_text="date")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(**{**LAYOUT, "margin": dict(l=150, r=20, t=50, b=50)}, barmode="overlay",
                      height=140 + 55 * len(rows), title="Harvest calendar", legend=dict(orientation="h", y=-0.25))
    return _html(fig, "farm-calendar")


def farm_weather(weather: pd.DataFrame) -> str:
    """The farm's observed weather for the last few months (through yesterday)."""
    if weather is None or weather.empty:
        return ""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=weather["date"], y=weather["rain_mm"], name="rain (mm)", marker_color=BLUE,
                         hovertemplate="%{x|%Y-%m-%d}: %{y:.1f} mm<extra></extra>"), secondary_y=False)  # fmt: skip
    fig.add_trace(go.Scatter(x=weather["date"], y=weather["tmean"], name="mean temperature (°C)",
                             line=dict(color=ORANGE, width=2),
                             hovertemplate="%{x|%Y-%m-%d}: %{y:.1f} °C<extra></extra>"), secondary_y=True)  # fmt: skip
    fig.update_yaxes(title_text="mm/day", secondary_y=False)
    fig.update_yaxes(title_text="°C", secondary_y=True, tickformat=".0f", showgrid=False)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=50, r=50, t=50, b=40)}, height=280,
                      title=f"Observed weather, last {len(weather)} days", legend=dict(orientation="h", y=-0.2))
    return _html(fig, "farm-weather")
