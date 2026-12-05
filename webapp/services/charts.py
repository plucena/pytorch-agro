"""Plotly figure builders. Each returns an HTML fragment; plotly.js itself is served once by the app."""

from __future__ import annotations

from collections.abc import Sequence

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
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG, div_id=div_id)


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
