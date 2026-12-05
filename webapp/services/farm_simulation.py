"""Farm simulation (W7): pick a farm and a "today" date; forecast every plot with the data known by then.

Only seasons whose bloom was confirmed by today are shown (a later season would reveal the future).
Each active season is forecast at tau = today - bloom with the usual availability rules: lab results
available by today, weather observed through yesterday, historical weather scenarios afterwards.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import pandas as pd

from orchards.models import Farm, PlotSeason
from pytorch_agro.config import ProcessorConfig
from django.conf import settings

from services.model_service import Forecast, ModelService, Truth
from services.weather import _store

RECENT_WEATHER_DAYS = 90


@dataclass
class SeasonStatus:
    ps: PlotSeason
    state: str  # "active" or "closed" (harvest window over)
    tau: int  # days since bloom on the simulated date
    samples_known: int  # lab results available by the simulated date
    last_sample: dict | None  # latest lab result known by today
    cum_gdd: float | None  # heat accumulated since bloom, through yesterday
    forecast: Forecast | None = None
    truth: Truth | None = None

    @property
    def days_to_pick(self) -> int | None:
        return None if self.forecast is None else self.forecast.day - self.tau

    @property
    def range_dates(self) -> tuple | None:
        """P10 and P90 dates of the true best day (expected-value mode only)."""
        f = self.forecast
        if f is None or f.ev is None:
            return None
        return f.date_of(f.ev.date_quantiles[0]), f.date_of(f.ev.date_quantiles[2])

    @property
    def truth_date(self):
        if self.truth is None or self.truth.status != "feasible":
            return None
        return self.forecast.bloom_date + pd.Timedelta(days=self.truth.t_star_day)


@dataclass
class FarmSimulation:
    farm: Farm
    today: dt.date
    mode: str
    seasons: list[SeasonStatus] = field(default_factory=list)
    hidden_future: int = 0  # seasons that exist but bloom after today (not shown)
    weather: pd.DataFrame | None = None  # recent observed weather, through yesterday

    @property
    def active(self) -> list[SeasonStatus]:
        return [s for s in self.seasons if s.state == "active"]

    @property
    def mean_juice_t_ha(self) -> float | None:
        """Average expected juice per hectare over active plots (plot areas aren't in the data)."""
        values = [s.forecast.value for s in self.active if s.forecast]
        return sum(values) / len(values) / 1000 if values else None

    @property
    def weather_known_through(self) -> dt.date:
        return self.today - dt.timedelta(days=1)

    @property
    def next_pick(self):
        """The earliest recommended harvest among active plots that are expected to meet the limits."""
        picks = [s for s in self.active if s.forecast and s.forecast.status == "feasible"]
        return min(picks, key=lambda s: s.forecast.day - s.tau) if picks else None


def date_range(farm: Farm, processor: ProcessorConfig) -> tuple[dt.date, dt.date]:
    """Simulated dates with at least one season to show: first bloom confirmation to the last harvest window."""
    seasons = farm.plot_seasons.all()
    lo = min(s.bloom_available_from for s in seasons)
    hi = max(s.bloom_date + dt.timedelta(days=processor.season_end_days - processor.booking_lead_days) for s in seasons)
    return lo, hi


def default_date(farm: Farm) -> dt.date:
    """Mid-season of the farm's first season: a date where forecasts are interesting."""
    first = farm.plot_seasons.order_by("bloom_date").first()
    return first.bloom_date + dt.timedelta(days=220)


def recent_weather(farm_id: str, today: dt.date, days: int = RECENT_WEATHER_DAYS) -> pd.DataFrame:
    """Observed daily weather for the `days` before today (weather for a day is known the next day)."""
    store = _store(str(settings.DATA_DIR))
    f = store.farm_index[farm_id]
    end = store.index_of(pd.Timestamp(today)) - 1
    start = max(0, end - days + 1)
    idx = list(range(start, end + 1))
    values = store.values[f, idx]
    return pd.DataFrame({"date": store.dates[idx], "tmean": values[:, 2], "rain_mm": values[:, 3]})


def _cum_gdd(store, farm_id: str, bloom: dt.date, today: dt.date, base: float, cap: float) -> float:
    f = store.farm_index[farm_id]
    a, b = store.index_of(pd.Timestamp(bloom)), store.index_of(pd.Timestamp(today)) - 1
    if b < a:
        return 0.0
    tmean = store.values[f, a : b + 1, 2]
    return float(((tmean.clip(max=cap) - base).clip(min=0)).sum())


def simulate_farm(farm: Farm, today: dt.date, mode: str = "fixed", processor: ProcessorConfig | None = None,
                  with_truth: bool = True) -> FarmSimulation:  # fmt: skip
    service = ModelService.get()
    processor = processor or service.processor
    sim = FarmSimulation(farm=farm, today=today, mode=mode)
    all_seasons = list(farm.plot_seasons.order_by("plot_id", "crop_year"))
    visible = [s for s in all_seasons if s.bloom_available_from <= today]
    sim.hidden_future = len(all_seasons) - len(visible)

    from pytorch_agro.config import load_data_config

    features = load_data_config(settings.DATA_CONFIG).features
    store = _store(str(settings.DATA_DIR))
    for ps in visible:
        tau = (today - ps.bloom_date).days
        known = ps.samples.filter(available_from__lte=today).order_by("day")
        last = known.last()
        last_sample = None
        if last is not None:
            last_sample = {"date": last.sample_date, "brix": last.brix, "acid": last.acid, "ratio": last.ratio,
                           "juice": last.juice_frac, "weight": last.weight_g}  # fmt: skip
        _, hi = service.tau_range(ps.ps_id, processor)
        status = SeasonStatus(
            ps=ps, state="active" if tau <= hi else "closed", tau=tau, samples_known=known.count(),
            last_sample=last_sample,
            cum_gdd=_cum_gdd(store, farm.farm_id, ps.bloom_date, today, features.gdd_base, features.gdd_cap),
        )  # fmt: skip
        if status.state == "active":
            f = service.forecast_ev(ps.ps_id, tau, processor) if mode == "ev" else service.forecast(ps.ps_id, tau, processor)
            status.forecast = f
            status.truth = service.truth(f) if with_truth else None
        sim.seasons.append(status)
    sim.weather = recent_weather(farm.farm_id, today)
    return sim
