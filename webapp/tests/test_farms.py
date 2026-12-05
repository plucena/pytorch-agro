"""W7: farm simulation (pick a farm and a "today" date; forecast with the data known by then)."""

from __future__ import annotations

import datetime as dt

from django.urls import reverse

from orchards.models import Farm, PlotSeason
from services.farm_simulation import date_range, default_date, recent_weather, simulate_farm

from .test_forecasts import ForecastTestCase


class FarmSimulationTestCase(ForecastTestCase):
    def setUp(self):
        super().setUp()
        # a farm with seasons in more than one crop year, so some date hides a later season
        self.farm = max(Farm.objects.all(), key=lambda f: f.plot_seasons.values("crop_year").distinct().count())
        self.first = self.farm.plot_seasons.order_by("bloom_date").first()

    def mid_season(self) -> dt.date:
        """A date inside the first season's harvest window."""
        lo, hi = self.service.tau_range(self.first.ps_id)
        return self.first.bloom_date + dt.timedelta(days=(lo + hi) // 2)


class SimulateFarmTests(FarmSimulationTestCase):
    def test_hides_seasons_not_yet_bloomed(self):
        today = self.mid_season()
        sim = simulate_farm(self.farm, today)
        shown = {s.ps.ps_id for s in sim.seasons}
        for ps in self.farm.plot_seasons.all():
            self.assertEqual(ps.ps_id in shown, ps.bloom_available_from <= today, ps.ps_id)
        self.assertEqual(sim.hidden_future, self.farm.plot_seasons.count() - len(shown))
        self.assertGreater(sim.hidden_future, 0)

    def test_forecast_matches_the_service_at_days_since_bloom(self):
        today = self.mid_season()
        sim = simulate_farm(self.farm, today)
        self.assertTrue(sim.active)
        for s in sim.active:
            tau = (today - s.ps.bloom_date).days
            self.assertEqual(s.tau, tau)
            f = self.service.forecast(s.ps.ps_id, tau)
            self.assertEqual((s.forecast.day, s.forecast.status), (f.day, f.status))
            self.assertEqual(s.days_to_pick, f.day - tau)
            self.assertIsNotNone(s.truth)
            self.assertIsNone(s.range_dates)

    def test_ev_mode_matches_the_service(self):
        today = self.mid_season()
        sim = simulate_farm(self.farm, today, mode="ev", with_truth=False)
        for s in sim.active:
            f = self.service.forecast_ev(s.ps.ps_id, s.tau)
            self.assertEqual((s.forecast.day, s.forecast.status), (f.day, f.status))
            lo, hi = s.range_dates
            self.assertLessEqual(lo, hi)
            self.assertIsNone(s.truth)

    def test_closed_after_the_harvest_window(self):
        _, hi = self.service.tau_range(self.first.ps_id)
        today = self.first.bloom_date + dt.timedelta(days=hi + 1)
        if today > date_range(self.farm, self.service.processor)[1]:
            self.skipTest("no date after this season's window is in range")
        sim = simulate_farm(self.farm, today)
        s = next(s for s in sim.seasons if s.ps.ps_id == self.first.ps_id)
        self.assertEqual(s.state, "closed")
        self.assertIsNone(s.forecast)
        self.assertNotIn(s, sim.active)

    def test_only_lab_results_known_by_today(self):
        today = self.mid_season()
        sim = simulate_farm(self.farm, today)
        for s in sim.seasons:
            known = s.ps.samples.filter(available_from__lte=today)
            self.assertEqual(s.samples_known, known.count())
            if s.last_sample:
                self.assertEqual(s.last_sample["date"], known.order_by("day").last().sample_date)
            self.assertLess(s.samples_known, s.ps.samples.count() + 1)

    def test_weather_stops_yesterday(self):
        today = self.mid_season()
        w = recent_weather(self.farm.farm_id, today, days=30)
        self.assertEqual(len(w), 30)
        self.assertEqual(w["date"].iloc[-1].date(), today - dt.timedelta(days=1))
        self.assertFalse(w[["tmean", "rain_mm"]].isna().any().any())

    def test_heat_grows_with_the_date(self):
        today = self.mid_season()
        a = next(s for s in simulate_farm(self.farm, today).seasons if s.ps.ps_id == self.first.ps_id)
        b = next(s for s in simulate_farm(self.farm, today + dt.timedelta(days=14)).seasons
                 if s.ps.ps_id == self.first.ps_id)  # fmt: skip
        self.assertGreater(b.cum_gdd, a.cum_gdd)

    def test_range_covers_every_season(self):
        lo, hi = date_range(self.farm, self.service.processor)
        self.assertEqual(lo, min(ps.bloom_available_from for ps in self.farm.plot_seasons.all()))
        self.assertLessEqual(lo, default_date(self.farm))
        self.assertLess(lo, hi)


class FarmPageTests(FarmSimulationTestCase):
    def test_farm_list(self):
        r = self.client.get(reverse("farm_list"))
        self.assertEqual(r.status_code, 200)
        for farm in Farm.objects.all():
            self.assertContains(r, farm.farm_id)
        r = self.client.get(reverse("farm_list"), {"q": self.farm.farm_id})
        self.assertEqual(list(r.context["farms"]), [self.farm])

    def test_detail_and_results(self):
        r = self.client.get(reverse("farm_detail", args=[self.farm.farm_id]))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "Today is")
        today = self.mid_season()
        url = reverse("farm_results", args=[self.farm.farm_id])
        for mode in ("fixed", "ev"):
            r = self.client.get(url, {"date": today.isoformat(), "mode": mode, "truth": "1"})
            self.assertEqual(r.status_code, 200)
            self.assertContains(r, "Harvest calendar")
            self.assertContains(r, self.first.ps_id)
            self.assertEqual(r.context["sim"].today, today)
        self.assertContains(r, "Best day, 80% range")

    def test_bad_requests(self):
        url = reverse("farm_results", args=[self.farm.farm_id])
        lo, hi = date_range(self.farm, self.service.processor)
        for params in ({"date": "yesterday"}, {"date": (lo - dt.timedelta(days=1)).isoformat()},
                       {"date": (hi + dt.timedelta(days=1)).isoformat()}, {"date": lo.isoformat(), "mode": "max"}):  # fmt: skip
            self.assertEqual(self.client.get(url, params).status_code, 400, params)
        self.assertEqual(self.client.get(reverse("farm_detail", args=["NOPE"])).status_code, 404)

    def test_api(self):
        today = self.mid_season()
        url = reverse("api_farm_forecast", args=[self.farm.farm_id])
        data = self.client.get(url, {"date": today.isoformat(), "mode": "ev"}).json()
        sim = simulate_farm(self.farm, today, mode="ev")
        self.assertEqual(data["date"], today.isoformat())
        self.assertEqual(data["hidden_future_seasons"], sim.hidden_future)
        self.assertEqual([s["ps_id"] for s in data["seasons"]], [s.ps.ps_id for s in sim.seasons])
        for row, s in zip(data["seasons"], sim.seasons):
            self.assertEqual(row["state"], s.state)
            if s.forecast:
                self.assertEqual(row["recommended_date"], s.forecast.recommended_date.date().isoformat())
                self.assertEqual(len(row["best_day_range"]), 2)
                self.assertIn("truth", row)
        no_truth = self.client.get(url, {"date": today.isoformat(), "truth": "0"}).json()
        self.assertTrue(all("truth" not in row for row in no_truth["seasons"]))
        self.assertEqual(self.client.get(url, {"date": "bad"}).status_code, 400)
        self.assertEqual(self.client.get(reverse("api_farm_forecast", args=["NOPE"])).status_code, 404)

    def test_plot_page_links_to_the_farm(self):
        ps = PlotSeason.objects.get(ps_id=self.first.ps_id)
        first_issue = ps.issue_dates.order_by("issue_idx").first().issue_date
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]))
        self.assertContains(r, f"{reverse('farm_detail', args=[self.farm.farm_id])}?date={first_issue.isoformat()}")
