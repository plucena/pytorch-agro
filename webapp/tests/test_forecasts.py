"""W3: forecasts with hybrid_v1 (ModelService and the forecast panel)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from django.conf import settings
from django.urls import reverse

from orchards.models import PlotSeason
from pytorch_agro.decision.rule import decide
from pytorch_agro.evaluate import decision_processor
from services.model_service import ModelService, OutOfScope

from .test_orchards import ImportedDataTestCase


class ForecastTestCase(ImportedDataTestCase):
    def setUp(self):
        super().setUp()
        self.service = ModelService.get()  # the committed models/hybrid_v1 on the small test dataset

    def some_issues(self, n=4):
        rows = []
        for ps in PlotSeason.objects.order_by("ps_id")[:n]:
            d = ps.issue_dates.order_by("issue_idx")[1]
            rows.append((ps.ps_id, d.tau_day))
        return rows


class ModelServiceTests(ForecastTestCase):
    def test_matches_the_library(self):
        """The app is a thin layer: same day and status as calling pytorch_agro directly."""
        s = self.service
        for ps_id, tau in self.some_issues():
            f = s.forecast(ps_id, tau)
            pred = s.model.predict(s.tables, pd.DataFrame({"ps_id": [ps_id], "tau_day": [tau]}))
            dec = decide(pred.curves, pred.fruits_per_ha, pred.days, np.array([tau]),
                         decision_processor(s.processor, s.model.val_margin_))  # fmt: skip
            self.assertEqual((f.day, f.status), (int(dec.day[0]), str(dec.status[0])))
            self.assertEqual(f.window_start, tau + s.processor.booking_lead_days)
            self.assertGreaterEqual(f.day, f.window_start)
            self.assertEqual(len(f.juice_kg_ha), len(f.days))
            self.assertEqual(f.recommended_date, f.bloom_date + pd.Timedelta(days=f.day))

    def test_scope_and_range(self):
        outside = self.plots.loc[~self.plots["split"].isin(settings.APP_SPLITS), "ps_id"].iloc[0]
        with self.assertRaises(OutOfScope):
            self.service.forecast(outside, 200)
        ps_id = PlotSeason.objects.first().ps_id
        lo, hi = self.service.tau_range(ps_id)
        for tau in (lo - 1, hi + 1):
            with self.assertRaises(OutOfScope):
                self.service.forecast(ps_id, tau)
        self.service.forecast(ps_id, lo)
        self.service.forecast(ps_id, hi)


class ForecastPanelTests(ForecastTestCase):
    def test_panel_defaults_to_the_first_scheduled_date(self):
        ps = PlotSeason.objects.first()
        r = self.client.get(reverse("forecast_panel", args=[ps.ps_id]))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.context["f"].tau_day, ps.issue_dates.order_by("issue_idx").first().tau_day)
        self.assertContains(r, 'id="forecast-charts-')
        self.assertNotContains(r, "<html")

    def test_panel_counts_only_samples_known_at_the_forecast_date(self):
        ps = PlotSeason.objects.first()
        d = ps.issue_dates.order_by("issue_idx")[3]
        r = self.client.get(reverse("forecast_panel", args=[ps.ps_id]), {"tau": d.tau_day})
        self.assertEqual(r.context["n_known"], ps.samples.filter(available_from__lte=d.issue_date).count())
        self.assertEqual(r.context["n_samples"], ps.samples.count())

    def test_bad_requests(self):
        ps = PlotSeason.objects.first()
        url = reverse("forecast_panel", args=[ps.ps_id])
        self.assertEqual(self.client.get(url, {"tau": "abc"}).status_code, 400)
        self.assertEqual(self.client.get(url, {"tau": "2"}).status_code, 400)
        self.assertEqual(self.client.get(reverse("forecast_panel", args=["NOPE-1-2022"])).status_code, 404)

    def test_detail_page_embeds_the_panel(self):
        ps = PlotSeason.objects.first()
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]))
        self.assertContains(r, reverse("forecast_panel", args=[ps.ps_id]))
        lo, hi = self.service.tau_range(ps.ps_id)
        self.assertContains(r, f'min="{lo}" max="{hi}"')


# ---------------------------------------------------------------------- W4: truth overlay and limits


class TruthTests(ForecastTestCase):
    def test_truth_matches_agro_backtest(self):
        """The app scores a forecast exactly like the library's backtest (same oracle, same regret)."""
        from pytorch_agro.evaluate import backtest

        s = self.service
        scored = backtest(s.tables, s.model, "test", s.processor, margin=s.margin).set_index(["ps_id", "tau_day"])
        for ps_id, tau in self.some_issues(6):
            f = s.forecast(ps_id, tau)
            t = s.truth(f)
            ref = scored.loc[(ps_id, tau)]
            self.assertEqual(f.day, ref["pred_day"])
            self.assertEqual((t.t_star_day, t.status), (ref["t_star_day"], ref["oracle_status"]))
            self.assertEqual(t.violates, bool(ref["violates_limits"]))
            if t.regret is None:
                self.assertTrue(np.isnan(ref["regret"]))
            else:
                self.assertAlmostEqual(t.regret, ref["regret"], places=9)

    def test_changing_limits_reruns_only_the_decision(self):
        s = self.service
        ps_id, tau = self.some_issues(1)[0]
        base = s.forecast(ps_id, tau)
        calls = s.network_calls
        strict = s.forecast(ps_id, tau, s.processor.model_copy(update={"ratio_min": 14.0}))
        self.assertEqual(s.network_calls, calls, "the network must not run again")
        self.assertTrue(strict.day >= base.day or strict.status == "no_feasible_date")
        t = s.truth(strict)  # the oracle is recomputed with the stricter limit
        self.assertEqual(s.network_calls, calls)
        self.assertGreaterEqual(t.t_star_day, s.truth(base).t_star_day)


class LimitsAndTogglePanelTests(ForecastTestCase):
    def url(self):
        return reverse("forecast_panel", args=[PlotSeason.objects.first().ps_id])

    def test_truth_is_on_by_default_and_can_be_switched_off(self):
        self.assertContains(self.client.get(self.url()), "What actually happened")
        self.assertNotContains(self.client.get(self.url(), {"truth": "0"}), "What actually happened")
        self.assertContains(self.client.get(self.url() + "?truth=0&truth=1"), "What actually happened")

    def test_custom_limits_are_used_and_flagged(self):
        r = self.client.get(self.url(), {"ratio_min": "12", "booking_lead_days": "14"})
        self.assertEqual(r.status_code, 200)
        f = r.context["f"]
        self.assertEqual((f.processor["ratio_min"], f.processor["booking_lead_days"]), (12.0, 14))
        self.assertEqual(r.context["changed"], ["ratio_min", "booking_lead_days"])
        self.assertContains(r, "Custom limits")
        self.assertEqual(f.window_start, f.tau_day + 14)

    def test_invalid_limits(self):
        self.assertEqual(self.client.get(self.url(), {"ratio_min": "20", "ratio_max": "18"}).status_code, 400)
        self.assertEqual(self.client.get(self.url(), {"juice_min": "abc"}).status_code, 400)
        self.assertEqual(self.client.get(self.url(), {"infeasible_value": "2"}).status_code, 400)

    def test_detail_page_has_the_limits_form(self):
        ps = PlotSeason.objects.first()
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]))
        for name in ("ratio_min", "ratio_max", "juice_min", "brix_min", "booking_lead_days", "infeasible_value", "objective"):
            self.assertContains(r, f'name="{name}"')
        self.assertContains(r, 'name="truth" value="1" checked')


# ---------------------------------------------------------------------- W5: expected-value mode


class ExpectedValueTests(ForecastTestCase):
    def ev_forecaster(self):
        from pytorch_agro.uncertainty import EVForecaster

        s = self.service
        cfg = s.ev_settings
        ev = EVForecaster(s.sampler, s.processor, log=lambda _: None)
        ev.spread_, ev.margin_, ev.interval_spread_ = cfg["decision_spread"], cfg["ratio_margin"], cfg["interval_spread"]
        return ev

    def test_matches_the_library_in_a_batch(self):
        """Same day, status, date range and P(no feasible) as EVForecaster scoring the issues together."""
        issues = pd.DataFrame(self.some_issues(4), columns=["ps_id", "tau_day"])
        batch = self.ev_forecaster().predict(self.service.tables, issues)
        for i, (ps_id, tau) in enumerate(issues.itertuples(index=False)):
            f = self.service.forecast_ev(ps_id, tau)
            self.assertEqual((f.day, f.status), (int(batch.day[i]), str(batch.status[i])))
            np.testing.assert_allclose(f.ev.date_quantiles, batch.date_quantiles[i])
            self.assertAlmostEqual(f.ev.p_no_feasible, float(batch.p_no_feasible[i]))
            q10, q50, q90 = f.ev.date_quantiles
            self.assertTrue(q10 <= q50 <= q90)

    def test_truth_is_scored_like_the_expected_value_backtest(self):
        from pytorch_agro.decision.oracle import oracle_for_issues
        from pytorch_agro.evaluate import score_issues

        s = self.service
        issues = pd.DataFrame(self.some_issues(4), columns=["ps_id", "tau_day"])
        pred = self.ev_forecaster().predict(s.tables, issues)
        scored = score_issues(oracle_for_issues(s.tables.curves, s.true_fruits, issues, s.processor), pred,
                              s.tables.curves, s.true_fruits, s.processor)  # fmt: skip
        for i, (ps_id, tau) in enumerate(issues.itertuples(index=False)):
            t = s.truth(s.forecast_ev(ps_id, tau))
            ref = scored.iloc[i]
            self.assertEqual(t.t_star_day, ref["t_star_day"])
            if t.regret is None:
                self.assertTrue(np.isnan(ref["regret"]))
            else:
                self.assertAlmostEqual(t.regret, ref["regret"], places=9)

    def test_samples_are_cached_and_limits_rerun_only_the_decision(self):
        s = self.service
        ps_id, tau = self.some_issues(1)[0]
        s.forecast_ev(ps_id, tau)
        calls = s.network_calls
        s.forecast_ev(ps_id, tau)
        s.forecast_ev(ps_id, tau, s.processor.model_copy(update={"ratio_min": 12.0}))
        self.assertEqual(s.network_calls, calls)

    def test_panel_in_expected_value_mode(self):
        ps = PlotSeason.objects.first()
        url = reverse("forecast_panel", args=[ps.ps_id])
        r = self.client.get(url, {"mode": "ev"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.context["f"].mode, "ev")
        self.assertContains(r, "80% range")
        self.assertContains(r, "Best day inside the 80% range?")
        self.assertNotContains(self.client.get(url), "80% range")  # fixed mode is the default
        self.assertEqual(self.client.get(url, {"mode": "other"}).status_code, 400)

    def test_detail_page_url_presets(self):
        ps = PlotSeason.objects.first()
        d = ps.issue_dates.order_by("issue_idx")[2]
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]), {"mode": "ev", "tau": d.tau_day})
        self.assertContains(r, f"?tau={d.tau_day}&mode=ev")
        self.assertContains(r, 'value="ev" checked')
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]), {"tau": "99999"})  # out of range: ignored
        self.assertEqual(r.context["first_tau"], ps.issue_dates.order_by("issue_idx").first().tau_day)
