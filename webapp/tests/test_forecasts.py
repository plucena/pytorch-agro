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
        self.assertContains(r, 'id="forecast-charts"')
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
