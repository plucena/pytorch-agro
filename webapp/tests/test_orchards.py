"""W2: importing the test splits, and the plot-season list and detail pages."""

from __future__ import annotations

import shutil
import tempfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management import CommandError, call_command
from django.test import TestCase, override_settings
from django.urls import reverse

from orchards.models import Farm, IssueDate, PlotSeason, Sample
from pytorch_agro.config import load_data_config, load_processor_config, load_synth_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.synth.generate import generate
from services.weather import season_weather

REPO = settings.REPO_DIR
SMALL = {"n_farms": 10, "crop_years": [2019, 2023], "weather_dates": ["2006-01-01", "2025-06-30"]}


def make_dataset(root: Path) -> Path:
    """A small synthetic dataset with test-split crop years (2022-2023), prepared like `agro prepare`."""
    processor = load_processor_config(REPO / "configs" / "processor.yaml")
    data_cfg = load_data_config(REPO / "configs" / "data.yaml")
    cfg = load_synth_config(REPO / "configs" / "synth.yaml", overrides=SMALL)
    out = generate(cfg, processor, data_cfg, root)
    SyntheticTables(out, data_cfg, processor).issues.to_parquet(out / "issues.parquet", index=False)
    return out


class ImportedDataTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = make_dataset(cls.tmp)
        cls.override = override_settings(DATA_DIR=cls.data)
        cls.override.enable()

    @classmethod
    def tearDownClass(cls):
        cls.override.disable()
        shutil.rmtree(cls.tmp, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        call_command("import_synthetic", stdout=StringIO())
        self.plots = pd.read_parquet(self.data / "plots.parquet")
        self.test_rows = self.plots[self.plots["split"].isin(settings.APP_SPLITS)]


class ImportTests(ImportedDataTestCase):
    def test_imports_exactly_the_test_splits(self):
        self.assertGreater(len(self.test_rows), 0)
        self.assertEqual(PlotSeason.objects.count(), len(self.test_rows))
        self.assertEqual(set(PlotSeason.objects.values_list("split", flat=True)), set(self.test_rows["split"]))
        self.assertEqual(Farm.objects.count(), self.test_rows["farm_id"].nunique())
        samples = pd.read_parquet(self.data / "samples.parquet")
        self.assertEqual(Sample.objects.count(), samples["ps_id"].isin(self.test_rows["ps_id"]).sum())
        issues = pd.read_parquet(self.data / "issues.parquet")
        self.assertEqual(IssueDate.objects.count(), issues["ps_id"].isin(self.test_rows["ps_id"]).sum())

    def test_refuses_a_second_import_without_replace(self):
        with self.assertRaises(CommandError):
            call_command("import_synthetic", stdout=StringIO())
        call_command("import_synthetic", "--replace", stdout=StringIO())
        self.assertEqual(PlotSeason.objects.count(), len(self.test_rows))

    def test_missing_values_are_null(self):
        samples = pd.read_parquet(self.data / "samples.parquet")
        samples = samples[samples["ps_id"].isin(self.test_rows["ps_id"])]
        self.assertEqual(Sample.objects.filter(brix__isnull=True).count(), samples["brix"].isna().sum())


class ListPageTests(ImportedDataTestCase):
    def test_list_shows_all_and_filters(self):
        r = self.client.get(reverse("plot_list"))
        self.assertContains(r, f"<strong>{len(self.test_rows)}</strong>")
        self.assertContains(r, 'id="farm-map"')
        variety = self.test_rows["variety"].iloc[0]
        r = self.client.get(reverse("plot_list"), {"variety": variety})
        self.assertContains(r, f"<strong>{(self.test_rows['variety'] == variety).sum()}</strong>")

    def test_htmx_request_gets_the_results_fragment_only(self):
        r = self.client.get(reverse("plot_list"), {"split": "test"}, HTTP_HX_REQUEST="true")
        self.assertNotContains(r, "<html")
        self.assertContains(r, f"<strong>{(self.test_rows['split'] == 'test').sum()}</strong>")

    def test_filter_options_are_distinct(self):
        options = self.client.get(reverse("plot_list")).context["options"]
        expected = {
            "cohorts": sorted(Farm.objects.values_list("cohort", flat=True).order_by().distinct()),
            "regions": sorted(self.test_rows["region"].unique()),
            "varieties": sorted(self.test_rows["variety"].unique()),
            "crop_years": sorted(int(y) for y in self.test_rows["crop_year"].unique()),
        }
        for key, values in expected.items():
            self.assertEqual(options[key], values, key)
            self.assertEqual(len(options[key]), len(set(options[key])), f"{key} has repeated values")
        html = self.client.get(reverse("plot_list")).content.decode()
        variety = self.test_rows["variety"].iloc[0]
        self.assertEqual(html.count(f'<option value="{variety}"'), 1)

    def test_search_and_hlb_bucket(self):
        ps_id = self.test_rows["ps_id"].iloc[0]
        r = self.client.get(reverse("plot_list"), {"q": ps_id})
        self.assertContains(r, "<strong>1</strong>")
        r = self.client.get(reverse("plot_list"), {"hlb": "<5%"})
        self.assertContains(r, f"<strong>{(self.test_rows['hlb_incidence'] < 0.05).sum()}</strong>")


class DetailPageTests(ImportedDataTestCase):
    def test_detail_page(self):
        ps = PlotSeason.objects.first()
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]))
        self.assertEqual(r.status_code, 200)
        for marker in ('id="sample-charts"', 'id="weather-charts"', "Forecast dates", ps.variety):
            self.assertContains(r, marker)
        self.assertNotContains(r, ">nan<")
        self.assertEqual(len(r.context["issue_dates"]), ps.issue_dates.count())

    def test_plot_seasons_outside_the_test_splits_are_not_found(self):
        outside = self.plots.loc[~self.plots["split"].isin(settings.APP_SPLITS), "ps_id"]  # val, embargo years
        self.assertGreater(len(outside), 0)
        self.assertEqual(self.client.get(reverse("plot_detail", args=[outside.iloc[0]])).status_code, 404)

    def test_samples_known_at_each_forecast_date(self):
        ps = PlotSeason.objects.first()
        r = self.client.get(reverse("plot_detail", args=[ps.ps_id]))
        known = [d["samples_known"] for d in r.context["issue_dates"]]
        self.assertEqual(known, sorted(known))  # never decreases over the season
        for d in r.context["issue_dates"]:
            self.assertEqual(d["samples_known"], ps.samples.filter(available_from__lte=d["issue_date"]).count())

    def test_season_weather(self):
        ps = PlotSeason.objects.first()
        w = season_weather(ps.farm.farm_id, ps.bloom_date)
        self.assertEqual(len(w), 481)
        self.assertTrue(np.all(np.diff(w["cum_gdd"]) >= 0))
        self.assertTrue((w["observed"] == 1).all())

    def test_plotly_is_served_locally(self):
        r = self.client.get(reverse("plotly_js"))
        self.assertEqual(r["Content-Type"], "application/javascript")
        self.assertIn(b"plotly", r.content[:2000].lower())
