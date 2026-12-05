"""W1: project skeleton, settings from the environment, and the home page."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from services.model_card import load_data_summary, load_model_card

REPO_MODEL = settings.REPO_DIR / "models" / "hybrid_v1"


class TempDirTestCase(TestCase):  # the home page counts imported plot-seasons
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_data(self) -> Path:
        d = self.tmp / "data"
        d.mkdir()
        pd.DataFrame(
            {
                "split": ["train", "test", "test", "test_ood", "val"],
                "farm_id": ["F1", "F1", "F2", "F3", "F4"],
                "crop_year": [2012, 2022, 2023, 2024, 2020],
            }
        ).to_parquet(d / "plots.parquet")
        return d


class HomePageTests(TempDirTestCase):
    def test_home_shows_the_committed_model(self):
        with override_settings(MODEL_DIR=REPO_MODEL, DATA_DIR=self.make_data()):
            r = self.client.get(reverse("home"))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "hybrid_v1")
        decision = json.loads((REPO_MODEL / "decision.json").read_text())
        self.assertContains(r, f"{100 * decision['provenance']['best_val_regret']:.2f}%")
        self.assertContains(r, decision["provenance"]["git_commit"])
        self.assertContains(r, "weights.pt")

    def test_home_survives_a_missing_model_folder(self):
        with override_settings(MODEL_DIR=self.tmp / "nope", DATA_DIR=self.make_data()):
            r = self.client.get(reverse("home"))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "is missing")

    def test_home_survives_missing_data(self):
        with override_settings(MODEL_DIR=REPO_MODEL, DATA_DIR=self.tmp / "nodata"):
            r = self.client.get(reverse("home"))
        self.assertContains(r, "agro synth")

    def test_notice_until_the_final_report_exists(self):
        marker = self.tmp / "SCORED_ONCE.json"
        with override_settings(MODEL_DIR=REPO_MODEL, DATA_DIR=self.make_data(), FINAL_REPORT_MARKER=marker):
            self.assertContains(self.client.get(reverse("home")), "Final test report still running")
            marker.write_text("{}")
            self.assertNotContains(self.client.get(reverse("home")), "Final test report still running")


class DataAndModelCardTests(TempDirTestCase):
    def test_data_summary_counts_only_test_splits(self):
        s = load_data_summary(self.make_data(), ("test", "test_ood"))
        self.assertTrue(s.ok)
        self.assertEqual(s.plot_seasons, {"test": 2, "test_ood": 1})
        self.assertEqual(s.farms, 3)
        self.assertEqual(s.crop_years, [2022, 2023, 2024])

    def test_model_card_reads_json_only(self):
        card = load_model_card(REPO_MODEL)
        self.assertTrue(card.ok, card.error)
        self.assertEqual(card.kind, "hybrid")
        self.assertEqual(len(card.files), 5)


class SettingsTests(SimpleTestCase):
    def test_no_authentication_or_admin(self):
        for app in ("django.contrib.auth", "django.contrib.admin", "django.contrib.sessions"):
            self.assertNotIn(app, settings.INSTALLED_APPS)

    def test_paths_come_from_the_environment(self):
        import importlib
        import os

        import agroweb.settings as mod

        old = os.environ.get("AGRO_MODEL_DIR")
        os.environ["AGRO_MODEL_DIR"] = "/tmp/some-model"
        try:
            self.assertEqual(importlib.reload(mod).MODEL_DIR, Path("/tmp/some-model").resolve())
        finally:
            if old is None:
                os.environ.pop("AGRO_MODEL_DIR")
            else:
                os.environ["AGRO_MODEL_DIR"] = old
            importlib.reload(mod)
        self.assertEqual(mod.APP_SPLITS, ("test", "test_ood"))
