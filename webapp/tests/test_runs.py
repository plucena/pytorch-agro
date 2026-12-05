"""W6: batch runs, CSV export and the JSON API."""

from __future__ import annotations

import csv
import io
import json
from unittest import mock

import numpy as np
from django.urls import reverse

from forecasts import tasks
from forecasts.models import Prediction, PredictionRun
from pytorch_agro.evaluate import backtest

from .test_forecasts import ForecastTestCase


def run_inline(func_path, run_id, **kwargs):
    """Stand-in for django_q.async_task: run the batch task synchronously."""
    tasks.run_batch(run_id)


class BatchRunTests(ForecastTestCase):
    def start(self, **data):
        with mock.patch("forecasts.runs.async_task", side_effect=run_inline):
            return self.client.post(reverse("run_list"), {"split": "test", "mode": "fixed", **data})

    def test_fixed_run_reproduces_the_library_backtest(self):
        cohort = self.service.tables.issues.query("split == 'test'")["cohort"].iloc[0]
        r = self.start(cohort=cohort)
        run = PredictionRun.objects.get()
        self.assertRedirects(r, reverse("run_detail", args=[run.pk]))
        self.assertEqual(run.status, "done", run.error)
        s = self.service
        ref = backtest(s.tables, s.model, "test", s.processor, margin=s.margin)
        ref = ref[ref["cohort"] == cohort]
        self.assertEqual(run.n_issues, len(ref))
        self.assertEqual(Prediction.objects.filter(run=run).count(), len(ref))
        self.assertAlmostEqual(run.summary["regret_mean"], ref["regret"].mean(), places=12)
        days = dict(((p, i), d) for p, i, d in Prediction.objects.values_list("ps_id", "issue_idx", "recommended_day"))
        self.assertTrue(all(days[(p, i)] == d for p, i, d in ref[["ps_id", "issue_idx", "pred_day"]].itertuples(index=False)))
        self.assertEqual({b["cohort"] for b in run.breakdowns["cohort"]}, {cohort})

    def test_detail_page_csv_and_list(self):
        self.start()
        run = PredictionRun.objects.get()
        page = self.client.get(reverse("run_detail", args=[run.pk]))
        self.assertContains(page, "Mean regret")
        self.assertContains(page, 'id="run-charts"')
        rows = list(csv.reader(io.StringIO(b"".join(self.client.get(reverse("run_csv", args=[run.pk])).streaming_content).decode())))
        self.assertEqual(rows[0][0], "ps_id")
        self.assertEqual(len(rows) - 1, run.n_issues)
        self.assertContains(self.client.get(reverse("run_list")), f'href="{reverse("run_detail", args=[run.pk])}"')

    def test_expected_value_run(self):
        original = tasks.select_issues
        with mock.patch("forecasts.tasks.select_issues", side_effect=lambda *a, **k: original(*a, **k).head(12)):
            self.start(mode="ev")
        run = PredictionRun.objects.get()
        self.assertEqual(run.status, "done", run.error)
        self.assertEqual(run.n_issues, 12)
        p = Prediction.objects.filter(run=run).first()
        self.assertTrue(p.p10_day <= p.p50_day <= p.p90_day)
        self.assertIsNotNone(run.summary["p10_p90_coverage"])

    def test_queued_and_failed_states(self):
        run = PredictionRun.objects.create(split="test", mode="fixed", processor=self.service.processor.model_dump())
        r = self.client.get(reverse("run_detail", args=[run.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(r, 'hx-trigger="every 2s"')
        self.assertContains(r, "qcluster")
        with mock.patch("forecasts.tasks.select_issues", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                tasks.run_batch(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "failed")
        self.assertIn("boom", run.error)
        self.assertContains(self.client.get(reverse("run_detail", args=[run.pk])), "The run failed")

    def test_cohort_must_exist_in_the_split(self):
        cohorts = set(self.service.tables.issues.query("split == 'test'")["cohort"])
        missing = next(c for c in ("A", "B", "C", "OOD") if c not in cohorts)
        r = self.start(cohort=missing)
        self.assertEqual(r.status_code, 400)
        self.assertContains(r, f"has no plot-seasons in cohort {missing}", status_code=400)
        self.assertEqual(PredictionRun.objects.count(), 0)

    def test_an_empty_selection_fails_with_a_plain_message(self):
        run = PredictionRun.objects.create(split="test", cohort="ZZ", mode="fixed", processor=self.service.processor.model_dump())
        tasks.run_batch(run.pk)  # an expected problem: no exception, the run is marked failed
        run.refresh_from_db()
        self.assertEqual(run.status, "failed")
        self.assertEqual(run.error, "no forecast dates in split test, cohort ZZ: nothing to score")

    def test_queued_notice_says_no_worker_picked_it_up(self):
        import datetime

        from django.utils import timezone

        run = PredictionRun.objects.create(split="test", mode="fixed", processor=self.service.processor.model_dump())
        PredictionRun.objects.filter(pk=run.pk).update(created_at=timezone.now() - datetime.timedelta(seconds=60))
        self.assertContains(self.client.get(reverse("run_detail", args=[run.pk])), "No worker has picked it up yet")

    def test_invalid_run_settings(self):
        self.assertEqual(self.start(split="train").status_code, 400)
        self.assertEqual(self.start(ratio_min="20", ratio_max="18").status_code, 400)
        self.assertEqual(PredictionRun.objects.count(), 0)


class ApiTests(ForecastTestCase):
    def post(self, name, payload):
        return self.client.post(reverse(name), json.dumps(payload), content_type="application/json")

    def test_forecast_endpoint(self):
        ps_id, tau = self.some_issues(1)[0]
        r = self.post("api_forecast", {"ps_id": ps_id, "tau_day": tau})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        f = self.service.forecast(ps_id, tau)
        self.assertEqual((body["recommended_day"], body["status"]), (f.day, f.status))
        self.assertNotIn("curves", body)
        ev = self.post("api_forecast", {"ps_id": ps_id, "tau_day": tau, "mode": "ev", "curves": True}).json()
        self.assertLessEqual(ev["best_day_range"]["p10_day"], ev["best_day_range"]["p90_day"])
        self.assertEqual(len(ev["curves"]["days"]), len(ev["curves"]["brix"]))
        by_date = self.post("api_forecast", {"ps_id": ps_id, "issue_date": body["issue_date"]}).json()
        self.assertEqual(by_date["tau_day"], tau)
        custom = self.post("api_forecast", {"ps_id": ps_id, "tau_day": tau, "processor": {"ratio_min": 12}}).json()
        self.assertEqual(custom["custom_limits"], ["ratio_min"])

    def test_forecast_endpoint_errors(self):
        ps_id, tau = self.some_issues(1)[0]
        self.assertEqual(self.client.post(reverse("api_forecast"), "nope", content_type="application/json").status_code, 400)
        self.assertEqual(self.post("api_forecast", {"ps_id": "NOPE"}).status_code, 404)
        self.assertEqual(self.post("api_forecast", {"ps_id": ps_id}).status_code, 400)
        self.assertEqual(self.post("api_forecast", {"ps_id": ps_id, "tau_day": 2}).status_code, 400)
        self.assertEqual(self.post("api_forecast", {"ps_id": ps_id, "tau_day": tau, "mode": "x"}).status_code, 400)
        self.assertEqual(self.client.get(reverse("api_forecast")).status_code, 405)

    def test_runs_endpoints(self):
        with mock.patch("forecasts.runs.async_task", side_effect=run_inline):
            r = self.post("api_runs", {"split": "test", "mode": "fixed"})
        self.assertEqual(r.status_code, 202)
        run_id = r.json()["id"]
        status = self.client.get(reverse("api_run_status", args=[run_id])).json()
        self.assertEqual(status["status"], "done")
        self.assertTrue(np.isfinite(status["summary"]["regret_mean"]))
        self.assertTrue(status["csv"].endswith("predictions.csv"))
        self.assertEqual(self.client.get(reverse("api_run_status", args=[999])).status_code, 404)
        self.assertEqual(self.post("api_runs", {"split": "val"}).status_code, 400)
