"""Batch prediction runs over a test split (W6)."""

from __future__ import annotations

from django.db import models

MODES = [("fixed", "fixed safety margin"), ("ev", "expected value + date range")]
STATUSES = [("queued", "queued"), ("running", "running"), ("done", "done"), ("failed", "failed")]


class PredictionRun(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True)
    finished_at = models.DateTimeField(null=True)
    status = models.CharField(max_length=12, choices=STATUSES, default="queued")
    model_name = models.CharField(max_length=64, default="hybrid_v1")
    mode = models.CharField(max_length=8, choices=MODES, default="fixed")
    split = models.CharField(max_length=16, default="test")
    cohort = models.CharField(max_length=8, blank=True, default="")  # "" = every cohort
    processor = models.JSONField()  # the limits used (ProcessorConfig fields)
    n_issues = models.IntegerField(default=0)
    n_done = models.IntegerField(default=0)
    summary = models.JSONField(null=True)  # overall metrics (evaluate.summarize)
    breakdowns = models.JSONField(null=True)  # {"cohort": [...], "lead_bucket": [...], ...}
    error = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-created_at"]

    @property
    def progress(self) -> float:
        return self.n_done / self.n_issues if self.n_issues else 0.0

    @property
    def seconds(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class Prediction(models.Model):
    run = models.ForeignKey(PredictionRun, on_delete=models.CASCADE, related_name="predictions")
    ps_id = models.CharField(max_length=32, db_index=True)
    issue_idx = models.IntegerField()
    tau_day = models.IntegerField()
    issue_date = models.DateField()
    recommended_day = models.IntegerField()
    recommended_date = models.DateField()
    status = models.CharField(max_length=24)
    p10_day = models.FloatField(null=True)
    p50_day = models.FloatField(null=True)
    p90_day = models.FloatField(null=True)
    p_no_feasible = models.FloatField(null=True)
    # truth (synthetic data only)
    oracle_day = models.IntegerField()
    oracle_status = models.CharField(max_length=24)
    oracle_j = models.FloatField(null=True)
    realized_value = models.FloatField(null=True)
    regret = models.FloatField(null=True)
    violates_limits = models.BooleanField()
    abs_day_error = models.FloatField(null=True)
    lead_bucket = models.CharField(max_length=8)
    cohort = models.CharField(max_length=8)
    variety = models.CharField(max_length=24)
    region = models.CharField(max_length=32)
    hlb_bucket = models.CharField(max_length=8)

    class Meta:
        ordering = ["ps_id", "issue_idx"]
