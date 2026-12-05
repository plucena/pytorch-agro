"""Test-split data imported from the synthetic dataset (plans/WEBAPP.md §4).

Only what is browsed and filtered lives in the database. Daily weather and the true curves stay in
Parquet and are read through pytorch_agro.
"""

from __future__ import annotations

from django.db import models

SPLITS = [("test", "test"), ("test_ood", "test (out of region)")]
HLB_BUCKETS = [("<5%", 0.0, 0.05), ("5-15%", 0.05, 0.15), ("15-30%", 0.15, 0.30), (">=30%", 0.30, 1.01)]


class Farm(models.Model):
    farm_id = models.CharField(max_length=16, unique=True)
    region = models.CharField(max_length=32, db_index=True)
    cohort = models.CharField(max_length=8, db_index=True)
    lat = models.FloatField()
    lon = models.FloatField()
    altitude_m = models.FloatField()
    sand_pct = models.FloatField()
    clay_pct = models.FloatField()
    organic_matter_g_dm3 = models.FloatField()
    ph_cacl2 = models.FloatField()
    cec_mmolc_dm3 = models.FloatField()
    p_mg_dm3 = models.FloatField()
    k_mmolc_dm3 = models.FloatField()
    soil_n_mg_kg = models.FloatField()

    class Meta:
        ordering = ["farm_id"]

    def __str__(self) -> str:
        return self.farm_id


class PlotSeason(models.Model):
    ps_id = models.CharField(max_length=32, unique=True)
    farm = models.ForeignKey(Farm, on_delete=models.CASCADE, related_name="plot_seasons")
    plot_id = models.CharField(max_length=24)
    crop_year = models.IntegerField(db_index=True)
    split = models.CharField(max_length=16, choices=SPLITS, db_index=True)
    variety = models.CharField(max_length=24, db_index=True)
    variety_group = models.CharField(max_length=8)
    rootstock = models.CharField(max_length=24)
    planting_year = models.IntegerField()
    tree_age = models.IntegerField()
    trees_per_ha = models.FloatField()
    irrigated = models.BooleanField()
    n_applied_kg_ha = models.FloatField()
    n_splits = models.IntegerField()
    bloom_date = models.DateField()
    bloom_available_from = models.DateField()
    leaf_n_g_kg = models.FloatField()
    leaf_n_available_from = models.DateField()
    hlb_incidence = models.FloatField(db_index=True)
    hlb_available_from = models.DateField()
    cvc_incidence = models.FloatField()
    crop_load_fruits_per_tree = models.FloatField()
    crop_load_available_from = models.DateField()

    class Meta:
        ordering = ["ps_id"]

    def __str__(self) -> str:
        return self.ps_id

    @property
    def hlb_bucket(self) -> str:
        return next(name for name, lo, hi in HLB_BUCKETS if lo <= self.hlb_incidence < hi)


class Sample(models.Model):
    plot_season = models.ForeignKey(PlotSeason, on_delete=models.CASCADE, related_name="samples")
    sample_idx = models.IntegerField()
    day = models.IntegerField()
    sample_date = models.DateField()
    available_from = models.DateField()
    weight_g = models.FloatField(null=True)
    juice_frac = models.FloatField(null=True)
    brix = models.FloatField(null=True)
    acid = models.FloatField(null=True)
    fruit_count_mean = models.FloatField(null=True)
    fruit_drop_count = models.FloatField(null=True)
    n_marked_trees = models.IntegerField()

    class Meta:
        ordering = ["plot_season", "day"]

    @property
    def ratio(self) -> float | None:
        if self.brix is None or not self.acid:
            return None
        return self.brix / self.acid


class IssueDate(models.Model):
    """A scheduled forecast date. The oracle columns are truth: shown only with the truth overlay (W4)."""

    plot_season = models.ForeignKey(PlotSeason, on_delete=models.CASCADE, related_name="issue_dates")
    issue_idx = models.IntegerField()
    tau_day = models.IntegerField()
    issue_date = models.DateField()
    oracle_t_star_day = models.IntegerField()
    oracle_status = models.CharField(max_length=24)
    oracle_j_star = models.FloatField(null=True)
    lead_days = models.IntegerField()

    class Meta:
        ordering = ["plot_season", "issue_idx"]
        constraints = [models.UniqueConstraint(fields=["plot_season", "issue_idx"], name="unique_issue")]
