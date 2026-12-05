"""Import the test splits of a synthetic dataset into the database (plans/WEBAPP.md §4)."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from orchards.models import Farm, IssueDate, PlotSeason, Sample

FARM_FIELDS = ["region", "cohort", "lat", "lon", "altitude_m", "sand_pct", "clay_pct", "organic_matter_g_dm3",
               "ph_cacl2", "cec_mmolc_dm3", "p_mg_dm3", "k_mmolc_dm3", "soil_n_mg_kg"]  # fmt: skip
PS_FIELDS = ["plot_id", "crop_year", "split", "variety", "variety_group", "rootstock", "planting_year", "tree_age",
             "trees_per_ha", "irrigated", "n_applied_kg_ha", "n_splits", "leaf_n_g_kg", "hlb_incidence",
             "cvc_incidence", "crop_load_fruits_per_tree"]  # fmt: skip
PS_DATES = ["bloom_date", "bloom_available_from", "leaf_n_available_from", "hlb_available_from",
            "crop_load_available_from"]  # fmt: skip
SAMPLE_VALUES = ["weight_g", "juice_frac", "brix", "acid", "fruit_count_mean", "fruit_drop_count"]


def _num(v):
    return None if pd.isna(v) else float(v)


class Command(BaseCommand):
    help = "Import the test and test_ood plot-seasons (farms, samples, issue dates) of a synthetic dataset."

    def add_arguments(self, parser):
        parser.add_argument("--data", default=None, help="dataset folder (default: settings.DATA_DIR)")
        parser.add_argument("--replace", action="store_true", help="delete previously imported data first")

    def handle(self, *args, **opts):
        t0 = time.time()
        data = Path(opts["data"]) if opts["data"] else settings.DATA_DIR
        files = {n: data / f"{n}.parquet" for n in ("plots", "samples", "issues")}
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            raise CommandError(f"missing {', '.join(missing)}: run `agro synth` and `agro prepare` first")
        if PlotSeason.objects.exists() and not opts["replace"]:
            raise CommandError("data already imported; use --replace to import again")

        splits = settings.APP_SPLITS
        plots = pd.read_parquet(files["plots"])
        plots = plots[plots["split"].isin(splits)].reset_index(drop=True)
        ps_ids = set(plots["ps_id"])
        samples = pd.read_parquet(files["samples"])
        samples = samples[samples["ps_id"].isin(ps_ids)]
        issues = pd.read_parquet(files["issues"])
        issues = issues[issues["ps_id"].isin(ps_ids)]

        with transaction.atomic():
            Farm.objects.all().delete()  # cascades to plot-seasons, samples and issue dates
            farms_df = plots.drop_duplicates("farm_id").set_index("farm_id")
            Farm.objects.bulk_create(
                [Farm(farm_id=f, **{k: (row[k] if k in ("region", "cohort") else float(row[k])) for k in FARM_FIELDS})
                 for f, row in farms_df.iterrows()]  # fmt: skip
            )
            farm_pk = dict(Farm.objects.values_list("farm_id", "pk"))

            PlotSeason.objects.bulk_create(
                [
                    PlotSeason(
                        ps_id=row.ps_id,
                        farm_id=farm_pk[row.farm_id],
                        **{k: getattr(row, k) for k in PS_FIELDS},
                        **{k: pd.Timestamp(getattr(row, k)).date() for k in PS_DATES},
                    )
                    for row in plots.itertuples(index=False)
                ],
                batch_size=1000,
            )
            ps_pk = dict(PlotSeason.objects.values_list("ps_id", "pk"))

            Sample.objects.bulk_create(
                [
                    Sample(
                        plot_season_id=ps_pk[r.ps_id], sample_idx=int(r.sample_idx), day=int(r.day),
                        sample_date=pd.Timestamp(r.sample_date).date(),
                        available_from=pd.Timestamp(r.available_from).date(),
                        n_marked_trees=int(r.n_marked_trees),
                        **{k: _num(getattr(r, k)) for k in SAMPLE_VALUES},
                    )  # fmt: skip
                    for r in samples.itertuples(index=False)
                ],
                batch_size=5000,
            )
            IssueDate.objects.bulk_create(
                [
                    IssueDate(
                        plot_season_id=ps_pk[r.ps_id], issue_idx=int(r.issue_idx), tau_day=int(r.tau_day),
                        issue_date=pd.Timestamp(r.issue_date).date(), oracle_t_star_day=int(r.t_star_day),
                        oracle_status=r.oracle_status, oracle_j_star=_num(r.j_star), lead_days=int(r.lead_days),
                    )  # fmt: skip
                    for r in issues.itertuples(index=False)
                ],
                batch_size=5000,
            )

        self.stdout.write(
            f"imported {Farm.objects.count()} farms, {PlotSeason.objects.count()} plot-seasons "
            f"({', '.join(f'{s}: {(plots.split == s).sum()}' for s in splits)}), {Sample.objects.count()} samples, "
            f"{IssueDate.objects.count()} issue dates from {data} in {time.time() - t0:.1f} s"
        )
