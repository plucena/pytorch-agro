"""Generator invariants (ARCH.md §3, §7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytorch_agro.config import synth_variants
from pytorch_agro.decision.rule import FEASIBLE

from .conftest import CONFIGS

TRUTH_ONLY = {"maturity_gdd", "leaf_n_true", "hlb_true", "fruits_per_tree_true", "season_t_star_day", "water_stress"}


def test_every_variant_config_loads():
    assert {"reference", "alt_maturation", "alt_drop", "late_weight_loss", "harvest_censored"} <= set(
        synth_variants(CONFIGS / "synth.yaml")
    )


def test_hidden_values_stay_out_of_model_tables(reference):
    for table in ("plots", "samples"):
        cols = set(reference[table].columns)
        assert not {c for c in cols if c.startswith("_")}, table
        assert not cols & TRUTH_ONLY, table


def test_curve_shapes_and_ranges(reference):
    c = reference["curves"].sort_values(["ps_id", "day"])
    g = c.groupby("ps_id")
    assert (g["weight_g"].diff().dropna() >= -1e-3).all(), "reference weight must not fall"
    assert (g["retention"].diff().dropna() <= 1e-6).all(), "retention must not rise"
    assert (g["gdd"].diff().dropna() >= 0).all()
    assert c["juice_frac"].between(0.15, 0.70).all()
    assert c["brix"].between(3.0, 16.0).all()
    assert (c["acid"] > 0).all()
    assert c["retention"].between(0.0, 1.0).all()


def test_season_best_day_meets_limits(reference, processor):
    t = reference["truth"]
    feasible = t[t["season_status"] == FEASIBLE]
    assert len(feasible) / len(t) > 0.8
    c = reference["curves"].merge(feasible[["ps_id", "season_t_star_day"]], on="ps_id")
    at = c[c["day"] == c["season_t_star_day"]]
    assert len(at) == len(feasible)
    ratio = at["brix"] / at["acid"]
    assert ratio.between(processor.ratio_min, processor.ratio_max).all()
    assert (at["juice_frac"] >= processor.juice_min).all()
    assert (at["brix"] >= processor.brix_min).all()


def test_blooms_fall_in_the_main_season(reference):
    months = reference["plots"]["bloom_date"].dt.month
    assert months.between(7, 11).all()
    assert months.between(8, 10).mean() > 0.9


def test_weather_is_plausible(reference):
    w = reference["weather"]
    w = w[w["date"].dt.year.between(2010, 2013)]
    annual = w.groupby(["farm_id", w["date"].dt.year])["rain_mm"].sum()
    assert annual.between(700, 3000).all()
    assert w["tmean"].mean() > 18 and w["tmean"].mean() < 26
    assert (w["tmax"] >= w["tmin"]).all()
    assert (w["et0_mm"] >= 0).all() and (w["rain_mm"] >= 0).all()
    # one continuous dated series per farm
    per_farm = w.groupby("farm_id")["date"].agg(["min", "max", "count"])
    assert ((per_farm["max"] - per_farm["min"]).dt.days + 1 == per_farm["count"]).all()


def test_sample_dates_and_availability(reference):
    s = reference["samples"].merge(reference["plots"][["ps_id", "bloom_date", "variety_group"]], on="ps_id")
    offsets = reference["cfg"].observation.first_sample_offset
    lo, hi = reference["cfg"].observation.lab_delay_days
    assert (s["sample_date"] == s["bloom_date"] + pd.to_timedelta(s["day"], unit="D")).all()
    delay = (s["available_from"] - s["sample_date"]).dt.days
    assert delay.between(lo, hi).all()
    first = s["variety_group"].map(offsets) - reference["cfg"].observation.jitter_days
    assert (s["day"] >= first).all()
    assert (s["fruit_count_mean"].dropna() >= 0).all()


def test_static_availability_dates(reference):
    p = reference["plots"]
    cfg = reference["cfg"]
    assert ((p["bloom_available_from"] - p["bloom_date"]).dt.days == cfg.phenology.bloom_confirm_days).all()
    assert ((p["crop_load_available_from"] - p["bloom_date"]).dt.days == cfg.observation.crop_load_offset_days).all()
    assert (p["leaf_n_available_from"] < p["bloom_date"]).all()


@pytest.mark.slow
def test_schedules_do_not_depend_on_maturity(make_dataset, reference):
    """Changing the hidden maturity GDD changes the curves but not bloom or sampling dates."""
    cfg = reference["cfg"]
    slower = {"varieties": {name: {"gdd_maturity": v.gdd_maturity * 1.15} for name, v in cfg.varieties.items()}}
    other = make_dataset("reference", slower, name="slower_maturity")

    key = ["ps_id", "sample_idx", "day", "sample_date", "available_from"]
    pd.testing.assert_frame_equal(reference["samples"][key], other["samples"][key])
    pd.testing.assert_series_equal(reference["plots"]["bloom_date"], other["plots"]["bloom_date"])
    assert not np.allclose(reference["curves"]["juice_frac"], other["curves"]["juice_frac"])
    assert (other["truth"]["maturity_gdd"] > reference["truth"]["maturity_gdd"]).all()


@pytest.mark.slow
def test_retention_switch_removes_fruit_counts(make_dataset):
    d = make_dataset("reference", {"observe_retention": False}, name="no_retention")
    assert d["samples"]["fruit_count_mean"].isna().all()
    assert d["samples"]["fruit_drop_count"].isna().all()


@pytest.mark.slow
def test_harvest_censored_stops_sampling_at_grower_harvest(make_dataset):
    d = make_dataset("harvest_censored")
    s = d["samples"].merge(d["plots"][["ps_id", "grower_harvest_date"]], on="ps_id")
    assert d["plots"]["grower_harvest_date"].notna().all()
    assert (s["sample_date"] <= s["grower_harvest_date"]).all()


@pytest.mark.slow
def test_late_weight_loss_variant_loses_weight(make_dataset):
    d = make_dataset("late_weight_loss")
    c = d["curves"].sort_values(["ps_id", "day"])
    peak = c.groupby("ps_id")["weight_g"].max()
    last = c.groupby("ps_id")["weight_g"].last()
    assert ((last / peak) < 0.99).mean() > 0.3


@pytest.mark.slow
def test_generation_is_deterministic(make_dataset, reference):
    again = make_dataset("reference", {}, name="reference_again")
    pd.testing.assert_frame_equal(reference["samples"], again["samples"])
    pd.testing.assert_frame_equal(reference["truth"], again["truth"])
