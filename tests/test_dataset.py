"""Issue-date dataset: nothing from after the issue date reaches the inputs (ARCH.md §1.4, §4, §7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_agro.data.collate import collate_issues
from pytorch_agro.data.dataset import IssueDataset, SyntheticTables
from pytorch_agro.data.issue_dates import issue_schedule
from pytorch_agro.data.normalize import Normalizer
from pytorch_agro.data.schema import DAILY_CHANNELS, ISSUE_NUMERIC, SAMPLE_FEATURES, STATIC_NUMERIC

INPUT_KEYS = ("static", "static_mask", "cats", "daily", "sample_x", "sample_mask", "fruits_per_ha_obs")


def _pick_issues(tables: SyntheticTables, n: int, seed: int = 0) -> pd.DataFrame:
    usable = tables.issues.dropna(subset=["split"])
    return usable.sample(n=min(n, len(usable)), random_state=seed)


def _assert_same_inputs(a: dict, b: dict) -> None:
    for k in INPUT_KEYS:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)


# ------------------------------------------------------------------ schedule


def test_issue_schedule_rules(tables, data_cfg, processor):
    i = tables.issues.merge(tables.plots[["ps_id", "bloom_available_from"]], on="ps_id")
    sched = data_cfg.issue_schedule
    first = i["variety_group"].map(sched.first_issue_offset)
    last = i["variety_group"].map(sched.last_issue_offset)
    assert (i["tau_day"] >= first).all()
    assert (i["tau_day"] <= last).all()
    assert (i["tau_day"] + processor.booking_lead_days <= processor.season_end_days).all()
    assert (i["issue_date"] >= i["bloom_available_from"]).all()
    assert ((i["tau_day"] - first) % sched.interval_days == 0).all()


@pytest.mark.slow
def test_issue_schedule_ignores_maturity(make_dataset, data_cfg, processor):
    """Issue dates come from bloom and variety group only."""
    from .conftest import SPAN

    base = make_dataset("reference", SPAN, name="span")
    cfg = base["cfg"]
    slower = {**SPAN, "varieties": {n: {"gdd_maturity": v.gdd_maturity * 1.2} for n, v in cfg.varieties.items()}}
    other = make_dataset("reference", slower, name="span_slower")
    a = issue_schedule(base["plots"], data_cfg, processor)
    b = issue_schedule(other["plots"], data_cfg, processor)
    pd.testing.assert_frame_equal(a, b)


def test_oracle_answers_inside_window(tables, processor):
    i = tables.issues
    feasible = i[i["oracle_status"] == "feasible"]
    assert (feasible["t_star_day"] >= feasible["tau_day"] + processor.booking_lead_days).all()
    assert (feasible["t_star_day"] <= processor.season_end_days).all()
    assert (feasible["lead_days"] >= processor.booking_lead_days).all()


# ------------------------------------------------------------------ no information from after τ


@pytest.mark.parametrize("scenario", ["climatology", 2, 7])
def test_inputs_unchanged_when_future_weather_changes(tables, normalizer, scenario):
    """Replace all real weather from the issue date on; every input must stay bit-identical."""
    rng = np.random.default_rng(1)
    for _, row in _pick_issues(tables, 25).iterrows():
        issue_idx = tables.weather.index_of(row["issue_date"])
        perturbed = tables.weather.values.copy()
        future = perturbed[:, issue_idx:, :]
        perturbed[:, issue_idx:, :] = future + rng.normal(0, 5, future.shape).astype(np.float32)
        other = tables.with_weather(tables.weather.with_values(perturbed))

        a = tables.item(row["ps_id"], row["tau_day"], scenario, normalizer)
        b = other.item(row["ps_id"], row["tau_day"], scenario, normalizer)
        _assert_same_inputs(a, b)


def test_past_weather_does_change_inputs(tables, normalizer):
    """Guard against a vacuous invariance test: weather before the issue date must matter."""
    row = _pick_issues(tables, 1).iloc[0]
    issue_idx = tables.weather.index_of(row["issue_date"])
    perturbed = tables.weather.values.copy()
    perturbed[:, issue_idx - 30 : issue_idx, :] += 3.0
    other = tables.with_weather(tables.weather.with_values(perturbed))
    a = tables.item(row["ps_id"], row["tau_day"], "climatology", normalizer)
    b = other.item(row["ps_id"], row["tau_day"], "climatology", normalizer)
    assert not np.array_equal(a["daily"], b["daily"])


@pytest.mark.parametrize("scenario", ["climatology", 2, 11])
def test_every_record_read_is_dated_before_the_issue(tables, scenario):
    for _, row in _pick_issues(tables, 60, seed=2).iterrows():
        item = tables.item(row["ps_id"], row["tau_day"], scenario)
        issue = np.datetime64(row["issue_date"], "D")
        assert item["audit_weather_until"] < issue
        if item["audit_samples_until"] is not None:
            assert item["audit_samples_until"] <= issue


def test_only_samples_available_by_the_issue_are_inputs(tables, span):
    s = span["samples"]
    for _, row in _pick_issues(tables, 40, seed=3).iterrows():
        item = tables.item(row["ps_id"], row["tau_day"])
        expected = ((s["ps_id"] == row["ps_id"]) & (s["available_from"] <= row["issue_date"])).sum()
        assert len(item["sample_x"]) == expected
        # targets hold the whole season, whatever τ is
        assert len(item["target_days"]) == (s["ps_id"] == row["ps_id"]).sum()


def test_static_feature_masked_until_available(tables):
    row = _pick_issues(tables, 1, seed=4).iloc[0]
    i = tables.ps_row[row["ps_id"]]
    j = STATIC_NUMERIC.index("crop_load_fruits_per_tree")
    late = tables.static_avail[j].copy()
    late[i] = np.datetime64(row["issue_date"], "D") + np.timedelta64(1, "D")
    other = tables.with_weather(tables.weather)
    other.static_avail = {**tables.static_avail, j: late}

    item = other.item(row["ps_id"], row["tau_day"])
    assert not item["static_mask"][j]
    assert item["static"][j] == 0.0
    assert np.isnan(item["fruits_per_ha_obs"])
    count_rel = SAMPLE_FEATURES.index("fruit_count_rel") - 1
    assert not item["sample_mask"][:, count_rel].any()
    assert tables.item(row["ps_id"], row["tau_day"])["static_mask"][j]


# ------------------------------------------------------------------ split and fitting cutoffs


def test_split_windows_do_not_overlap(tables, processor):
    """Embargo years keep each split's records before the next split's first bloom."""
    p = tables.plots.dropna(subset=["split"])
    end = p["bloom_date"] + pd.to_timedelta(tables.season_days, unit="D")
    first_bloom = p.groupby("split")["bloom_date"].min()
    last_record = end.groupby(p["split"]).max()
    assert last_record["train"] < first_bloom["val"]
    assert last_record["val"] < first_bloom["test"]


def test_normalizer_is_fitted_on_train_only(tables, normalizer):
    val_first_bloom = tables.plots.loc[tables.plots["split"] == "val", "bloom_date"].min()
    assert normalizer.fitted_on["split"] == "train"
    assert pd.Timestamp(normalizer.fitted_on["latest_record_date"]) < val_first_bloom

    train = tables.plots[tables.plots["split"] == "train"]
    expected = train[list(STATIC_NUMERIC)].astype(float)
    np.testing.assert_allclose(normalizer.static_mean[: len(STATIC_NUMERIC)], expected.mean(), rtol=1e-5)
    assert set(normalizer.vocab["region"][1:]) == set(train["region"])
    assert len(normalizer.static_mean) == len(STATIC_NUMERIC) + len(ISSUE_NUMERIC)


def test_unseen_categories_encode_as_unknown(normalizer):
    assert normalizer.encode("region", "atlantis")[0] == 0


def test_normalizer_round_trip(tmp_path, normalizer):
    normalizer.save(tmp_path / "n.json")
    loaded = Normalizer.load(tmp_path / "n.json")
    np.testing.assert_array_equal(loaded.daily_std, normalizer.daily_std)
    assert loaded.vocab == normalizer.vocab


# ------------------------------------------------------------------ dataset and batches


def test_datasets_and_collate(tables, normalizer, processor):
    train = IssueDataset(tables, "train", normalizer, mode="random_issue", scenario="random", seed=0)
    test = IssueDataset(tables, "test", normalizer, mode="all_issues")
    assert len(train) == tables.issues.loc[tables.issues["split"] == "train", "ps_id"].nunique()
    assert len(test) == (tables.issues["split"] == "test").sum()

    batch = collate_issues([train[i] for i in range(8)])
    B, D = 8, tables.season_days + 1
    assert batch["daily"].shape == (B, D, len(DAILY_CHANNELS))
    assert batch["static"].shape == (B, len(STATIC_NUMERIC) + len(ISSUE_NUMERIC))
    assert batch["cats"].dtype == torch.int64
    assert batch["sample_x"].shape[0] == B and batch["sample_x"].shape[2] == len(SAMPLE_FEATURES)
    assert batch["sample_valid"].shape == batch["sample_x"].shape[:2]
    assert (batch["window_start"] == batch["tau_day"] + processor.booking_lead_days).all()
    assert torch.isfinite(batch["daily"]).all() and torch.isfinite(batch["static"]).all()


def test_random_issue_mode_changes_with_epoch(tables, normalizer):
    ds = IssueDataset(tables, "train", normalizer, mode="random_issue", seed=0)
    taus = []
    for epoch in range(6):
        ds.set_epoch(epoch)
        taus.append(ds[0]["tau_day"])
    assert len(set(taus)) > 1
    ds.set_epoch(0)
    assert ds[0]["tau_day"] == taus[0]
