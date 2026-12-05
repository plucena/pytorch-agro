"""Cohort × crop-year split (ARCH.md §4)."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from pytorch_agro.config import DataConfig
from pytorch_agro.data.splits import OOD, assign_cohorts, row_split


@pytest.fixture
def farms() -> pd.DataFrame:
    regions = ["norte"] * 40 + ["centro"] * 40 + ["sul"] * 20 + ["triangulo_mineiro"] * 20
    return pd.DataFrame({"farm_id": [f"F{i:03d}" for i in range(len(regions))], "region": regions})


def test_each_farm_gets_one_cohort_stratified_by_region(farms, data_cfg):
    cohort = assign_cohorts(farms, data_cfg, seed=1)
    assert set(cohort) == set(farms["farm_id"])
    f = farms.assign(cohort=farms["farm_id"].map(cohort))
    assert (f.loc[f["region"] == data_cfg.ood_region, "cohort"] == OOD).all()
    for region, g in f[f["region"] != data_cfg.ood_region].groupby("region"):
        shares = g["cohort"].value_counts(normalize=True)
        for name, share in data_cfg.cohorts.items():
            assert abs(shares.get(name, 0.0) - share) <= 0.05, (region, name)


def test_row_split_rules(data_cfg):
    assert row_split("A", 2012, data_cfg) == "train"
    assert row_split("A", 2020, data_cfg) == "val"
    assert row_split("A", 2023, data_cfg) == "test"
    assert row_split("B", 2012, data_cfg) is None
    assert row_split("B", 2020, data_cfg) == "val"
    assert row_split("C", 2020, data_cfg) is None
    assert row_split("C", 2022, data_cfg) == "test"
    assert row_split(OOD, 2015, data_cfg) is None
    assert row_split(OOD, 2024, data_cfg) == "test_ood"
    for embargo_year in data_cfg.embargo:
        for cohort in ("A", "B", "C", OOD):
            assert row_split(cohort, embargo_year, data_cfg) is None


def test_generated_dataset_split_columns(reference, data_cfg):
    p = reference["plots"]
    assert (p.groupby("farm_id")["cohort"].nunique() == 1).all()
    used = p.dropna(subset=["split"])
    assert set(used.loc[used["cohort"] == "C", "split"]) <= {"test"}
    assert set(used.loc[used["cohort"] == "B", "split"]) <= {"val", "test"}
    assert set(used.loc[used["cohort"] == OOD, "split"]) <= {"test_ood"}
    assert not p.loc[p["crop_year"].isin(data_cfg.embargo), "split"].notna().any()


def test_data_config_rejects_overlaps():
    base = {
        "cohorts": {"A": 1.0},
        "cohort_use": {"A": ["train"]},
        "ood_region": None,
        "crop_years": {"train": [2010, 2015], "val": [2015, 2016]},
        "embargo": [],
    }
    with pytest.raises(ValidationError):
        DataConfig.model_validate(base)
    with pytest.raises(ValidationError):
        DataConfig.model_validate({**base, "crop_years": {"train": [2010, 2014]}, "embargo": [2014]})
