from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pytorch_agro.config import load_data_config, load_processor_config, load_synth_config
from pytorch_agro.synth.generate import generate

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

SMALL = {
    "n_farms": 14,
    "crop_years": [2010, 2012],
    "weather_dates": ["1998-01-01", "2014-06-30"],
}


@pytest.fixture(scope="session")
def processor():
    return load_processor_config(CONFIGS / "processor.yaml")


@pytest.fixture(scope="session")
def data_cfg():
    return load_data_config(CONFIGS / "data.yaml")


@pytest.fixture(scope="session")
def make_dataset(tmp_path_factory, processor, data_cfg):
    """Generate a small dataset once per (variant, overrides) and load its tables."""
    cache: dict[str, dict] = {}

    def _make(variant: str = "reference", extra: dict | None = None, name: str | None = None) -> dict:
        key = name or variant
        if key not in cache:
            overrides = {**SMALL, **(extra or {})}
            cfg = load_synth_config(CONFIGS / "synth.yaml", variant=variant, overrides=overrides)
            out = generate(cfg, processor, data_cfg, tmp_path_factory.mktemp(key))
            cache[key] = {
                "cfg": cfg,
                "dir": out,
                "plots": pd.read_parquet(out / "plots.parquet"),
                "truth": pd.read_parquet(out / "truth.parquet"),
                "samples": pd.read_parquet(out / "samples.parquet"),
                "curves": pd.read_parquet(out / "curves.parquet"),
                "weather": pd.read_parquet(out / "weather.parquet"),
            }
        return cache[key]

    return _make


@pytest.fixture(scope="session")
def reference(make_dataset):
    return make_dataset("reference")


SPAN = {
    "n_farms": 14,
    "crop_years": [2017, 2023],  # train 2017-18, embargo 2019, val 2020, embargo 2021, test 2022-23
    "weather_dates": ["2004-01-01", "2025-06-30"],
}


@pytest.fixture(scope="session")
def span(make_dataset):
    """A small dataset whose crop years cover train, val and test."""
    return make_dataset("reference", SPAN, name="span")


@pytest.fixture(scope="session")
def tables(span, data_cfg, processor):
    from pytorch_agro.data.dataset import SyntheticTables

    return SyntheticTables(span["dir"], data_cfg, processor)


@pytest.fixture(scope="session")
def normalizer(tables):
    from pytorch_agro.data.dataset import fit_normalizer

    return fit_normalizer(tables, split="train")
