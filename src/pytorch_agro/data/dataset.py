"""Issue-date dataset (ARCH.md §1.4, milestone 3).

One item = one plot-season at one issue date τ. Inputs contain only what was known at τ:
- static features whose availability date is on or before τ,
- weather observed up to the day before τ, then a weather scenario,
- maturation samples whose lab results were available by τ.
Targets (all samples of the season and the oracle's t*_τ) are labels, never inputs.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from pytorch_agro.config import DataConfig, ProcessorConfig
from pytorch_agro.data.features import daily_channels
from pytorch_agro.data.issue_dates import issue_schedule
from pytorch_agro.data.normalize import Normalizer
from pytorch_agro.data.scenarios import Scenario, WeatherStore
from pytorch_agro.data.schema import (
    DAILY_CHANNELS,
    ISSUE_NUMERIC,
    NORMALIZED_DAILY,
    SAMPLE_FEATURES,
    SAMPLE_VALUES,
    STATIC_AVAILABILITY,
    STATIC_CATEGORICAL,
    STATIC_NUMERIC,
    TARGET_VALUES,
)
from pytorch_agro.decision.oracle import CurveTable, oracle_for_issues
from pytorch_agro.decision.rule import FEASIBLE, NO_FEASIBLE_DATE, NO_WINDOW

STATUS_CODE = {FEASIBLE: 0, NO_FEASIBLE_DATE: 1, NO_WINDOW: 2}
_CROP_LOAD = STATIC_NUMERIC.index("crop_load_fruits_per_tree")
_TREES = STATIC_NUMERIC.index("trees_per_ha")
_N_DAILY_NORM = len(NORMALIZED_DAILY)
assert DAILY_CHANNELS[:_N_DAILY_NORM] == NORMALIZED_DAILY


class SyntheticTables:
    """A generated dataset loaded for training and evaluation."""

    def __init__(
        self,
        root: str | Path,
        data_cfg: DataConfig,
        processor: ProcessorConfig,
        load_curves: bool = True,
    ):
        root = Path(root)
        resolved = yaml.safe_load((root / "config_resolved.yaml").read_text(encoding="utf-8"))
        self.root = root
        self.cfg = data_cfg
        self.processor = processor
        self.season_days = int(resolved["synth"]["season_days"])
        if processor.season_end_days > self.season_days:
            raise ValueError("processor season_end_days is past the generated season")

        self.plots = pd.read_parquet(root / "plots.parquet")
        self.weather = WeatherStore(pd.read_parquet(root / "weather.parquet"))

        issues = issue_schedule(self.plots, data_cfg, processor)
        issues = issues.merge(self.plots[["ps_id", "split", "cohort", "crop_year", "variety_group"]], on="ps_id")
        self.curves: CurveTable | None = None
        if load_curves:
            self.curves = CurveTable.from_parquet(root / "curves.parquet")
            truth = pd.read_parquet(root / "truth.parquet", columns=["ps_id", "fruits_per_ha"]).set_index("ps_id")
            issues = oracle_for_issues(self.curves, truth["fruits_per_ha"], issues, processor)
        self.issues = issues

        p = self.plots
        self.ps_row = {ps: i for i, ps in enumerate(p["ps_id"])}
        self.farm = p["farm_id"].to_numpy()
        self.bloom = p["bloom_date"].to_numpy("datetime64[D]")
        doy = p["bloom_date"].dt.day_of_year.to_numpy()
        self.bloom_doy = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
        self.static_raw = p[list(STATIC_NUMERIC)].astype(float).to_numpy()
        self.static_avail = {
            STATIC_NUMERIC.index(f): p[c].to_numpy("datetime64[D]") for f, c in STATIC_AVAILABILITY.items()
        }
        self.categories = p[list(STATIC_CATEGORICAL)].astype(str).to_numpy()

        samples = pd.read_parquet(root / "samples.parquet").sort_values(["ps_id", "day"])
        self.samples = {
            ps: (
                g["day"].to_numpy(),
                g["available_from"].to_numpy("datetime64[D]"),
                g[list(TARGET_VALUES)].to_numpy(float),
                g["n_marked_trees"].to_numpy(float),
            )
            for ps, g in samples.groupby("ps_id", sort=False)
        }

    def with_weather(self, store: WeatherStore) -> SyntheticTables:
        clone = copy.copy(self)
        clone.weather = store
        return clone

    # ------------------------------------------------------------------ items

    def issue_date(self, ps_id: str, tau_day: int) -> np.datetime64:
        return self.bloom[self.ps_row[ps_id]] + np.timedelta64(int(tau_day), "D")

    def item(
        self,
        ps_id: str,
        tau_day: int,
        scenario: Scenario = "climatology",
        normalizer: Normalizer | None = None,
    ) -> dict:
        assert self.cfg.features is not None
        i = self.ps_row[ps_id]
        issue = self.issue_date(ps_id, tau_day)

        # --- static features, masked when not yet available at τ
        x = self.static_raw[i].copy()
        for j, dates in self.static_avail.items():
            if dates[i] > issue:
                x[j] = np.nan
        static = np.concatenate([x, self.bloom_doy[i], [float(tau_day)]])
        static_mask = ~np.isnan(static)
        crop_load = x[_CROP_LOAD]

        # --- weather known at τ + scenario
        w = self.weather.compose(self.farm[i], self.bloom[i], issue, scenario, self.cfg, self.season_days)
        daily = daily_channels(w, self.cfg.features, self.season_days)

        # --- maturation samples available at τ
        days, available, values, trees = self.samples.get(
            ps_id, (np.zeros(0, int), np.zeros(0, "datetime64[D]"), np.zeros((0, len(TARGET_VALUES))), np.zeros(0))
        )
        known = available <= issue
        sx = self._sample_features(days[known], values[known], trees[known], crop_load)

        if normalizer is not None:
            static = np.where(static_mask, (static - normalizer.static_mean) / normalizer.static_std, 0.0)
            daily = daily.copy()
            daily[:, :_N_DAILY_NORM] = (daily[:, :_N_DAILY_NORM] - normalizer.daily_mean) / normalizer.daily_std
            sx[:, 1:] = (sx[:, 1:] - normalizer.sample_mean) / normalizer.sample_std
            cats = np.array([normalizer.encode(c, v)[0] for c, v in zip(STATIC_CATEGORICAL, self.categories[i])])
        else:
            cats = self.categories[i]
        sample_mask = ~np.isnan(sx[:, 1:])
        sx = np.nan_to_num(sx, nan=0.0)
        static = np.nan_to_num(static, nan=0.0)

        return {
            "ps_id": ps_id,
            "tau_day": int(tau_day),
            "window_start": int(tau_day) + self.processor.booking_lead_days,
            "static": static.astype(np.float32),
            "static_mask": static_mask,
            "cats": cats,
            "daily": daily.astype(np.float32),
            "sample_x": sx.astype(np.float32),
            "sample_mask": sample_mask,
            "fruits_per_ha_obs": float(self.static_raw[i, _TREES] * crop_load),
            "target_days": days,
            "target_values": np.nan_to_num(values, nan=0.0).astype(np.float32),
            "target_mask": ~np.isnan(values),
            # audit fields: latest record dates read into the inputs
            "audit_weather_until": self.weather.dates[w.max_source_index].to_datetime64()
            if w.max_source_index >= 0
            else None,
            "audit_samples_until": available[known].max() if known.any() else None,
        }

    def _sample_features(self, days: np.ndarray, values: np.ndarray, trees: np.ndarray, crop_load: float) -> np.ndarray:
        v = {k: values[:, j] for j, k in enumerate(TARGET_VALUES)}
        with np.errstate(divide="ignore", invalid="ignore"):
            count_rel = v["fruit_count_mean"] / crop_load
            drop_rel = v["fruit_drop_count"] / (np.where(trees > 0, trees, np.nan) * crop_load)
        cols = {
            "day_frac": days / self.season_days,
            "weight_g": v["weight_g"],
            "juice_frac": v["juice_frac"],
            "brix": v["brix"],
            "acid": v["acid"],
            "fruit_count_rel": count_rel,
            "fruit_drop_rel": drop_rel,
        }
        return np.stack([cols[c] for c in SAMPLE_FEATURES], axis=1).astype(float).reshape(-1, len(SAMPLE_FEATURES))


def fit_normalizer(tables: SyntheticTables, split: str = "train", max_daily_ps: int = 400, seed: int = 0) -> Normalizer:
    """Fit scalers and vocabularies on one split only (train by default)."""
    p = tables.plots
    rows = np.flatnonzero((p["split"] == split).to_numpy())
    if rows.size == 0:
        raise ValueError(f"split {split!r} has no plot-seasons")
    issues = tables.issues[tables.issues["split"] == split]

    static_rows = tables.static_raw[rows]
    issue_rows = np.column_stack(
        [tables.bloom_doy[[tables.ps_row[ps] for ps in issues["ps_id"]]], issues["tau_day"].to_numpy(float)]
    )
    # static and issue features come from different row sets; stats are per column, so fit separately
    sm, ss = Normalizer._stats(static_rows)
    im, is_ = Normalizer._stats(issue_rows)

    rng = np.random.default_rng(seed)
    pick = rng.choice(rows, size=min(max_daily_ps, rows.size), replace=False)
    daily = []
    for r in pick:
        ps = p["ps_id"].iat[r]
        end_tau = tables.season_days + 1  # fully observed season
        w = tables.weather.compose(
            tables.farm[r], tables.bloom[r], tables.issue_date(ps, end_tau), "climatology", tables.cfg, tables.season_days
        )
        daily.append(daily_channels(w, tables.cfg.features, tables.season_days)[:, :_N_DAILY_NORM])
    sample_rows = []
    for r in rows:
        ps = p["ps_id"].iat[r]
        if ps in tables.samples:
            d, _, v, t = tables.samples[ps]
            sample_rows.append(tables._sample_features(d, v, t, tables.static_raw[r, _CROP_LOAD])[:, 1:])

    dm, ds = Normalizer._stats(np.concatenate(daily))
    pm, ps_ = Normalizer._stats(np.concatenate(sample_rows))
    latest = (tables.bloom[rows] + np.timedelta64(tables.season_days, "D")).max()
    return Normalizer(
        static_mean=np.concatenate([sm, im]),
        static_std=np.concatenate([ss, is_]),
        daily_mean=dm,
        daily_std=ds,
        sample_mean=pm,
        sample_std=ps_,
        vocab=Normalizer.vocabulary({c: tables.categories[rows, j] for j, c in enumerate(STATIC_CATEGORICAL)}),
        fitted_on={"split": split, "n_plot_seasons": int(rows.size), "latest_record_date": str(latest)},
    )


class IssueDataset(torch.utils.data.Dataset):
    """mode="all_issues": every scheduled issue date (evaluation).
    mode="random_issue": one random issue date per plot-season per epoch (training).
    scenario: "climatology", an analog offset k, or "random" (climatology half the time, else an analog year).
    """

    def __init__(
        self,
        tables: SyntheticTables,
        split: str,
        normalizer: Normalizer,
        mode: str = "all_issues",
        scenario: Scenario | str = "climatology",
        seed: int = 0,
    ):
        if mode not in ("all_issues", "random_issue"):
            raise ValueError(mode)
        self.tables = tables
        self.normalizer = normalizer
        self.mode = mode
        self.scenario = scenario
        self.seed = seed
        self.epoch = 0
        self.issues = tables.issues[tables.issues["split"] == split].reset_index(drop=True)
        self.by_ps = list(self.issues.groupby("ps_id", sort=False).indices.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.issues) if self.mode == "all_issues" else len(self.by_ps)

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        row_idx = idx if self.mode == "all_issues" else int(rng.choice(self.by_ps[idx]))
        row = self.issues.iloc[row_idx]
        scenario = self.scenario
        if scenario == "random":
            offsets = self.tables.cfg.scenarios.offsets
            scenario = "climatology" if rng.random() < 0.5 else int(rng.choice(offsets))
        item = self.tables.item(row["ps_id"], int(row["tau_day"]), scenario, self.normalizer)
        item["issue_idx"] = int(row["issue_idx"])
        item["scenario"] = str(scenario)
        if "t_star_day" in row:
            item["t_star_day"] = int(row["t_star_day"])
            item["oracle_status"] = STATUS_CODE[row["oracle_status"]]
            item["j_star"] = float(row["j_star"])
        return item
