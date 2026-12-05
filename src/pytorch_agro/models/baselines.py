"""Baselines B0-B2 (ARCH.md §5.4). B3 lives in curve_baseline.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pytorch_agro.data.schema import STATIC_CATEGORICAL
from pytorch_agro.models.base import DatePrediction
from pytorch_agro.models.inputs import CAT, CH, SF, iter_items, season_cum_gdd, season_labels, variety_of


class CalendarBaseline:
    """B0: median days from bloom to the season's best day, per variety."""

    name = "b0_calendar"

    def fit(self, tables) -> CalendarBaseline:
        labels = season_labels(tables)
        self.days_ = labels.groupby("variety")["t_star_day"].median().to_dict()
        self.default_ = float(labels["t_star_day"].median())
        return self

    def predict(self, tables, issues: pd.DataFrame) -> DatePrediction:
        v = variety_of(tables, issues["ps_id"])
        return DatePrediction(day=np.array([round(self.days_.get(x, self.default_)) for x in v]))


class GddBaseline:
    """B1: median accumulated GDD at the season's best day, per variety.
    At τ, future GDD comes from the climatology scenario."""

    name = "b1_gdd"

    def fit(self, tables) -> GddBaseline:
        labels = season_labels(tables)
        gdd = [season_cum_gdd(tables, ps)[d] for ps, d in zip(labels["ps_id"], labels["t_star_day"])]
        labels = labels.assign(gdd=gdd)
        self.threshold_ = labels.groupby("variety")["gdd"].median().to_dict()
        self.default_ = float(labels["gdd"].median())
        return self

    def predict(self, tables, issues: pd.DataFrame) -> DatePrediction:
        v = variety_of(tables, issues["ps_id"])
        day = np.empty(len(issues), dtype=int)
        for pos, item in iter_items(tables, issues):
            cum = item["daily"][:, CH["cum_gdd"]]
            reached = np.flatnonzero(cum >= self.threshold_.get(v[pos], self.default_))
            day[pos] = reached[0] if reached.size else len(cum) - 1
        return DatePrediction(day=day)


def summary_features(item: dict, season_days: int) -> np.ndarray:
    """Season-so-far aggregates at τ (diagnostic features for B2)."""
    tau = item["tau_day"]
    d = item["daily"]
    known = d[:, CH["observed"]] > 0.5
    last_obs = int(np.flatnonzero(known)[-1]) if known.any() else 0
    rain = d[:, CH["rain_mm"]]
    cum_gdd = d[:, CH["cum_gdd"]]
    proj = [cum_gdd[min(x, season_days)] for x in (240, 300, 360, 420)]

    s = item["sample_x"]
    m = item["sample_mask"]

    def last(col: str) -> float:
        j = SF[col]
        ok = m[:, j - 1]
        return float(s[ok, j][-1]) if ok.any() else np.nan

    brix, acid = last("brix"), last("acid")
    ratio = brix / acid if acid and not np.isnan(acid) else np.nan
    ratios = s[:, SF["brix"]] / np.where(s[:, SF["acid"]] > 0, s[:, SF["acid"]], np.nan)
    ok = m[:, SF["brix"] - 1] & m[:, SF["acid"] - 1]
    slope = np.nan
    if ok.sum() >= 2:
        x, y = s[ok, SF["day_frac"]][-3:], ratios[ok][-3:]
        slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else np.nan
    static = np.where(item["static_mask"], item["static"], np.nan)
    return np.concatenate(
        [
            static,
            [
                tau,
                cum_gdd[last_obs],
                d[last_obs, CH["cum_deficit_mm"]],
                d[last_obs, CH["cum_hot_days"]],
                rain[max(0, last_obs - 29) : last_obs + 1].sum(),
                *proj,
                len(s),
                s[-1, SF["day_frac"]] * season_days if len(s) else np.nan,
                last("weight_g"),
                last("juice_frac"),
                brix,
                acid,
                ratio,
                slope,
                last("fruit_count_rel"),
            ],
        ]
    )


class GbmBaseline:
    """B2: gradient boosting regressing the days from τ to t*_τ directly. Diagnostic only:
    it produces no curves and cannot flag a missing feasible date."""

    name = "b2_gbm"

    def __init__(self, max_train_issues: int = 30_000, seed: int = 0):
        self.max_train_issues = max_train_issues
        self.seed = seed

    def _matrix(self, tables, issues: pd.DataFrame) -> np.ndarray:
        rows = []
        cats = []
        for _, item in iter_items(tables, issues):
            rows.append(summary_features(item, tables.season_days))
            cats.append([self.codes_[c].get(item["cats"][CAT[c]], -1) for c in STATIC_CATEGORICAL])
        return np.column_stack([np.array(cats, dtype=float), np.array(rows)])

    def fit(self, tables) -> GbmBaseline:
        train = tables.issues[(tables.issues["split"] == "train") & (tables.issues["oracle_status"] == "feasible")]
        if len(train) > self.max_train_issues:
            train = train.sample(self.max_train_issues, random_state=self.seed)
        p = tables.plots[tables.plots["split"] == "train"]
        self.codes_ = {c: {v: i for i, v in enumerate(sorted(p[c].astype(str).unique()))} for c in STATIC_CATEGORICAL}
        X = self._matrix(tables, train)
        y = (train["t_star_day"] - train["tau_day"]).to_numpy(float)
        cat_mask = np.zeros(X.shape[1], dtype=bool)
        cat_mask[: len(STATIC_CATEGORICAL)] = True
        X[:, : len(STATIC_CATEGORICAL)] = np.where(X[:, : len(STATIC_CATEGORICAL)] < 0, np.nan, X[:, : len(STATIC_CATEGORICAL)])
        self.model_ = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, categorical_features=cat_mask, random_state=self.seed
        ).fit(X, y)
        self.n_features_ = X.shape[1]
        return self

    def predict(self, tables, issues: pd.DataFrame) -> DatePrediction:
        X = self._matrix(tables, issues)
        X[:, : len(STATIC_CATEGORICAL)] = np.where(X[:, : len(STATIC_CATEGORICAL)] < 0, np.nan, X[:, : len(STATIC_CATEGORICAL)])
        lead = self.model_.predict(X)
        return DatePrediction(day=np.round(issues["tau_day"].to_numpy() + lead).astype(int))

