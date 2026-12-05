"""B3: parametric curves against GDD, adjusted per plot (ARCH.md §5.4).

1. Variety curves: per variety, fit parametric curves against cumulative GDD on all train samples
   (weight logistic; juice rise-plateau-decline; Brix rising to a ceiling; acidity decaying to a floor;
   retention from a hazard that rises after maturity).
2. Plot adjustments θ = (weight scale, maturation speed, juice shift, Brix shift, acid scale, drop scale):
   fit per train plot-season on all its samples, with weak priors.
3. Priors from static features: ridge regression of θ on plot features gives a prior mean μ(x);
   the residual spread gives the prior width.
4. At issue date τ: MAP estimate of θ from the samples available at τ, shrunk toward μ(x).
   Future GDD comes from the same climatology scenario as every other method, and the curves go
   through the shared harvest rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

from pytorch_agro.decision.rule import CURVE_KEYS
from pytorch_agro.models.base import CurvePrediction
from pytorch_agro.models.inputs import CAT, CH, SF, ST, iter_items, season_cum_gdd, season_labels

QUALITY = ("weight_g", "juice_frac", "brix", "acid")
THETA = ("weight_scale", "speed", "juice_shift", "brix_shift", "acid_scale", "drop_scale")
WIDE_PRIOR_SD = np.array([0.3, 0.15, 0.05, 1.0, 0.3, 1.0])
PRIOR_FEATURES = (
    "hlb_incidence", "leaf_n_g_kg", "crop_load_fruits_per_tree", "tree_age", "irrigated", "altitude_m",
    "lat", "sand_pct", "n_applied_kg_ha", "trees_per_ha", "cvc_incidence",
)  # fmt: skip


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class VarietyCurves:
    w: np.ndarray  # Wmax, g50, s
    j: np.ndarray  # j0, jpk, jm, js, jr, jd
    b: np.ndarray  # b0, bmax, bm, bs
    a: np.ndarray  # ainf, a0, k
    r: np.ndarray  # h0, h1, gm, gs

    @staticmethod
    def weight(p, g):
        return p[0] * _sig((g - p[1]) / p[2])

    @staticmethod
    def juice(p, g):
        return p[0] + (p[1] - p[0]) * _sig((g - p[2]) / p[3]) - p[4] * np.maximum(g - p[5], 0.0) / 1000.0

    @staticmethod
    def brix(p, g):
        return p[0] + (p[1] - p[0]) * _sig((g - p[2]) / p[3])

    @staticmethod
    def acid(p, g):
        return p[0] + (p[1] - p[0]) * np.exp(-p[2] * g / 1000.0)

    @staticmethod
    def cum_hazard(p, g_series):
        rate = p[0] + p[1] * _sig((g_series - p[2]) / p[3])
        return np.cumsum(rate, axis=-1) - rate[..., :1]

    def quality(self, g: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
        tw, tt, tj, tb, ta, _ = theta
        gs = g * np.exp(-tt)
        return {
            "weight_g": self.weight(self.w, gs) * np.exp(tw),
            "juice_frac": self.juice(self.j, gs) + tj,
            "brix": self.brix(self.b, gs) + tb,
            "acid": self.acid(self.a, gs) * np.exp(ta),
        }

    def retention(self, g_series: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.exp(-self.cum_hazard(self.r, g_series * np.exp(-theta[1])) * np.exp(theta[5]))


@dataclass
class PlotData:
    """Samples of one plot-season with the GDD series they sit on."""

    g_series: np.ndarray  # (D,) cumulative GDD since bloom
    days: np.ndarray  # (K,) sample days
    values: dict[str, np.ndarray]  # quality target -> (K,) with NaN where missing
    count_rel: np.ndarray  # (K,) fruit count relative to crop load, NaN where missing


def _static(item: dict) -> np.ndarray:
    """Raw static features with unavailable values as NaN."""
    return np.where(item["static_mask"], item["static"], np.nan)


def _plot_data(item: dict, season_days: int) -> PlotData:
    s = item["sample_x"]
    m = item["sample_mask"]
    days = np.rint(s[:, SF["day_frac"]] * season_days).astype(int)
    vals = {k: np.where(m[:, SF[k] - 1], s[:, SF[k]], np.nan) for k in QUALITY}
    count = np.where(m[:, SF["fruit_count_rel"] - 1], s[:, SF["fruit_count_rel"]], np.nan)
    return PlotData(item["daily"][:, CH["cum_gdd"]], days, vals, count)


class CurveBaseline:
    name = "b3_curves"

    def __init__(self, ridge_alpha: float = 1.0, max_train_plots: int | None = None, seed: int = 0):
        self.ridge_alpha = ridge_alpha
        self.max_train_plots = max_train_plots
        self.seed = seed

    # ---------------------------------------------------------------- fitting

    def fit(self, tables) -> CurveBaseline:
        p = tables.plots[tables.plots["split"] == "train"]
        if self.max_train_plots and len(p) > self.max_train_plots:
            p = p.sample(self.max_train_plots, random_state=self.seed)
        season_items = {ps: tables.item(ps, tables.season_days + 1) for ps in p["ps_id"]}
        data = {ps: _plot_data(it, tables.season_days) for ps, it in season_items.items()}
        variety = p.set_index("ps_id")["variety"]

        labels = season_labels(tables).set_index("ps_id")
        self.curves_: dict[str, VarietyCurves] = {}
        for v in sorted(variety.unique()):
            ids = [ps for ps in variety.index[variety == v]]
            m_gdd = np.median(
                [season_cum_gdd(tables, ps)[labels.at[ps, "t_star_day"]] for ps in ids if ps in labels.index]
                or [3000.0]
            )
            self.curves_[v] = self._fit_variety([data[ps] for ps in ids], m_gdd)

        # measurement spread around the variety curves (first pass), then per-plot θ with wide priors
        self.sigma_ = self._residual_sd(data, variety, {ps: np.zeros(6) for ps in data})
        thetas = {ps: self._map_theta(self.curves_[variety[ps]], d, np.zeros(6), WIDE_PRIOR_SD) for ps, d in data.items()}
        self.sigma_ = self._residual_sd(data, variety, thetas)

        # priors from static features
        X = self._prior_X(np.stack([_static(season_items[ps]) for ps in data]),
                          [season_items[ps]["cats"] for ps in data], fit=True)  # fmt: skip
        T = np.stack([thetas[ps] for ps in data])
        self.ridge_ = Ridge(alpha=self.ridge_alpha).fit(X, T)
        self.prior_sd_ = np.maximum((T - self.ridge_.predict(X)).std(axis=0), 1e-3)

        load = pd.Series({ps: _static(season_items[ps])[ST["crop_load_fruits_per_tree"]] for ps in data})
        self.default_load_ = load.groupby(variety.loc[load.index]).median().to_dict()
        return self

    def _fit_variety(self, plots: list[PlotData], m: float) -> VarietyCurves:
        g = {k: [] for k in QUALITY}
        y = {k: [] for k in QUALITY}
        for d in plots:
            gs = d.g_series[d.days]
            for k in QUALITY:
                ok = ~np.isnan(d.values[k])
                g[k].append(gs[ok])
                y[k].append(d.values[k][ok])
        g = {k: np.concatenate(v) for k, v in g.items()}
        y = {k: np.concatenate(v) for k, v in y.items()}

        def fit(fn, x0, lo, hi, k):
            return least_squares(lambda p: fn(p, g[k]) - y[k], x0, bounds=(lo, hi)).x

        inf = np.inf
        w = fit(VarietyCurves.weight, [180, 0.55 * m, 0.12 * m], [10, 0, 1], [inf, inf, inf], "weight_g")
        j = fit(VarietyCurves.juice, [0.3, 0.55, 0.75 * m, 0.1 * m, 0.25, 1.1 * m],
                [0, 0, 0, 1, 0, 0], [1, 1, inf, inf, inf, inf], "juice_frac")  # fmt: skip
        b = fit(VarietyCurves.brix, [5, 12, 0.7 * m, 0.18 * m], [0, 0, 0, 1], [20, 20, inf, inf], "brix")
        a = fit(VarietyCurves.acid, [0.8, 3.0, 3000 / m], [0, 0, 0], [5, 10, inf], "acid")
        r = self._fit_retention(plots, m)
        return VarietyCurves(np.asarray(w), np.asarray(j), np.asarray(b), np.asarray(a), r)

    @staticmethod
    def _count_pairs(d: PlotData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """log(count_k / count_first) with the sample days of k and of the first count."""
        ok = np.flatnonzero(~np.isnan(d.count_rel) & (d.count_rel > 0))
        if ok.size < 2:
            return np.zeros(0), np.zeros(0, int), np.zeros(0, int)
        first = ok[0]
        rest = ok[1:]
        return np.log(d.count_rel[rest] / d.count_rel[first]), d.days[rest], np.full(rest.size, d.days[first])

    def _fit_retention(self, plots: list[PlotData], m: float) -> np.ndarray:
        series, ys, dk, d0 = [], [], [], []
        for i, d in enumerate(plots):
            y, a, b = self._count_pairs(d)
            if y.size:
                series.append(d.g_series)
                ys.append(y)
                dk.append(np.column_stack([np.full(a.size, len(series) - 1), a]))
                d0.append(b)
        default = np.array([4e-4, 3e-3, m, 0.08 * m])
        if not ys:
            return default
        G = np.stack(series)
        y = np.concatenate(ys)
        idx = np.concatenate(dk)
        first = np.concatenate(d0)

        def resid(p):
            H = VarietyCurves.cum_hazard(p, G)
            return -(H[idx[:, 0], idx[:, 1]] - H[idx[:, 0], first]) - y

        return least_squares(resid, default, bounds=([0, 0, 0, 1], [0.05, 0.05, np.inf, np.inf])).x

    def _residuals(self, vc: VarietyCurves, d: PlotData, theta: np.ndarray, sigma: dict) -> np.ndarray:
        q = vc.quality(d.g_series[d.days], theta)
        parts = []
        for k in QUALITY:
            ok = ~np.isnan(d.values[k])
            parts.append((d.values[k][ok] - q[k][ok]) / sigma[k])
        y, dk, d0 = self._count_pairs(d)
        if y.size:
            ret = vc.retention(d.g_series, theta)
            pred = np.log(ret[dk] / ret[d0])
            parts.append((y - pred) / sigma["count"])
        return np.concatenate(parts) if parts else np.zeros(0)

    def _map_theta(self, vc: VarietyCurves, d: PlotData, mu: np.ndarray, sd: np.ndarray, sigma=None) -> np.ndarray:
        return self._posterior(vc, d, mu, sd, sigma)[0]

    def _posterior(
        self, vc: VarietyCurves, d: PlotData, mu: np.ndarray, sd: np.ndarray, sigma=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """MAP estimate of θ and its Laplace covariance (residuals are already standardized)."""
        sigma = sigma or self.sigma_
        if len(d.days) == 0:
            return mu.copy(), np.diag(sd**2)

        def resid(theta):
            return np.concatenate([self._residuals(vc, d, theta, sigma), (theta - mu) / sd])

        res = least_squares(resid, mu, method="lm")
        cov = np.linalg.pinv(res.jac.T @ res.jac)
        return res.x, (cov + cov.T) / 2

    def posterior(self, item: dict, season_days: int) -> dict:
        """Everything needed to draw curves for one issue date: variety curves, θ posterior, fruit at set."""
        v = item["cats"][CAT["variety"]]
        vc = self.curves_[v]
        static = _static(item)
        mu = self.ridge_.predict(self._prior_X(static[None, :], [item["cats"]]))[0]
        theta, cov = self._posterior(vc, _plot_data(item, season_days), mu, self.prior_sd_)
        load = static[ST["crop_load_fruits_per_tree"]]
        if np.isnan(load):
            load = self.default_load_.get(v, np.nanmedian(list(self.default_load_.values())))
        return {"curves": vc, "theta": theta, "cov": cov, "fruits_per_ha": static[ST["trees_per_ha"]] * load}

    @staticmethod
    def curves_at(vc: VarietyCurves, g_series: np.ndarray, theta: np.ndarray, days: np.ndarray) -> dict[str, np.ndarray]:
        q = vc.quality(g_series[days], theta)
        q["retention"] = vc.retention(g_series, theta)[days]
        return q

    def _residual_sd(self, data, variety, thetas) -> dict[str, float]:
        unit = {k: 1.0 for k in QUALITY} | {"count": 1.0}
        res = {k: [] for k in unit}
        for ps, d in data.items():
            vc = self.curves_[variety[ps]]
            q = vc.quality(d.g_series[d.days], thetas[ps])
            for k in QUALITY:
                ok = ~np.isnan(d.values[k])
                res[k].append(d.values[k][ok] - q[k][ok])
            y, dk, d0 = self._count_pairs(d)
            if y.size:
                ret = vc.retention(d.g_series, thetas[ps])
                res["count"].append(y - np.log(ret[dk] / ret[d0]))
        return {k: float(np.std(np.concatenate(v))) if v and np.concatenate(v).size else unit[k] for k, v in res.items()}

    def _prior_X(self, static: np.ndarray, cats: list, fit: bool = False) -> np.ndarray:
        cols = [ST[f] for f in PRIOR_FEATURES]
        x = static[:, cols].astype(float)
        if fit:
            self.x_mean_ = np.nanmean(x, axis=0)
            self.x_std_ = np.where(np.nanstd(x, axis=0) > 0, np.nanstd(x, axis=0), 1.0)
            self.rootstocks_ = sorted({c[CAT["rootstock"]] for c in cats})
        x = np.nan_to_num((x - self.x_mean_) / self.x_std_, nan=0.0)
        onehot = np.array([[float(c[CAT["rootstock"]] == r) for r in self.rootstocks_] for c in cats])
        return np.column_stack([x, onehot])

    # ---------------------------------------------------------------- prediction

    def predict(self, tables, issues: pd.DataFrame) -> CurvePrediction:
        days = tables.curves.days
        n = len(issues)
        out = {k: np.empty((n, len(days)), dtype=np.float32) for k in CURVE_KEYS}
        fruits = np.empty(n)
        for pos, item in iter_items(tables, issues):
            v = item["cats"][CAT["variety"]]
            vc = self.curves_[v]
            static = _static(item)
            mu = self.ridge_.predict(self._prior_X(static[None, :], [item["cats"]]))[0]
            d = _plot_data(item, tables.season_days)
            theta = self._map_theta(vc, d, mu, self.prior_sd_)
            q = vc.quality(d.g_series[days], theta)
            for k in QUALITY:
                out[k][pos] = q[k]
            out["retention"][pos] = vc.retention(d.g_series, theta)[days]
            load = static[ST["crop_load_fruits_per_tree"]]
            if np.isnan(load):
                load = self.default_load_.get(v, np.nanmedian(list(self.default_load_.values())))
            fruits[pos] = item["static"][ST["trees_per_ha"]] * load
        return CurvePrediction(days=days, curves=out, fruits_per_ha=fruits)
