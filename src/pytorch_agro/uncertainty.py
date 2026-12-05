"""Uncertainty and the expected-value harvest decision (ARCH.md §5.3, milestone 8).

A sampler draws S whole-season curve sets per issue date, each smooth and consistent across the
five targets:
- B3: analog weather years × draws from the Laplace posterior of the plot parameters θ,
- hybrid: analog weather years × draws of θ around θ_B3 + Δθ (B3's posterior shape) with the network's residuals,
- MaturationNet: analog weather years × ensemble members.

The expected-value rule picks, inside the candidate window, the day with the largest expected
value E[V(d)] = mean over samples of J(d) if the sample meets the limits, else infeasible_value · J(d).
A ratio margin can still be added to the limits the samples are judged by, to absorb bias that
widening cannot (curve forms that are not exactly right). Spread and margin are tuned jointly on val.
The share of samples whose own best date is infeasible gives
P(no feasible date); above 0.5 the issue date is flagged.

A spread factor c widens the samples (θ covariance × c² for B3 and the hybrid, deviations from the
sample mean × c for the net). Two spreads are tuned on val: the one (with a ratio margin) that
minimizes regret drives the decision, and the one whose P10-P90 coverage is closest to 80% drives
the reported date intervals and P(no feasible date). Intervals always use the real quality limits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import zlib

import numpy as np
import pandas as pd
import torch

from pytorch_agro.config import ProcessorConfig
from pytorch_agro.decision.rule import (
    CURVE_KEYS,
    FEASIBLE,
    NO_FEASIBLE_DATE,
    NO_WINDOW,
    constraint_violation,
    decide,
    objective_values,
)
from pytorch_agro.models.inputs import CH

SPREADS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def issue_rng(seed: int, ps_id: str, tau_day: int) -> np.random.Generator:
    """Random draws for one issue date, determined by the issue itself (plot-season and issue day) only.

    The result for an issue date is then the same whether it is sampled alone or in any batch.
    """
    return np.random.default_rng([seed, zlib.crc32(str(ps_id).encode("utf-8")), int(tau_day)])
MARGINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
POSITIVE = ("weight_g", "acid", "retention")  # widened in log space


@dataclass(frozen=True)
class DecisionPrediction:
    day: np.ndarray  # (N,) recommended day since bloom
    status: np.ndarray  # (N,) FEASIBLE | NO_FEASIBLE_DATE | NO_WINDOW
    date_quantiles: np.ndarray  # (N, 3) P10/P50/P90 of the per-sample best day
    p_no_feasible: np.ndarray  # (N,)


def ev_decide(
    samples: dict[str, np.ndarray],
    fruits: np.ndarray,
    days: np.ndarray,
    tau: np.ndarray,
    processor: ProcessorConfig,
    real: ProcessorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """samples: key -> (S, n, D). Returns day, status, quantiles (n, 3), p_no_feasible (n,).

    `processor` holds the limits the decision uses (possibly with a safety margin). Date
    quantiles and P(no feasible date) describe the true best day, so they use the real limits
    (`real`, default `processor`).
    """
    real = real or processor
    S, n, D = samples["juice_frac"].shape
    flat = {k: v.reshape(S * n, D) for k, v in samples.items()}
    per = decide(flat, np.tile(fruits, S), days, np.tile(tau, S), real)
    per_day = per.day.reshape(S, n)
    p_nf = (per.status.reshape(S, n) != FEASIBLE).mean(axis=0)
    quantiles = np.percentile(per_day, [10, 50, 90], axis=0).T

    J = objective_values(samples, np.broadcast_to(fruits, (S, n)), processor)  # (S, n, D)
    viol = constraint_violation(samples, processor)
    ev = np.where(viol <= 0, J, processor.infeasible_value * J).mean(axis=0)  # (n, D)
    window = (days[None, :] >= (tau + processor.booking_lead_days)[:, None]) & (days[None, :] <= processor.season_end_days)
    has_window = window.any(axis=1)
    ev_day = days[np.argmax(np.where(window, ev, -np.inf), axis=1)]  # first max -> earliest
    least_bad = days[np.argmin(np.where(window, viol.mean(axis=0), np.inf), axis=1)]

    flagged = (p_nf > 0.5) | (np.where(window, ev, 0.0).max(axis=1) <= 0)
    day = np.where(flagged, least_bad, ev_day)
    status = np.where(~has_window, NO_WINDOW, np.where(flagged, NO_FEASIBLE_DATE, FEASIBLE))
    return np.where(has_window, day, -1), status, quantiles, p_nf


# ---------------------------------------------------------------------- samplers


class B3Sampler:
    """Analog weather years × draws from B3's Laplace posterior over the plot parameters."""

    def __init__(self, b3, n_theta: int = 5, seed: int = 0):
        self.b3 = b3
        self.n_theta = n_theta
        self.seed = seed
        self.name = f"{b3.name}_ev"

    def fit(self, tables) -> B3Sampler:
        if not hasattr(self.b3, "curves_"):
            self.b3.fit(tables)
        return self

    def sample(self, tables, issues: pd.DataFrame, spreads: Sequence[float], days: np.ndarray):
        offsets = tables.cfg.scenarios.offsets
        S = len(offsets) * self.n_theta
        n = len(issues)
        out = {c: {k: np.empty((S, n, len(days)), dtype=np.float32) for k in CURVE_KEYS} for c in spreads}
        fruits = np.empty(n)
        for i, (ps, tau) in enumerate(zip(issues["ps_id"], issues["tau_day"])):
            item = tables.item(ps, int(tau), "climatology")
            post = self.b3.posterior(item, tables.season_days)
            fruits[i] = post["fruits_per_ha"]
            rng = issue_rng(self.seed, ps, int(tau))
            z = rng.standard_normal((self.n_theta, len(post["theta"])))
            L = np.linalg.cholesky(post["cov"] + 1e-9 * np.eye(len(post["theta"])))
            g_series = [tables.item(ps, int(tau), k)["daily"][:, CH["cum_gdd"]] for k in offsets]
            for c in spreads:
                thetas = post["theta"] + c * z @ L.T
                s = 0
                for g in g_series:
                    for th in thetas:
                        curves = self.b3.curves_at(post["curves"], g, th, days)
                        for k in CURVE_KEYS:
                            out[c][k][s, i] = curves[k]
                        s += 1
        return out, fruits


class NetSampler:
    """Analog weather years × ensemble members of MaturationNet."""

    def __init__(self, members: list, name: str = "maturation_net_ev"):
        self.members = members
        self.name = name

    def sample(self, tables, issues: pd.DataFrame, spreads: Sequence[float], days: np.ndarray):
        draws = []
        fruits = None
        for k in tables.cfg.scenarios.offsets:
            for m in self.members:
                pred = m.predict(tables, issues, scenario=k)
                draws.append(pred.curves)
                fruits = pred.fruits_per_ha
        base = {k: np.stack([d[k] for d in draws]) for k in CURVE_KEYS}  # (S, n, D)
        out = {}
        for c in spreads:
            widened = {}
            for k, v in base.items():
                x = np.log(np.maximum(v, 1e-6)) if k in POSITIVE else v
                x = x.mean(0, keepdims=True) + c * (x - x.mean(0, keepdims=True))
                widened[k] = (np.exp(x) if k in POSITIVE else x).astype(np.float32)
            widened["retention"] = np.minimum(widened["retention"], 1.0)
            out[c] = widened
        return out, fruits


class HybridSampler:
    """Analog weather years × draws of the plot parameters for the hybrid (B3 + network).

    For each weather scenario the network runs once; then θ is drawn from B3's Laplace posterior
    centred on θ_B3 + Δθ (the network's correction), and the network's daily residuals are applied
    to every draw.
    """

    def __init__(self, forecaster, n_theta: int = 5, seed: int = 0, device: str = "cpu"):
        if getattr(forecaster, "kind", None) != "hybrid":
            raise ValueError("HybridSampler needs a hybrid MaturationNetForecaster")
        self.f = forecaster
        self.n_theta = n_theta
        self.seed = seed
        self.device = torch.device(device)
        self.name = "hybrid_net_ev"

    def sample(self, tables, issues: pd.DataFrame, spreads: Sequence[float], days: np.ndarray):
        from torch.utils.data import DataLoader

        from pytorch_agro.data.collate import collate_issues
        from pytorch_agro.models.hybrid import B3Augment
        from pytorch_agro.train import IssueFrameDataset, _to

        f = self.f
        model = f.model.to(self.device).eval()
        offsets = tables.cfg.scenarios.offsets
        S, n = len(offsets) * self.n_theta, len(issues)
        out = {c: {k: np.empty((S, n, len(days)), dtype=np.float32) for k in CURVE_KEYS} for c in spreads}
        fruits = np.empty(n)
        draws = [issue_rng(self.seed, ps, tau).standard_normal((self.n_theta, 6))
                 for ps, tau in zip(issues["ps_id"], issues["tau_day"])]  # fmt: skip
        z = torch.tensor(np.stack(draws), dtype=torch.float32, device=self.device)
        day_idx = torch.as_tensor(days, device=self.device)
        with torch.no_grad():
            for si, k in enumerate(offsets):
                ds = B3Augment(IssueFrameDataset(tables, issues, f.normalizer, scenario=k), f.b3, tables, f._b3_cache)
                pos = 0
                for batch in DataLoader(ds, batch_size=256, collate_fn=collate_issues):
                    b = len(batch["ps_id"])
                    bt = _to(batch, self.device)
                    comp = model.components(bt)
                    cov = bt["b3_cov"] + 1e-6 * torch.eye(6, device=self.device)
                    L, info = torch.linalg.cholesky_ex(cov)
                    diag = torch.diag_embed(torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp(min=0)))
                    L = torch.where((info > 0)[:, None, None], diag, L)
                    centre = bt["b3_theta"] + comp["delta"]
                    for c in spreads:
                        for t in range(self.n_theta):
                            theta = centre + c * (L @ z[pos : pos + b, t, :, None]).squeeze(-1)
                            curves = model.assemble(bt["b3_params"], theta, comp["G"], comp["r"])
                            for key in CURVE_KEYS:
                                out[c][key][si * self.n_theta + t, pos : pos + b] = curves[key][:, day_idx].cpu().numpy()
                    if si == 0:
                        obs = batch["fruits_per_ha_obs"].numpy()
                        fruits[pos : pos + b] = np.where(np.isnan(obs), f.default_fruits_, obs)
                    pos += b
        return out, fruits


# ---------------------------------------------------------------------- forecaster


class EVForecaster:
    """Wrap a sampler: decide by expected value, with the spread factor tuned on val."""

    def __init__(self, sampler, processor: ProcessorConfig, chunk: int = 256, log: Callable[[str], None] = print):
        self.sampler = sampler
        self.processor = processor
        self.chunk = chunk
        self.log = log
        self.name = sampler.name
        self.spread_ = 1.0
        self.target_coverage = 0.8

    def predict_grid(
        self, tables, issues: pd.DataFrame, spreads: Sequence[float], margins: Sequence[float] = (0.0,)
    ) -> dict[tuple[float, float], DecisionPrediction]:
        from pytorch_agro.evaluate import decision_processor

        days = tables.curves.days
        n = len(issues)
        keys = [(c, m) for c in spreads for m in margins]
        res = {k: (np.empty(n, int), np.empty(n, object), np.empty((n, 3)), np.empty(n)) for k in keys}
        for start in range(0, n, self.chunk):
            part = issues.iloc[start : start + self.chunk]
            samples, fruits = self.sampler.sample(tables, part, spreads, days)
            sl = slice(start, start + len(part))
            for c, m in keys:
                proc = decision_processor(self.processor, m)
                d, st, q, p = ev_decide(samples[c], fruits, days, part["tau_day"].to_numpy(), proc, self.processor)
                res[(c, m)][0][sl], res[(c, m)][1][sl], res[(c, m)][2][sl], res[(c, m)][3][sl] = d, st, q, p
        return {k: DecisionPrediction(*v) for k, v in res.items()}

    def tune(
        self, tables, spreads: Sequence[float] = SPREADS, margins: Sequence[float] = MARGINS
    ) -> pd.DataFrame:
        from pytorch_agro.evaluate import _true_fruits, score_issues, summarize

        issues = tables.issues[tables.issues["split"] == "val"].reset_index(drop=True)
        preds = self.predict_grid(tables, issues, spreads, margins)
        rows = []
        for (c, m), p in preds.items():
            s = summarize(score_issues(issues, p, tables.curves, _true_fruits(tables), self.processor)).iloc[0]
            rows.append({"spread": c, "margin": m, **{k: s[k] for k in ("regret_mean", "violation_rate",
                         "p10_p90_coverage", "p10_p90_width", "flag_recall")}})  # fmt: skip
        grid = pd.DataFrame(rows)
        best = grid.loc[grid["regret_mean"].idxmin()]
        self.spread_, self.margin_ = float(best["spread"]), float(best["margin"])
        # Intervals are calibrated separately: the spread whose P10-P90 coverage is closest to 80%.
        # Coverage doesn't depend on the margin (intervals use the real limits).
        cov = grid.groupby("spread")["p10_p90_coverage"].mean()
        self.interval_spread_ = float((cov - self.target_coverage).abs().idxmin())
        self.val_predictions_ = self._merge(
            preds[(self.spread_, self.margin_)], preds[(self.interval_spread_, self.margin_)]
        )
        self.tuning_ = grid
        self.log(
            f"tuned on val: decision spread {self.spread_}, ratio margin {self.margin_}; "
            f"interval spread {self.interval_spread_} (coverage {cov[self.interval_spread_]:.2f})"
        )
        return grid

    @staticmethod
    def _merge(decision: DecisionPrediction, intervals: DecisionPrediction) -> DecisionPrediction:
        """Day and status from the decision setting; dates and P(no feasible) from the interval setting."""
        return DecisionPrediction(decision.day, decision.status, intervals.date_quantiles, intervals.p_no_feasible)

    def fit(self, tables) -> EVForecaster:
        if hasattr(self.sampler, "fit"):
            self.sampler.fit(tables)
        return self

    def predict(self, tables, issues: pd.DataFrame) -> DecisionPrediction:
        c_dec, m = self.spread_, getattr(self, "margin_", 0.0)
        c_int = getattr(self, "interval_spread_", c_dec)
        preds = self.predict_grid(tables, issues, sorted({c_dec, c_int}), [m])
        return self._merge(preds[(c_dec, m)], preds[(c_int, m)])
