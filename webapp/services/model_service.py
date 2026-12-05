"""Loads the data and hybrid_v1 once per process and makes forecasts (plans/WEBAPP.md §6).

Model inputs always go through pytorch_agro (`SyntheticTables.item`), so a forecast never sees data
dated after its issue date. Only plot-seasons in the app's splits (test, test_ood) are accepted.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings

from pytorch_agro.config import ProcessorConfig, load_data_config, load_processor_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.decision.oracle import oracle_for_issues
from pytorch_agro.decision.rule import CURVE_KEYS, FEASIBLE, decide, objective_values
from pytorch_agro.evaluate import decision_processor, score_issues
from pytorch_agro.models.base import CurvePrediction
from pytorch_agro.train import MaturationNetForecaster
from pytorch_agro.uncertainty import DecisionPrediction, HybridSampler, ev_decide

CURVE_CACHE_SIZE = 512
SAMPLE_CACHE_SIZE = 64
BAND_KEYS = CURVE_KEYS + ("ratio", "juice_kg_ha")


@dataclass
class EVInfo:
    """Expected-value decision details (milestone 8b settings from models/hybrid_v1/decision.json)."""

    decision_spread: float
    ratio_margin: float
    interval_spread: float
    n_samples: int
    date_quantiles: tuple[float, float, float]  # P10, P50, P90 of the true best day (real limits)
    p_no_feasible: float
    expected_value: np.ndarray  # (D,) mean over decision samples of J if the day meets the decision limits
    p_feasible: np.ndarray  # (D,) share of interval samples meeting the real limits on each day
    bands: dict[str, tuple[np.ndarray, np.ndarray]]  # key -> (P10, P90) per day, from the interval samples


class OutOfScope(LookupError):
    """The plot-season isn't in the app's test splits, or the issue day is outside the allowed range."""


@dataclass
class Forecast:
    ps_id: str
    tau_day: int
    issue_date: pd.Timestamp
    bloom_date: pd.Timestamp
    days: np.ndarray  # days since bloom of the curve columns
    curves: dict[str, np.ndarray]  # weight_g, juice_frac, brix, acid, retention
    ratio: np.ndarray
    juice_kg_ha: np.ndarray  # J(d) per hectare under the processor objective
    fruits_per_ha: float
    window_start: int
    day: int
    status: str
    value: float  # J on the recommended day
    margin: float
    processor: dict
    mode: str = "fixed"  # "fixed" (safety margin) or "ev" (expected value over curve samples)
    ev: EVInfo | None = None

    def date_of(self, day: float) -> pd.Timestamp:
        return self.bloom_date + pd.Timedelta(days=int(round(day)))

    @property
    def recommended_date(self) -> pd.Timestamp:
        return self.bloom_date + pd.Timedelta(days=int(self.day))

    @property
    def days_ahead(self) -> int:
        return int(self.day - self.tau_day)

    def at(self, series: np.ndarray, day: int) -> float:
        """Value of a daily series (aligned with `days`) on a given day since bloom."""
        return float(series[int(day) - int(self.days[0])])


@dataclass
class Truth:
    """What actually happened in the simulator: synthetic data only."""

    days: np.ndarray
    curves: dict[str, np.ndarray]
    ratio: np.ndarray
    juice_kg_ha: np.ndarray  # true J(d) under the chosen processor settings
    t_star_day: int  # the oracle's best day from this issue date, with the chosen limits
    status: str  # oracle status: feasible / no_feasible_date
    j_star: float
    pick_value: float  # what the recommended day is worth (0 if it breaks a true limit and infeasible_value is 0)
    pick_true_j: float  # true J on the recommended day, before any penalty
    regret: float | None  # share of the oracle's juice lost; None when no feasible day exists
    violates: bool  # the recommended day breaks a true quality limit
    abs_day_error: float | None


class ModelService:
    _instance: ModelService | None = None
    _lock = threading.Lock()

    def __init__(self, data_dir: Path, model_dir: Path, processor_config: Path, data_config: Path):
        t0 = time.time()
        self.data_dir, self.model_dir = Path(data_dir), Path(model_dir)
        self.processor = load_processor_config(processor_config)
        self.tables = SyntheticTables(self.data_dir, load_data_config(data_config), self.processor, load_curves=True)
        self.model = MaturationNetForecaster.load(self.model_dir, self.processor, log=lambda _: None)
        self.margin = float(self.model.val_margin_ or 0.0)
        p = self.tables.plots
        self.in_scope = set(p.loc[p["split"].isin(settings.APP_SPLITS), "ps_id"])
        self.bloom_confirm = {
            ps: int((a - b).days) for ps, a, b in zip(p["ps_id"], p["bloom_available_from"], p["bloom_date"])
        }
        self.true_fruits = pd.read_parquet(self.data_dir / "truth.parquet", columns=["ps_id", "fruits_per_ha"]).set_index(
            "ps_id"
        )["fruits_per_ha"]
        self._predict_lock = threading.Lock()
        self._curves: OrderedDict[tuple[str, int], CurvePrediction] = OrderedDict()
        self._samples: OrderedDict[tuple[str, int], tuple[dict, np.ndarray]] = OrderedDict()
        self.ev_settings = (getattr(self.model, "decision_settings", None) or {}).get("expected_value")
        self.sampler = HybridSampler(self.model, device="cpu") if self.ev_settings else None
        self.network_calls = 0  # how many times the network actually ran (changing limits must not add any)
        self.load_seconds = time.time() - t0

    # ------------------------------------------------------------------ singleton

    @classmethod
    def get(cls) -> ModelService:
        key = (settings.DATA_DIR, settings.MODEL_DIR)
        with cls._lock:
            inst = cls._instance
            if inst is None or (inst.data_dir, inst.model_dir) != key:
                cls._instance = cls(settings.DATA_DIR, settings.MODEL_DIR, settings.PROCESSOR_CONFIG,
                                    settings.DATA_CONFIG)  # fmt: skip
            return cls._instance

    @classmethod
    def loaded(cls) -> bool:
        return cls._instance is not None

    # ------------------------------------------------------------------ forecasts

    def tau_range(self, ps_id: str, processor: ProcessorConfig | None = None) -> tuple[int, int]:
        """Allowed issue days: from bloom confirmation to the last day that leaves a booking window."""
        p = processor or self.processor
        return self.bloom_confirm[ps_id], p.season_end_days - p.booking_lead_days

    def predicted_curves(self, ps_id: str, tau_day: int) -> CurvePrediction:
        """The network's curves for one issue date, cached: changing processor limits never re-runs it."""
        key = (ps_id, int(tau_day))
        with self._predict_lock:  # one forward pass at a time per process
            if key in self._curves:
                self._curves.move_to_end(key)
                return self._curves[key]
            pred = self.model.predict(self.tables, pd.DataFrame({"ps_id": [ps_id], "tau_day": [int(tau_day)]}))
            self.network_calls += 1
            self._curves[key] = pred
            if len(self._curves) > CURVE_CACHE_SIZE:
                self._curves.popitem(last=False)
            return pred

    def forecast(self, ps_id: str, tau_day: int, processor: ProcessorConfig | None = None) -> Forecast:
        """Recommendation under `processor` (default: configs/processor.yaml), with the model's safety margin."""
        processor = processor or self.processor
        if ps_id not in self.in_scope:
            raise OutOfScope(f"{ps_id} is not in the app's test splits")
        lo, hi = self.tau_range(ps_id, processor)
        if not lo <= tau_day <= hi:
            raise OutOfScope(f"forecast day {tau_day} is outside {lo}–{hi} days since bloom")
        pred = self.predicted_curves(ps_id, tau_day)
        curves = {k: pred.curves[k][0].astype(float) for k in CURVE_KEYS}
        proc = decision_processor(processor, self.margin)
        dec = decide({k: v[None, :] for k, v in curves.items()}, pred.fruits_per_ha, pred.days, np.array([tau_day]), proc)
        J = objective_values({k: v[None, :] for k, v in curves.items()}, pred.fruits_per_ha, processor)[0]
        bloom = pd.Timestamp(self.tables.bloom[self.tables.ps_row[ps_id]])
        return Forecast(
            ps_id=ps_id,
            tau_day=int(tau_day),
            issue_date=bloom + pd.Timedelta(days=int(tau_day)),
            bloom_date=bloom,
            days=pred.days,
            curves=curves,
            ratio=curves["brix"] / np.maximum(curves["acid"], 1e-6),
            juice_kg_ha=J,
            fruits_per_ha=float(pred.fruits_per_ha[0]),
            window_start=int(tau_day) + processor.booking_lead_days,
            day=int(dec.day[0]),
            status=str(dec.status[0]),
            value=float(dec.value[0]),
            margin=self.margin,
            processor=processor.model_dump(),
        )

    def curve_samples(self, ps_id: str, tau_day: int) -> tuple[dict, np.ndarray]:
        """Curve samples at the decision and interval spreads, cached per (plot-season, issue day).

        Same call as EVForecaster: one issue, spreads in sorted order, so the random draws are identical.
        """
        key = (ps_id, int(tau_day))
        spreads = sorted({float(self.ev_settings["decision_spread"]), float(self.ev_settings["interval_spread"])})
        with self._predict_lock:
            if key in self._samples:
                self._samples.move_to_end(key)
                return self._samples[key]
            issues = pd.DataFrame({"ps_id": [ps_id], "tau_day": [int(tau_day)]})
            out, fruits = self.sampler.sample(self.tables, issues, spreads, self.tables.curves.days)
            self.network_calls += 1
            self._samples[key] = (out, fruits)
            if len(self._samples) > SAMPLE_CACHE_SIZE:
                self._samples.popitem(last=False)
            return out, fruits

    def forecast_ev(self, ps_id: str, tau_day: int, processor: ProcessorConfig | None = None) -> Forecast:
        """Expected-value decision with date intervals (milestone 8b), on top of the point forecast."""
        if not self.ev_settings:
            raise OutOfScope("this model has no expected-value settings in decision.json")
        processor = processor or self.processor
        f = self.forecast(ps_id, tau_day, processor)  # validates scope and range; point curves for the charts
        cfg = self.ev_settings
        c_dec, c_int, m = float(cfg["decision_spread"]), float(cfg["interval_spread"]), float(cfg["ratio_margin"])
        samples, fruits = self.curve_samples(ps_id, tau_day)
        tau = np.array([int(tau_day)])
        dec_proc = decision_processor(processor, m)
        day, status, _, _ = ev_decide(samples[c_dec], fruits, f.days, tau, dec_proc, processor)
        _, _, q, p_nf = ev_decide(samples[c_int], fruits, f.days, tau, dec_proc, processor)

        def J(sample):
            return objective_values(sample, np.broadcast_to(fruits, sample["brix"].shape[:2]), processor)[:, 0, :]

        from pytorch_agro.decision.rule import constraint_violation

        J_dec, J_int = J(samples[c_dec]), J(samples[c_int])
        viol_dec = constraint_violation(samples[c_dec], dec_proc)[:, 0, :]
        expected = np.where(viol_dec <= 0, J_dec, processor.infeasible_value * J_dec).mean(axis=0)
        p_feasible = (constraint_violation(samples[c_int], processor)[:, 0, :] <= 0).mean(axis=0)
        series = {k: samples[c_int][k][:, 0, :] for k in CURVE_KEYS}
        series["ratio"] = series["brix"] / np.maximum(series["acid"], 1e-6)
        series["juice_kg_ha"] = J_int
        bands = {k: (np.percentile(v, 10, axis=0), np.percentile(v, 90, axis=0)) for k, v in series.items()}

        f.mode = "ev"
        f.margin = m
        f.day, f.status = int(day[0]), str(status[0])
        f.value = float(expected[int(day[0]) - int(f.days[0])])
        f.ev = EVInfo(
            decision_spread=c_dec, ratio_margin=m, interval_spread=c_int, n_samples=int(samples[c_dec]["brix"].shape[0]),
            date_quantiles=tuple(float(x) for x in q[0]), p_no_feasible=float(p_nf[0]), expected_value=expected,
            p_feasible=p_feasible, bands=bands,
        )  # fmt: skip
        return f

    def truth(self, f: Forecast) -> Truth:
        """The simulator's truth for a forecast, scored exactly like `agro backtest`.

        The oracle is recomputed with the forecast's processor settings, so custom limits are compared
        like for like. Synthetic data only.
        """
        processor = ProcessorConfig.model_validate(f.processor)
        issues = pd.DataFrame({"ps_id": [f.ps_id], "tau_day": [f.tau_day]})
        issues = oracle_for_issues(self.tables.curves, self.true_fruits, issues, processor)
        if f.mode == "ev":  # scored like the expected-value backtest: the decision is final, no extra margin
            q = np.array([f.ev.date_quantiles])
            pred = DecisionPrediction(np.array([f.day]), np.array([f.status]), q, np.array([f.ev.p_no_feasible]))
            row = score_issues(issues, pred, self.tables.curves, self.true_fruits, processor).iloc[0]
        else:
            pred = self.predicted_curves(f.ps_id, f.tau_day)
            row = score_issues(issues, pred, self.tables.curves, self.true_fruits, processor, margin=self.margin).iloc[0]
        rows = self.tables.curves.rows([f.ps_id])
        true = {k: v[0].astype(float) for k, v in self.tables.curves.curves_for(rows).items()}
        J = objective_values({k: v[None, :] for k, v in true.items()}, np.array([self.true_fruits[f.ps_id]]), processor)[0]
        feasible = row["oracle_status"] == FEASIBLE
        return Truth(
            days=self.tables.curves.days,
            curves=true,
            ratio=true["brix"] / np.maximum(true["acid"], 1e-6),
            juice_kg_ha=J,
            t_star_day=int(row["t_star_day"]),
            status=str(row["oracle_status"]),
            j_star=float(row["j_star"]),
            pick_value=float(row["realized_value"]),
            pick_true_j=float(row["j_true_at_pick"]),
            regret=float(row["regret"]) if feasible else None,
            violates=bool(row["violates_limits"]),
            abs_day_error=float(row["abs_day_error"]) if feasible else None,
        )
