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

CURVE_CACHE_SIZE = 512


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

    def truth(self, f: Forecast) -> Truth:
        """The simulator's truth for a forecast, scored exactly like `agro backtest`.

        The oracle is recomputed with the forecast's processor settings, so custom limits are compared
        like for like. Synthetic data only.
        """
        processor = ProcessorConfig.model_validate(f.processor)
        issues = pd.DataFrame({"ps_id": [f.ps_id], "tau_day": [f.tau_day]})
        issues = oracle_for_issues(self.tables.curves, self.true_fruits, issues, processor)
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
