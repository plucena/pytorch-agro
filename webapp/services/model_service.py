"""Loads the data and hybrid_v1 once per process and makes forecasts (plans/WEBAPP.md §6).

Model inputs always go through pytorch_agro (`SyntheticTables.item`), so a forecast never sees data
dated after its issue date. Only plot-seasons in the app's splits (test, test_ood) are accepted.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings

from pytorch_agro.config import load_data_config, load_processor_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.decision.rule import CURVE_KEYS, decide, objective_values
from pytorch_agro.evaluate import decision_processor
from pytorch_agro.train import MaturationNetForecaster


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
        self._predict_lock = threading.Lock()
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

    def tau_range(self, ps_id: str) -> tuple[int, int]:
        """Allowed issue days: from bloom confirmation to the last day that leaves a booking window."""
        return self.bloom_confirm[ps_id], self.processor.season_end_days - self.processor.booking_lead_days

    def forecast(self, ps_id: str, tau_day: int) -> Forecast:
        if ps_id not in self.in_scope:
            raise OutOfScope(f"{ps_id} is not in the app's test splits")
        lo, hi = self.tau_range(ps_id)
        if not lo <= tau_day <= hi:
            raise OutOfScope(f"forecast day {tau_day} is outside {lo}–{hi} days since bloom")
        issues = pd.DataFrame({"ps_id": [ps_id], "tau_day": [int(tau_day)]})
        with self._predict_lock:  # one forward pass at a time per process
            pred = self.model.predict(self.tables, issues)
        curves = {k: pred.curves[k][0].astype(float) for k in CURVE_KEYS}
        proc = decision_processor(self.processor, self.margin)
        dec = decide({k: v[None, :] for k, v in curves.items()}, pred.fruits_per_ha, pred.days, np.array([tau_day]), proc)
        J = objective_values({k: v[None, :] for k, v in curves.items()}, pred.fruits_per_ha, self.processor)[0]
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
            window_start=int(tau_day) + self.processor.booking_lead_days,
            day=int(dec.day[0]),
            status=str(dec.status[0]),
            value=float(dec.value[0]),
            margin=self.margin,
            processor=self.processor.model_dump(),
        )
