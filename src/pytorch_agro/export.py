"""Export a trained model to a small, pickle-free folder, and load it back.

A training checkpoint (`runs/train/<name>/model.pt`) is a pickle with Python objects in it, so loading
it can run code. An export keeps only what is needed to run the model:

    weights.pt          network weights and biases (tensors only; loads with weights_only=True)
    model_config.json   architecture and training settings
    normalizer.json     train-only scalers and category vocabularies
    b3.json             the fitted B3 the hybrid corrects (hybrid only)
    decision.json       decision settings tuned on val, and provenance
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from pytorch_agro.config import ModelConfig, ProcessorConfig
from pytorch_agro.data.normalize import Normalizer
from pytorch_agro.models.curve_baseline import CurveBaseline, VarietyCurves

FORMAT_VERSION = 1


# ---------------------------------------------------------------------- B3 <-> JSON


def b3_to_dict(b3: CurveBaseline) -> dict:
    return {
        "variety_curves": {
            v: {"weight": vc.w.tolist(), "juice": vc.j.tolist(), "brix": vc.b.tolist(), "acid": vc.a.tolist(),
                "retention": vc.r.tolist()}  # fmt: skip
            for v, vc in b3.curves_.items()
        },
        "measurement_sd": dict(b3.sigma_),
        "prior": {
            "ridge_coef": b3.ridge_.coef_.tolist(),
            "ridge_intercept": b3.ridge_.intercept_.tolist(),
            "feature_mean": b3.x_mean_.tolist(),
            "feature_std": b3.x_std_.tolist(),
            "rootstocks": list(b3.rootstocks_),
            "prior_sd": b3.prior_sd_.tolist(),
        },
        "default_crop_load": {k: float(v) for k, v in b3.default_load_.items()},
        "ridge_alpha": b3.ridge_alpha,
    }


def b3_from_dict(d: dict) -> CurveBaseline:
    b3 = CurveBaseline(ridge_alpha=d["ridge_alpha"])
    b3.curves_ = {
        v: VarietyCurves(*(np.asarray(c[k], dtype=float) for k in ("weight", "juice", "brix", "acid", "retention")))
        for v, c in d["variety_curves"].items()
    }
    b3.sigma_ = {k: float(v) for k, v in d["measurement_sd"].items()}
    p = d["prior"]
    ridge = Ridge(alpha=d["ridge_alpha"])
    ridge.coef_ = np.asarray(p["ridge_coef"], dtype=float)
    ridge.intercept_ = np.asarray(p["ridge_intercept"], dtype=float)
    ridge.n_features_in_ = ridge.coef_.shape[1]
    b3.ridge_ = ridge
    b3.x_mean_ = np.asarray(p["feature_mean"], dtype=float)
    b3.x_std_ = np.asarray(p["feature_std"], dtype=float)
    b3.rootstocks_ = list(p["rootstocks"])
    b3.prior_sd_ = np.asarray(p["prior_sd"], dtype=float)
    b3.default_load_ = dict(d["default_crop_load"])
    return b3


# ---------------------------------------------------------------------- export / load


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def export_model(forecaster, out_dir: Path, decision: dict | None = None, provenance: dict | None = None) -> Path:
    """Write the pickle-free export of a trained MaturationNetForecaster."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in forecaster.model.state_dict().items()}
    torch.save(state, out / "weights.pt")
    cfg = forecaster.cfg.model_dump(mode="json")
    cfg["device"] = "cpu"  # a portable default; override at load time
    _write_json(out / "model_config.json", {"format_version": FORMAT_VERSION, "kind": forecaster.kind,
                                            "season_days": forecaster.season_days, "model": cfg})  # fmt: skip
    n = forecaster.normalizer
    _write_json(out / "normalizer.json", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in n.__dict__.items()})
    if forecaster.kind == "hybrid":
        _write_json(out / "b3.json", b3_to_dict(forecaster.b3))
    _write_json(out / "decision.json", {
        "safety_margin": forecaster.val_margin_,
        "default_fruits_per_ha": forecaster.default_fruits_,
        **(decision or {}),
        "provenance": {"best_val_regret": forecaster.best_val_regret_, **(provenance or {})},
    })  # fmt: skip
    return out


def load_model(model_dir: Path, processor: ProcessorConfig, device: str = "cpu", log=print):
    """Load an export folder into a MaturationNetForecaster, without unpickling anything."""
    from pytorch_agro.train import MaturationNetForecaster

    d = Path(model_dir)
    meta = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported export format {meta.get('format_version')}")
    cfg = ModelConfig.model_validate({**meta["model"], "device": device})
    f = MaturationNetForecaster(cfg, processor, log=log, kind=meta["kind"])
    raw = json.loads((d / "normalizer.json").read_text(encoding="utf-8"))
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items() if k.endswith(("_mean", "_std"))}
    f.normalizer = Normalizer(**arrays, vocab=raw["vocab"], fitted_on=raw["fitted_on"])
    f.season_days = int(meta["season_days"])
    if meta["kind"] == "hybrid":
        f.b3 = b3_from_dict(json.loads((d / "b3.json").read_text(encoding="utf-8")))
    decision = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    f.default_fruits_ = float(decision["default_fruits_per_ha"])
    f.val_margin_ = float(decision["safety_margin"])
    f.best_val_regret_ = decision["provenance"].get("best_val_regret")
    f.decision_settings = decision
    f.model = f._new_model()
    f.model.load_state_dict(torch.load(d / "weights.pt", map_location="cpu", weights_only=True))
    f.fitted_ = True
    return f
