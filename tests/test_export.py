"""Pickle-free model export (weights + JSON)."""

from __future__ import annotations

import json

import numpy as np
import torch

from pytorch_agro.config import ModelConfig
from pytorch_agro.export import b3_from_dict, b3_to_dict, export_model, load_model
from pytorch_agro.models.curve_baseline import CurveBaseline
from pytorch_agro.train import MaturationNetForecaster


def test_b3_json_round_trip(tables):
    b3 = CurveBaseline().fit(tables)
    again = b3_from_dict(json.loads(json.dumps(b3_to_dict(b3))))
    issues = tables.issues[tables.issues["split"] == "val"].head(10)
    a, b = b3.predict(tables, issues), again.predict(tables, issues)
    for k in a.curves:
        np.testing.assert_allclose(a.curves[k], b.curves[k], rtol=1e-6, atol=1e-6)


def test_hybrid_export_round_trip(tables, processor, tmp_path):
    cfg = ModelConfig(hidden=16, decoder_hidden=32, dropout=0.0, max_epochs=1, eval_every=1, batch_size=16)
    f = MaturationNetForecaster(cfg, processor, kind="hybrid", log=lambda _: None, val_max_plot_seasons=10).fit(tables)
    out = export_model(f, tmp_path / "m", decision={"expected_value": {"decision_spread": 0.5}})
    assert sorted(p.name for p in out.iterdir()) == [
        "b3.json", "decision.json", "model_config.json", "normalizer.json", "weights.pt",
    ]  # fmt: skip
    torch.load(out / "weights.pt", weights_only=True)  # tensors only: no pickle
    g = load_model(out, processor, log=lambda _: None)
    assert g.kind == "hybrid" and g.val_margin_ == f.val_margin_
    assert g.decision_settings["expected_value"]["decision_spread"] == 0.5
    issues = tables.issues[tables.issues["split"] == "val"].head(12)
    a, b = f.predict(tables, issues), MaturationNetForecaster.load(out, processor).predict(tables, issues)
    for k in a.curves:
        np.testing.assert_allclose(a.curves[k], b.curves[k], rtol=1e-5, atol=1e-5)
