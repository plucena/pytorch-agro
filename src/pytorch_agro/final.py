"""Final test report (ARCH.md §8, milestone 9).

Methods are fitted on the train split; every setting (safety margins, expected-value spreads) comes
from `configs/final.yaml`, where it was recorded from val. The test splits are scored once: the
runner writes a marker file and refuses to run again over a finished report unless forced.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from pytorch_agro.config import DataConfig, ProcessorConfig
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.evaluate import backtest, summarize

METRICS = ("issues", "oracle_feasible", "regret_mean", "regret_p90", "violation_rate", "flag_recall",
           "flag_precision", "date_mae", "hit_14", "p10_p90_coverage", "p10_p90_width")  # fmt: skip
MARKER = "SCORED_ONCE.json"


def load_plan(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _build(name: str, spec: dict, ref: SyntheticTables, processor: ProcessorConfig, log):
    """Return (method, margin). Fitting uses the reference train split only."""
    from pytorch_agro.models.baselines import CalendarBaseline, GbmBaseline, GddBaseline
    from pytorch_agro.models.curve_baseline import CurveBaseline
    from pytorch_agro.train import MaturationNetForecaster
    from pytorch_agro.uncertainty import B3Sampler, EVForecaster, HybridSampler

    kind = spec["kind"]
    if kind == "baseline":
        cls = {"b0_calendar": CalendarBaseline, "b1_gdd": GddBaseline, "b2_gbm": GbmBaseline, "b3_curves": CurveBaseline}
        return cls[name]().fit(ref), float(spec["margin"])
    if kind == "hybrid":
        return MaturationNetForecaster.load(Path(spec["checkpoint"]), processor, log=log), float(spec["margin"])
    if kind in ("hybrid_ev", "b3_ev"):
        if kind == "hybrid_ev":
            sampler = HybridSampler(MaturationNetForecaster.load(Path(spec["checkpoint"]), processor, log=log),
                                    device=spec.get("device", "cpu"))  # fmt: skip
        else:
            sampler = B3Sampler(CurveBaseline().fit(ref))
        ev = EVForecaster(sampler, processor, log=log)
        ev.spread_, ev.margin_ = float(spec["decision_spread"]), float(spec["ratio_margin"])
        if spec.get("interval_spread") is None:  # calibrate on VAL, never on test
            log(f"[{name}] calibrating the interval spread on val")
            grid = ev.tune(ref, margins=(ev.margin_,))
            cov = grid.groupby("spread")["p10_p90_coverage"].mean()
            ev.interval_spread_ = float((cov - ev.target_coverage).abs().idxmin())
            ev.spread_, ev.margin_ = float(spec["decision_spread"]), float(spec["ratio_margin"])  # keep frozen decision
            spec["interval_spread"] = ev.interval_spread_
            log(f"[{name}] interval spread {ev.interval_spread_} (val coverage {cov[ev.interval_spread_]:.3f})")
        else:
            ev.interval_spread_ = float(spec["interval_spread"])
        ev.name = name
        return ev, 0.0
    raise ValueError(f"unknown method kind {kind!r}")


def _rows(scored: pd.DataFrame, method: str, variant: str, split: str) -> list[dict]:
    out = []
    groups = [("all", scored)] + [(f"cohort {c}", g) for c, g in scored.groupby("cohort", sort=True)]
    for scope, g in groups:
        s = summarize(g).iloc[0]
        out.append({"method": method, "variant": variant, "split": split, "scope": scope,
                    **{m: s.get(m, float("nan")) for m in METRICS}})  # fmt: skip
    return out


def run_final(
    plan: dict,
    processor: ProcessorConfig,
    data_cfg: DataConfig,
    out_dir: Path,
    force: bool = False,
    only: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    marker = out_dir / MARKER
    if marker.exists() and not force:
        raise RuntimeError(f"{marker} exists: the test splits were already scored. Use --force to override.")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(plan["data_root"])
    methods = {k: v for k, v in plan["methods"].items() if not only or k in only}

    ref = SyntheticTables(root / plan["reference"], data_cfg, processor)
    built = {}
    for name, spec in methods.items():
        t0 = time.time()
        built[name] = _build(name, dict(spec), ref, processor, log)
        log(f"[{name}] ready in {time.time() - t0:.0f} s")

    rows = []
    for variant in plan["variants"]:
        tables = ref if variant == plan["reference"] else SyntheticTables(root / variant, data_cfg, processor)
        for name, (method, margin) in built.items():
            allowed = methods[name]["variants"]
            if allowed != "all" and variant not in allowed:
                continue
            for split in plan["splits"]:
                t0 = time.time()
                scored = backtest(tables, method, split, processor, margin=margin)
                path = out_dir / variant / split / name
                path.mkdir(parents=True, exist_ok=True)
                scored.to_parquet(path / "per_issue.parquet", index=False)
                new = _rows(scored, name, variant, split)
                rows.extend(new)
                log(f"[{variant}/{split}] {name}: regret {new[0]['regret_mean']:.4f} ({time.time() - t0:.0f} s)")
                pd.DataFrame(rows).to_csv(out_dir / "final_results.csv", index=False)
        if tables is not ref:
            del tables

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "final_results.csv", index=False)
    settings = {k: {kk: vv for kk, vv in v.items()} for k, v in methods.items()}
    for name, (method, margin) in built.items():
        if hasattr(method, "interval_spread_"):
            settings[name]["interval_spread"] = method.interval_spread_
    marker.write_text(json.dumps({"scored_at": datetime.now(timezone.utc).isoformat(), "settings": settings},
                                 indent=2), encoding="utf-8")  # fmt: skip
    return results
