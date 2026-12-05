"""Command line: agro synth | agro train | agro backtest | agro predict."""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd
import yaml
from pathlib import Path

from pytorch_agro.config import load_data_config, load_processor_config, load_synth_config, synth_variants


def _synth(args: argparse.Namespace) -> int:
    from pytorch_agro.synth.generate import generate

    variants = synth_variants(args.config) if args.variant == "all" else [args.variant]
    overrides = {"n_farms": args.n_farms} if args.n_farms else None
    processor = load_processor_config(args.processor)
    data_cfg = load_data_config(args.data_config)
    for variant in variants:
        cfg = load_synth_config(args.config, variant=variant, overrides=overrides)
        out = generate(cfg, processor, data_cfg, Path(args.out), sanity_plots=args.plots)
        print(f"[{variant}] wrote {out}")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from pytorch_agro.data.dataset import SyntheticTables, fit_normalizer

    root = Path(args.data)
    tables = SyntheticTables(root, load_data_config(args.data_config), load_processor_config(args.processor))
    tables.issues.to_parquet(root / "issues.parquet", index=False)
    norm = fit_normalizer(tables, split="train")
    norm.save(root / "normalizer.json")

    issues = tables.issues.dropna(subset=["split"])
    summary = issues.groupby("split").agg(
        plot_seasons=("ps_id", "nunique"),
        issues=("ps_id", "size"),
        feasible=("oracle_status", lambda s: (s == "feasible").mean()),
        median_lead_days=("lead_days", "median"),
    )
    print(summary.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"normalizer fitted on {norm.fitted_on}")
    print(f"wrote {root / 'issues.parquet'} and {root / 'normalizer.json'}")
    return 0


BASELINES = ("b0_calendar", "b1_gdd", "b2_gbm", "b3_curves")


def _cpu(forecaster):
    """Run a loaded network on CPU (sampling many curves; the GPU may be busy training)."""
    forecaster.cfg = forecaster.cfg.model_copy(update={"device": "cpu"})
    return forecaster


def _make_method(name: str):
    from pytorch_agro.models.baselines import CalendarBaseline, GbmBaseline, GddBaseline
    from pytorch_agro.models.curve_baseline import CurveBaseline
    from pytorch_agro.models.reference import OracleCurves, ShiftedOracle

    baselines = {"b0_calendar": CalendarBaseline, "b1_gdd": GddBaseline, "b2_gbm": GbmBaseline, "b3_curves": CurveBaseline}
    if name in baselines:
        return baselines[name]()
    if name.startswith(("maturation_net:", "hybrid_net:")):
        from pytorch_agro.train import MaturationNetForecaster

        return MaturationNetForecaster.load(Path(name.split(":", 1)[1]), load_processor_config("configs/processor.yaml"))
    if name == "b3_curves_ev" or name.startswith("hybrid_ev:"):
        from pytorch_agro.uncertainty import B3Sampler, EVForecaster, HybridSampler

        processor = load_processor_config("configs/processor.yaml")
        if name == "b3_curves_ev":
            return EVForecaster(B3Sampler(CurveBaseline()), processor)
        return EVForecaster(HybridSampler(_cpu(_make_method("hybrid_net:" + name.split(":", 1)[1]))), processor)
    if name == "oracle_curves":
        return OracleCurves()
    if name.startswith("oracle_shift_"):
        return ShiftedOracle(int(name.removeprefix("oracle_shift_")))
    raise SystemExit(f"unknown method {name!r}; available: {', '.join(BASELINES)}, b3_curves_ev, maturation_net:<checkpoint>, hybrid_net:<checkpoint>, hybrid_ev:<checkpoint>, oracle_curves, oracle_shift_<days>")


def _backtest(args: argparse.Namespace) -> int:
    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.evaluate import backtest, predict_split, summarize, tune_margin, write_report

    if args.split in ("test", "test_ood") and not args.final:
        raise SystemExit("the test splits are scored once, for the final report: pass --final to confirm")
    processor = load_processor_config(args.processor)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    method = _make_method(args.method)
    if args.uncertainty:
        return _backtest_ev(args, tables, method, processor)
    if hasattr(method, "fit"):
        t0 = time.time()
        method.fit(tables)
        print(f"fitted {method.name} on train in {time.time() - t0:.0f} s")
    t0 = time.time()
    margin, margin_table = 0.0, None
    if args.tune_margin:
        val_issues, val_pred = predict_split(tables, method, "val")
        margin, margin_table = tune_margin(tables, val_issues, val_pred, processor)
        print(f"safety margin tuned on val: {margin}")
        prediction = val_pred if args.split == "val" else None
    else:
        prediction = None
    scored = backtest(tables, method, args.split, processor, margin=margin, prediction=prediction)
    print(f"scored {len(scored)} issue dates in {time.time() - t0:.0f} s")
    data_name = "/".join(Path(args.data).parts[-2:])
    name = method.name + ("_tuned" if args.tune_margin else "")
    out = Path(args.out) / data_name / args.split / name
    meta = {
        "data": str(args.data),
        "uses_truth": getattr(method, "uses_truth", False),
        "safety_margin": margin,
        **processor.model_dump(),
    }
    report = write_report(out, name, args.split, scored, meta)
    if margin_table is not None:
        margin_table.to_csv(out / "margin_tuning_val.csv", index=False)
    print(summarize(scored).T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {report}")
    return 0


def _backtest_ev(args: argparse.Namespace, tables, method, processor) -> int:
    """Expected-value decision with curve samples; spread and ratio margin tuned on val."""
    from pytorch_agro.evaluate import backtest, summarize, write_report
    from pytorch_agro.models.curve_baseline import CurveBaseline
    from pytorch_agro.train import MaturationNetForecaster
    from pytorch_agro.uncertainty import B3Sampler, EVForecaster, HybridSampler, NetSampler

    t0 = time.time()
    if isinstance(method, CurveBaseline):
        sampler = B3Sampler(method.fit(tables))
    elif isinstance(method, MaturationNetForecaster) and method.kind == "hybrid":
        sampler = HybridSampler(_cpu(method))
    elif isinstance(method, MaturationNetForecaster):
        members = [method] + [MaturationNetForecaster.load(Path(p), processor) for p in args.ensemble]
        sampler = NetSampler(members, name=f"maturation_net_ev{len(members)}")
    else:
        raise SystemExit("--uncertainty supports b3_curves, maturation_net:<checkpoint> and hybrid_net:<checkpoint>")
    ev = EVForecaster(sampler, processor)
    grid = ev.tune(tables)
    print(f"fitted and tuned in {time.time() - t0:.0f} s")
    pred = ev.val_predictions_ if args.split == "val" else None
    scored = backtest(tables, ev, args.split, processor, prediction=pred)
    data_name = "/".join(Path(args.data).parts[-2:])
    out = Path(args.out) / data_name / args.split / ev.name
    meta = {"data": str(args.data), "decision_spread": ev.spread_, "ratio_margin": ev.margin_,
            "interval_spread": ev.interval_spread_, **processor.model_dump()}  # fmt: skip
    report = write_report(out, ev.name, args.split, scored, meta)
    grid.to_csv(out / "tuning_val.csv", index=False)
    print(summarize(scored).T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {report}")
    return 0


def _sensitivity(args: argparse.Namespace) -> int:
    import json

    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.sensitivity import run_retention_sensitivity, write_sensitivity_report

    processor = load_processor_config(args.processor)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    factors = [float(x) for x in args.factors.split(",")]
    summary, per_issue = run_retention_sensitivity(tables, processor, factors)
    reference = None
    if args.reference_report:
        meta = json.loads(Path(args.reference_report).read_text(encoding="utf-8"))
        reference = {"regret": meta["overall"]["regret_mean"], "margin": meta.get("safety_margin"),
                     "rmse_retention": meta["overall"]["rmse_retention"]}  # fmt: skip
    out = Path(args.out) / "/".join(Path(args.data).parts[-2:])
    report = write_sensitivity_report(out, summary, reference, str(args.data))
    per_issue.to_parquet(out / "per_issue_days.parquet", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {report}")
    return 0


def _export(args: argparse.Namespace) -> int:
    import json
    import subprocess

    from pytorch_agro.export import export_model
    from pytorch_agro.train import MaturationNetForecaster

    processor = load_processor_config(args.processor)
    f = MaturationNetForecaster.load(Path(args.checkpoint), processor)
    decision = json.loads(Path(args.decision).read_text(encoding="utf-8")) if args.decision else {}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    provenance = {"checkpoint": str(args.checkpoint), "git_commit": commit or None,
                  "training_data": f.normalizer.fitted_on, "processor": processor.model_dump()}  # fmt: skip
    out = export_model(f, Path(args.out), decision, provenance)
    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size / 1024:8.1f} KB  {p}")
    return 0


def _final(args: argparse.Namespace) -> int:
    from pytorch_agro.final import load_plan, run_final

    plan = load_plan(args.config)
    only = args.only.split(",") if args.only else None
    results = run_final(plan, load_processor_config(args.processor), load_data_config(args.data_config),
                        Path(args.out), force=args.force, only=only)  # fmt: skip
    overall = results[results["scope"] == "all"].pivot_table(
        index="method", columns=["variant", "split"], values="regret_mean"
    )
    print(overall.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {Path(args.out) / 'final_results.csv'}")
    return 0


def _stress(args: argparse.Namespace) -> int:
    from pytorch_agro.stress import run_stress, write_stress_report

    if args.split in ("test", "test_ood") and not args.final:
        raise SystemExit("the test splits are scored once, for the final report: pass --final to confirm")
    root = Path(args.data_root)
    found = {p.parent.name: p.parent for p in sorted(root.glob("*/issues.parquet"))}
    variants = args.variants.split(",") if args.variants else sorted(found)
    missing = [v for v in variants if v not in found]
    if missing or "reference" not in variants:
        raise SystemExit(f"need prepared datasets under {root} for: reference, {', '.join(missing)}")
    methods = {m: (lambda m=m: _make_method(m)) for m in args.methods.split(",")}
    processor = load_processor_config(args.processor)
    results = run_stress({v: found[v] for v in variants}, methods, processor, load_data_config(args.data_config), args.split)
    report = write_stress_report(Path(args.out) / root.name / args.split, results, args.split)
    print(f"wrote {report}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from pytorch_agro.config import load_model_config
    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.train import MaturationNetForecaster, history_frame

    processor = load_processor_config(args.processor)
    overrides = {"device": args.device} if args.device else {}
    if args.max_epochs:
        overrides["max_epochs"] = args.max_epochs
    if args.seed is not None:
        overrides["seed"] = args.seed
    for pair in args.set or []:
        key, _, value = pair.partition("=")
        overrides[key] = yaml.safe_load(value)
    cfg = load_model_config(args.config, overrides)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "train.log").open("w", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    forecaster = MaturationNetForecaster(
        cfg, processor, log=log, kind=args.kind, val_max_plot_seasons=None if args.full_val else 300
    ).fit(tables)
    forecaster.save(out / "model.pt")
    history_frame(forecaster).to_csv(out / "history.csv", index=False)
    log(f"best val regret {forecaster.best_val_regret_:.4f} (margin {forecaster.val_margin_}); saved {out / 'model.pt'}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.decision.rule import decide
    from pytorch_agro.evaluate import decision_processor
    from pytorch_agro.train import MaturationNetForecaster

    processor = load_processor_config(args.processor)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    forecaster = MaturationNetForecaster.load(Path(args.checkpoint), processor)
    issues = tables.issues[tables.issues["split"] == args.split].reset_index(drop=True)
    pred = forecaster.predict(tables, issues)
    margin = forecaster.val_margin_ or 0.0
    dec = decide(pred.curves, pred.fruits_per_ha, pred.days, issues["tau_day"].to_numpy(),
                 decision_processor(processor, margin))  # fmt: skip
    out = issues[["ps_id", "issue_idx", "tau_day", "issue_date"]].assign(
        recommended_day=dec.day,
        status=dec.status,
        recommended_date=lambda d: tables.plots.set_index("ps_id").loc[d["ps_id"], "bloom_date"].to_numpy()
        + pd.to_timedelta(dec.day, unit="D").to_numpy(),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} recommendations (safety margin {margin}) to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agro", description="Orange harvest-date recommendation")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="generate a synthetic dataset")
    s.add_argument("--config", default="configs/synth.yaml")
    s.add_argument("--processor", default="configs/processor.yaml")
    s.add_argument("--data-config", default="configs/data.yaml")
    s.add_argument("--variant", default="reference", help="variant name from synth.yaml, or 'all'")
    s.add_argument("--out", default="data/synthetic")
    s.add_argument("--n-farms", type=int, default=None, help="override n_farms (quick runs)")
    s.add_argument("--plots", action="store_true", help="write sanity plots (needs matplotlib)")
    s.set_defaults(func=_synth)

    pr = sub.add_parser("prepare", help="build the issue-date table with the oracle and fit the normalizer")
    pr.add_argument("--data", required=True, help="a generated dataset folder, e.g. data/synthetic/v0.2/reference")
    pr.add_argument("--processor", default="configs/processor.yaml")
    pr.add_argument("--data-config", default="configs/data.yaml")
    pr.set_defaults(func=_prepare)

    b = sub.add_parser("backtest", help="score a method on every issue date of a split")
    b.add_argument("--data", required=True)
    b.add_argument("--method", required=True)
    b.add_argument("--split", default="val", choices=["train", "val", "test", "test_ood"])
    b.add_argument("--final", action="store_true", help="required to score the test splits")
    b.add_argument(
        "--tune-margin",
        action="store_true",
        help="tune the method's safety margin on val (ratio margin for curves, days for dates)",
    )
    b.add_argument("--uncertainty", action="store_true",
                   help="decide by expected value over curve samples (spread and margin tuned on val)")
    b.add_argument("--ensemble", nargs="*", default=[], help="extra MaturationNet checkpoints for --uncertainty")
    b.add_argument("--out", default="runs/backtest")
    b.add_argument("--processor", default="configs/processor.yaml")
    b.add_argument("--data-config", default="configs/data.yaml")
    b.set_defaults(func=_backtest)

    se = sub.add_parser("sensitivity", help="B3 fruit-drop prior sensitivity on data without fruit counts")
    se.add_argument("--data", required=True, help="e.g. data/synthetic/v0.2/no_retention")
    se.add_argument("--factors", default="0.5,0.75,1,1.5,2")
    se.add_argument("--reference-report", default=None, help="summary.json of B3 with fruit counts, for comparison")
    se.add_argument("--out", default="runs/sensitivity")
    se.add_argument("--processor", default="configs/processor.yaml")
    se.add_argument("--data-config", default="configs/data.yaml")
    se.set_defaults(func=_sensitivity)

    ex = sub.add_parser("export", help="write a pickle-free model folder (weights + JSON) from a training checkpoint")
    ex.add_argument("--checkpoint", required=True, help="runs/train/<name>/model.pt")
    ex.add_argument("--out", required=True, help="e.g. models/hybrid_v1")
    ex.add_argument("--decision", default=None, help="JSON with extra decision settings (expected-value spreads)")
    ex.add_argument("--processor", default="configs/processor.yaml")
    ex.set_defaults(func=_export)

    fi = sub.add_parser("final", help="score the test splits ONCE with settings frozen from val (milestone 9)")
    fi.add_argument("--config", default="configs/final.yaml")
    fi.add_argument("--out", default="runs/final")
    fi.add_argument("--only", default=None, help="comma-separated method names from the config")
    fi.add_argument("--force", action="store_true", help="overwrite a finished final report")
    fi.add_argument("--processor", default="configs/processor.yaml")
    fi.add_argument("--data-config", default="configs/data.yaml")
    fi.set_defaults(func=_final)

    st = sub.add_parser("stress", help="fit methods on the reference simulator and score them on every variant")
    st.add_argument("--data-root", required=True, help="folder holding prepared variants, e.g. data/synthetic/v0.2")
    st.add_argument("--methods", default=",".join(BASELINES))
    st.add_argument("--variants", default=None, help="comma-separated; default: every prepared variant")
    st.add_argument("--split", default="val", choices=["val", "test", "test_ood"])
    st.add_argument("--final", action="store_true")
    st.add_argument("--out", default="runs/stress")
    st.add_argument("--processor", default="configs/processor.yaml")
    st.add_argument("--data-config", default="configs/data.yaml")
    st.set_defaults(func=_stress)

    t = sub.add_parser("train", help="train MaturationNet on the train split, early-stopped on val regret")
    t.add_argument("--data", required=True)
    t.add_argument("--config", default="configs/model.yaml")
    t.add_argument("--out", required=True, help="run folder, e.g. runs/train/net_v1")
    t.add_argument("--device", default=None, choices=["cpu", "mps", "cuda"])
    t.add_argument("--max-epochs", type=int, default=None)
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a model.yaml setting")
    t.add_argument("--kind", default="net", choices=["net", "hybrid"], help="hybrid: the network corrects B3")
    t.add_argument("--full-val", action="store_true", help="early-stop on the full val split (default: 300 plot-seasons)")
    t.add_argument("--processor", default="configs/processor.yaml")
    t.add_argument("--data-config", default="configs/data.yaml")
    t.set_defaults(func=_train)

    pd_ = sub.add_parser("predict", help="write harvest recommendations from a trained checkpoint")
    pd_.add_argument("--data", required=True)
    pd_.add_argument("--checkpoint", required=True)
    pd_.add_argument("--split", default="val", choices=["train", "val", "test", "test_ood"])
    pd_.add_argument("--out", required=True, help="CSV path")
    pd_.add_argument("--processor", default="configs/processor.yaml")
    pd_.add_argument("--data-config", default="configs/data.yaml")
    pd_.set_defaults(func=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
