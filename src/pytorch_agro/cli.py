"""Command line: agro synth | agro train | agro backtest | agro predict."""

from __future__ import annotations

import argparse
import sys
import time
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


def _make_method(name: str):
    from pytorch_agro.models.baselines import CalendarBaseline, GbmBaseline, GddBaseline
    from pytorch_agro.models.curve_baseline import CurveBaseline
    from pytorch_agro.models.reference import OracleCurves, ShiftedOracle

    baselines = {"b0_calendar": CalendarBaseline, "b1_gdd": GddBaseline, "b2_gbm": GbmBaseline, "b3_curves": CurveBaseline}
    if name in baselines:
        return baselines[name]()
    if name == "oracle_curves":
        return OracleCurves()
    if name.startswith("oracle_shift_"):
        return ShiftedOracle(int(name.removeprefix("oracle_shift_")))
    raise SystemExit(f"unknown method {name!r}; available: {', '.join(BASELINES)}, oracle_curves, oracle_shift_<days>")


def _backtest(args: argparse.Namespace) -> int:
    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.evaluate import backtest, predict_split, summarize, tune_margin, write_report

    if args.split in ("test", "test_ood") and not args.final:
        raise SystemExit("the test splits are scored once, for the final report: pass --final to confirm")
    processor = load_processor_config(args.processor)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    method = _make_method(args.method)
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


def _not_yet(milestone: str):
    def run(_: argparse.Namespace) -> int:
        print(f"not implemented yet (milestone {milestone} in plans/ARCH.md §8)", file=sys.stderr)
        return 2

    return run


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
    b.add_argument("--out", default="runs/backtest")
    b.add_argument("--processor", default="configs/processor.yaml")
    b.add_argument("--data-config", default="configs/data.yaml")
    b.set_defaults(func=_backtest)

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

    for name, milestone in [("train", "7"), ("predict", "7")]:
        sub.add_parser(name, help=f"(milestone {milestone})").set_defaults(func=_not_yet(milestone))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
