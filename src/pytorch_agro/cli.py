"""Command line: agro synth | agro train | agro backtest | agro predict."""

from __future__ import annotations

import argparse
import sys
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


def _make_method(name: str):
    from pytorch_agro.models.reference import OracleCurves, ShiftedOracle

    if name == "oracle_curves":
        return OracleCurves()
    if name.startswith("oracle_shift_"):
        return ShiftedOracle(int(name.removeprefix("oracle_shift_")))
    raise SystemExit(f"unknown method {name!r}; available: oracle_curves, oracle_shift_<days>")


def _backtest(args: argparse.Namespace) -> int:
    from pytorch_agro.data.dataset import SyntheticTables
    from pytorch_agro.evaluate import backtest, summarize, write_report

    if args.split in ("test", "test_ood") and not args.final:
        raise SystemExit("the test splits are scored once, for the final report: pass --final to confirm")
    processor = load_processor_config(args.processor)
    tables = SyntheticTables(Path(args.data), load_data_config(args.data_config), processor)
    method = _make_method(args.method)
    scored = backtest(tables, method, args.split, processor)
    data_name = "/".join(Path(args.data).parts[-2:])
    out = Path(args.out) / data_name / args.split / method.name
    meta = {"data": str(args.data), "uses_truth": getattr(method, "uses_truth", False), **processor.model_dump()}
    report = write_report(out, method.name, args.split, scored, meta)
    print(summarize(scored).T.to_string(float_format=lambda v: f"{v:.3f}"))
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
    b.add_argument("--out", default="runs/backtest")
    b.add_argument("--processor", default="configs/processor.yaml")
    b.add_argument("--data-config", default="configs/data.yaml")
    b.set_defaults(func=_backtest)

    for name, milestone in [("train", "7"), ("predict", "7")]:
        sub.add_parser(name, help=f"(milestone {milestone})").set_defaults(func=_not_yet(milestone))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
