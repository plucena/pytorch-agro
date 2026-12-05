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

    for name, milestone in [("train", "7"), ("backtest", "5"), ("predict", "7")]:
        sub.add_parser(name, help=f"(milestone {milestone})").set_defaults(func=_not_yet(milestone))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
