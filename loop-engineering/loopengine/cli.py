"""Command line entry point: ``python -m loopengine run``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import Panel, load_csv, split_panel, synthetic_market
from .diagnose import Thresholds
from .gate import run_gate
from .loop import LoopConfig, run_loop
from .report import render_console, render_html, render_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopengine",
        description="Loop-engineered strategy research: generate → backtest → score "
        "→ diagnose → refine, then verify on data the loop never saw.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the full loop and the out-of-sample gate")
    run.add_argument("--csv", type=Path, help="long-format CSV: date,ticker,close")
    run.add_argument("--seed", type=int, default=11)
    run.add_argument("--generations", type=int, default=6)
    run.add_argument("--population", type=int, default=16)
    run.add_argument("--cost-bps", type=float, default=2.0, help="round-trip cost in bps")
    run.add_argument("--min-icir", type=float, default=0.25)
    run.add_argument("--min-half-life", type=float, default=5.0, help="days")
    run.add_argument("--days", type=int, default=2600, help="synthetic history length")
    run.add_argument("--assets", type=int, default=48, help="synthetic universe size")
    run.add_argument("--html", type=Path, help="write the dashboard here")
    run.add_argument("--json", type=Path, help="write the full run record here")
    run.add_argument("--quiet", action="store_true", help="suppress console report")
    return parser


def _load(args: argparse.Namespace) -> Panel:
    if args.csv:
        return load_csv(args.csv)
    return synthetic_market(n_days=args.days, n_assets=args.assets, seed=args.seed)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "run":  # pragma: no cover - argparse enforces this
        return 2

    panel = _load(args)
    splits = split_panel(panel)
    thresholds = Thresholds(min_icir=args.min_icir, min_half_life=args.min_half_life)
    config = LoopConfig(
        population=args.population,
        generations=args.generations,
        cost_bps=args.cost_bps,
        seed=args.seed,
        thresholds=thresholds,
    )

    result = run_loop(splits, config)
    verdicts = run_gate(result.survivors, splits.holdout, args.cost_bps, thresholds)

    if not args.quiet:
        print(render_console(result, verdicts))
    if args.html:
        args.html.write_text(render_html(result, verdicts), encoding="utf-8")
        print(f"\n  dashboard → {args.html}")
    if args.json:
        args.json.write_text(render_json(result, verdicts), encoding="utf-8")
        print(f"  run record → {args.json}")

    return 0 if any(v.passed for v in verdicts) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
