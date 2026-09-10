"""Command-line entry point.

    python3 -m goldhedge.cli demo
    python3 -m goldhedge.cli backtest --data XAUUSD=gold.csv --data XAGUSD=silver.csv
    python3 -m goldhedge.cli sweep --param signal.entry_z=2.0,2.5,3.0
    python3 -m goldhedge.cli costs --scale 0.25,0.5,1,2
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import replace
from typing import Any, Dict, List, Sequence, Tuple

from .config import DEFAULT_SPECS, StrategyConfig, micro_lot_specs
from .data import AlignedData, Series, align, generate_synthetic, write_csv
from .costs import check_account_viability, commission_usd
from .engine import Backtester
from .metrics import evaluate, format_report


def _parse_value(raw: str) -> Any:
    text = raw.strip()
    lowered = text.lower()
    if lowered in ("none", "null"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." in text or "e" in lowered:
            return float(text)
        return int(text)
    except ValueError:
        return text


def _apply_overrides(config: StrategyConfig, assignments: Sequence[str]) -> StrategyConfig:
    overrides: Dict[str, Any] = {}
    for assignment in assignments:
        if "=" not in assignment:
            raise SystemExit(f"--set expects key=value, got {assignment!r}")
        key, raw = assignment.split("=", 1)
        overrides[key.strip()] = _parse_value(raw)
    return config.with_overrides(**overrides)


def _scale_costs(config: StrategyConfig, factor: float) -> StrategyConfig:
    """Multiply every instrument's spread, slippage and commission by ``factor``."""
    specs = {
        name: replace(
            spec,
            spread=spec.spread * factor,
            slippage_ticks=spec.slippage_ticks * factor,
            commission_per_lot=spec.commission_per_lot * factor,
        )
        for name, spec in config.specs.items()
    }
    return replace(config, specs=specs)


def _build_config(args: argparse.Namespace) -> StrategyConfig:
    if getattr(args, "config", None):
        with open(args.config, encoding="utf-8") as handle:
            config = StrategyConfig.from_dict(json.load(handle))
    else:
        config = StrategyConfig()
    if getattr(args, "hedge", None):
        config = replace(config, hedges=[s.strip() for s in args.hedge.split(",") if s.strip()])
    if getattr(args, "set", None):
        config = _apply_overrides(config, args.set)
    if getattr(args, "micro", False):
        config = replace(config, specs=micro_lot_specs(config.specs))
    config.validate()
    return config


def _load_data(args: argparse.Namespace, config: StrategyConfig) -> AlignedData:
    from .data import load_csv

    mapping: Dict[str, Series] = {}
    for entry in args.data:
        if "=" not in entry:
            raise SystemExit(f"--data expects SYMBOL=path.csv, got {entry!r}")
        symbol, path = entry.split("=", 1)
        symbol = symbol.strip()
        if not os.path.exists(path):
            raise SystemExit(f"no such file: {path}")
        mapping[symbol] = load_csv(path, symbol)
    missing = [s for s in config.symbols() if s not in mapping]
    if missing:
        raise SystemExit(
            f"missing --data for: {', '.join(missing)} "
            f"(strategy trades {config.primary} hedged with {', '.join(config.hedges)})"
        )
    return align(mapping, config.symbols())


def _synthetic_data(config: StrategyConfig, bars: int, seed: int) -> AlignedData:
    series = generate_synthetic(n_bars=bars, seed=seed)
    missing = [s for s in config.symbols() if s not in series]
    if missing:
        raise SystemExit(
            f"the synthetic generator does not produce {', '.join(missing)}; "
            "it emits XAUUSD, XAGUSD and DXY"
        )
    return align(series, config.symbols())


def _summary_row(config: StrategyConfig, data: AlignedData, label: str) -> Tuple[str, Any]:
    result = Backtester(config).run(data)
    perf = evaluate(result)
    return label, perf


def cmd_demo(args: argparse.Namespace) -> int:
    config = _build_config(args)
    data = _synthetic_data(config, args.bars, args.seed)
    result = Backtester(config).run(data)
    if args.json:
        perf = evaluate(result)
        print(json.dumps(_perf_to_dict(perf), indent=2))
    else:
        print(format_report(result, "Hedged gold scalp - SYNTHETIC data"))
        print()
        print("NOTE: this feed has mean reversion built into gold's residual on")
        print("purpose. A good number here proves the pipeline runs; it says")
        print("nothing about whether the edge exists in real gold. Run")
        print("`backtest` against your own bars before drawing conclusions.")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    config = _build_config(args)
    data = _load_data(args, config)
    result = Backtester(config).run(data)
    if args.json:
        print(json.dumps(_perf_to_dict(evaluate(result)), indent=2))
    else:
        print(format_report(result))
    if args.trades:
        _print_trades(result)
    return 0


def _print_trades(result) -> None:
    print()
    print(f"{'entry':<17}{'exit':<17}{'dir':<6}{'bars':>5}{'z':>7}{'gross':>10}{'cost':>9}{'net':>10}  reason")
    for trade in result.trades:
        print(
            f"{trade.entry_ts:%Y-%m-%d %H:%M}  "
            f"{trade.exit_ts:%Y-%m-%d %H:%M}  "
            f"{trade.direction.name:<6}"
            f"{trade.bars_held:>5}"
            f"{trade.entry_z:>7.2f}"
            f"{trade.gross_pnl:>10.2f}"
            f"{-(trade.cost + trade.commission):>9.2f}"
            f"{trade.net_pnl:>10.2f}  {trade.exit_reason.value}"
        )


def cmd_sweep(args: argparse.Namespace) -> int:
    base = _build_config(args)
    data = _load_data(args, base) if args.data else _synthetic_data(base, args.bars, args.seed)

    axes: List[Tuple[str, List[Any]]] = []
    for spec in args.param:
        if "=" not in spec:
            raise SystemExit(f"--param expects key=v1,v2,..., got {spec!r}")
        key, raw_values = spec.split("=", 1)
        values = [_parse_value(v) for v in raw_values.split(",") if v.strip()]
        if not values:
            raise SystemExit(f"--param {key} has no values")
        axes.append((key.strip(), values))
    if not axes:
        raise SystemExit("sweep needs at least one --param")

    keys = [key for key, _ in axes]
    combos = list(itertools.product(*[values for _, values in axes]))
    if len(combos) > args.max_runs:
        raise SystemExit(
            f"sweep would run {len(combos)} backtests; raise --max-runs to allow it"
        )

    header = "".join(f"{key.split('.')[-1]:>12}" for key in keys)
    print(f"{header}{'trades':>8}{'net':>12}{'return%':>9}{'PF':>7}{'sharpe':>8}{'maxDD%':>8}{'cost/gross':>11}")
    print("-" * (len(header) + 54))

    rows = []
    for combo in combos:
        overrides = dict(zip(keys, combo))
        try:
            config = base.with_overrides(**overrides)
            config.validate()
        except (ValueError, KeyError) as exc:
            values = "".join(f"{str(v):>12}" for v in combo)
            print(f"{values}   skipped: {exc}")
            continue
        perf = evaluate(Backtester(config).run(data))
        rows.append((overrides, perf))
        values = "".join(f"{str(v):>12}" for v in combo)
        pf = "inf" if math.isinf(perf.profit_factor) else f"{perf.profit_factor:.2f}"
        share = perf.costs.cost_share_of_gross
        share_text = "inf" if math.isinf(share) else f"{share * 100:.0f}%"
        print(
            f"{values}{perf.trades:>8}{perf.net_pnl:>12,.0f}"
            f"{perf.total_return * 100:>9.2f}{pf:>7}"
            f"{perf.sharpe:>8.2f}{perf.max_drawdown_pct * 100:>8.2f}{share_text:>11}"
        )

    if rows:
        best = max(rows, key=lambda item: item[1].net_pnl)
        print()
        print("best by net P&L:", json.dumps(best[0], default=str))
    return 0


def cmd_costs(args: argparse.Namespace) -> int:
    base = _build_config(args)
    data = _load_data(args, base) if args.data else _synthetic_data(base, args.bars, args.seed)
    scales = [float(s) for s in args.scale.split(",") if s.strip()]

    print("Execution-cost sensitivity")
    print("How the same signal performs as spread, slippage and commission scale.")
    print()
    print(f"{'x costs':>9}{'trades':>8}{'gross':>11}{'costs':>11}{'net':>11}{'return%':>9}{'cost/gross':>11}")
    print("-" * 70)
    for scale in scales:
        config = _scale_costs(base, scale)
        perf = evaluate(Backtester(config).run(data))
        costs = perf.costs
        total_cost = costs.spread_and_slippage + costs.commission
        share = costs.cost_share_of_gross
        share_text = "inf" if math.isinf(share) else f"{share * 100:.0f}%"
        print(
            f"{scale:>9.2f}{perf.trades:>8}{costs.gross_pnl:>11,.0f}"
            f"{-total_cost:>11,.0f}{perf.net_pnl:>11,.0f}"
            f"{perf.total_return * 100:>9.2f}{share_text:>11}"
        )
    print()
    print("1.00 is the spread/commission set in StrategyConfig.specs. Scale it to")
    print("your own broker's fills before trusting any row here.")
    return 0


def cmd_minsize(args: argparse.Namespace) -> int:
    config = _build_config(args)
    gold_price = args.gold_price
    ratio = args.gold_silver_ratio
    prices = {"XAGUSD": gold_price / ratio, "DXY": args.dxy_price}
    hedge_prices = {s: prices[s] for s in config.hedges if s in prices}
    betas = {s: args.beta for s in config.hedges}

    check = check_account_viability(
        config, gold_price, hedge_prices, betas,
        stop_fraction=args.stop_fraction, hedge_tolerance=args.hedge_tolerance,
    )

    print("Minimum account size for a hedged gold basket")
    print(f"  {config.primary} hedged with {', '.join(config.hedges)}")
    print(f"  assumed gold {gold_price:,.0f}/oz, beta {args.beta}, "
          f"stop {args.stop_fraction * 100:.2f}%, lot grid "
          f"{config.spec(config.primary).min_lot}")
    print()
    print(f"  Smallest gold position   {check.min_gold_notional:>12,.0f} notional")
    print(f"    on {check.equity:,.0f} of equity   {check.min_gold_leverage:>12.1f}x leverage")
    print()
    for symbol, detail in check.hedge_detail.items():
        reachable = "yes" if detail["reachable_at_min_gold"] else "NO"
        print(f"  {symbol} hedge")
        print(f"    wants                  {detail['wanted_notional']:>12,.0f}")
        print(f"    one minimum lot is     {detail['min_notional']:>12,.0f}   reachable: {reachable}")
        print(f"    one lot step is        {detail['step_notional']:>12,.0f}")
    print()
    print(f"  Gold notional needed     {check.required_gold_notional:>12,.0f}")
    print(f"  Equity for risk cap      {check.equity_for_risk:>12,.0f}")
    print(f"  Equity for leverage cap  {check.equity_for_leverage:>12,.0f}")
    print(f"  MINIMUM VIABLE EQUITY    {check.minimum_viable_equity:>12,.0f}   "
          f"(binding: {check.binding_constraint})")
    print()
    verdict = "CAN trade" if check.tradable else "CANNOT trade"
    print(f"  {check.equity:,.0f} {verdict} this basket.")
    for note in check.notes:
        print(f"    - {note}")
    if not check.tradable:
        print()
        print("  Options: raise equity, use a micro-lot account (--micro), drop to a")
        print("  single cheaper hedge, or accept a deliberately larger risk per trade.")
    return 0


def cmd_samples(args: argparse.Namespace) -> int:
    """Run the same strategy over many independent windows.

    A single short window -- one week of 5-minute bars is under a dozen trades --
    carries enough noise to show almost any result. This puts a band around it.
    """
    base = _build_config(args)
    returns: List[float] = []
    trade_counts: List[int] = []

    for seed in range(args.seed, args.seed + args.samples):
        data = _synthetic_data(base, args.bars, seed)
        perf = evaluate(Backtester(base).run(data))
        returns.append(perf.total_return * 100.0)
        trade_counts.append(perf.trades)

    if not returns:
        print("no samples run")
        return 0

    ordered = sorted(returns)
    n = len(ordered)
    mean = sum(returns) / n
    variance = sum((r - mean) ** 2 for r in returns) / n
    sd = math.sqrt(variance)

    def percentile(q: float) -> float:
        return ordered[min(int(q / 100 * (n - 1)), n - 1)]

    bars_per_day = 86400 / 300  # 5-minute bars
    print(f"{args.samples} independent windows of {args.bars} bars "
          f"(~{args.bars / bars_per_day:.1f} trading days each)")
    print(f"  equity {base.risk.starting_equity:,.0f}   "
          f"lot grid {base.spec(base.primary).min_lot}   "
          f"risk/trade {base.risk.risk_per_trade * 100:.2f}%")
    print()
    print(f"  trades per window   min {min(trade_counts)}  "
          f"median {sorted(trade_counts)[n // 2]}  max {max(trade_counts)}")
    print(f"  return %            mean {mean:+.2f}   sd {sd:.2f}")
    print(f"  winning windows     {sum(1 for r in returns if r > 0)}/{n}")
    print()
    for q in (0, 10, 25, 50, 75, 90, 100):
        print(f"    p{q:<4} {percentile(q):+8.2f}%")
    print()
    print(f"  One window lands anywhere in a +/-{sd:.1f}% band. Judge the strategy")
    print("  on the distribution, never on a single window.")
    return 0


def cmd_financing(args: argparse.Namespace) -> int:
    """Overnight financing: what it costs, and when it overtakes the spread."""
    config = _build_config(args)
    notional = args.notional
    beta = args.beta
    gold = config.spec(config.primary)

    print("CFD overnight financing")
    print(f"  rollover {config.cfd.rollover_hour:02d}:00 UTC, "
          f"triple swap on weekday {config.cfd.triple_swap_weekday}, "
          f"{config.cfd.financing_day_count:.0f}-day basis")
    print()
    print(f"{'symbol':<10}{'long %/yr':>11}{'short %/yr':>12}{'margin':>9}"
          f"{'long $/night':>14}{'short $/night':>15}")
    print("-" * 71)
    for symbol in config.symbols():
        spec = config.spec(symbol)
        print(
            f"{symbol:<10}{spec.swap_long_annual * 100:>11.2f}"
            f"{spec.swap_short_annual * 100:>12.2f}"
            f"{spec.margin_rate * 100:>8.1f}%"
            f"{spec.financing(notional, 1):>14,.2f}"
            f"{spec.financing(-notional, 1):>15,.2f}"
        )
    print(f"  (per {notional:,.0f} of notional)")
    print()

    # A hedged basket always pays the expensive side on one leg.
    print(f"Hedged basket: {notional:,.0f} gold, beta {beta} hedge")
    worst = 0.0
    for direction, label in ((1, "long residual "), (-1, "short residual")):
        gold_notional = direction * notional
        nightly = gold.financing(gold_notional, 1)
        detail = [f"{config.primary} {nightly:+,.2f}"]
        for symbol in config.hedges:
            spec = config.spec(symbol)
            hedge_notional = -beta * gold_notional
            leg = spec.financing(hedge_notional, 1)
            nightly += leg
            detail.append(f"{symbol} {leg:+,.2f}")
        worst = min(worst, nightly) if worst else nightly
        print(f"  {label}  {nightly:>9,.2f}/night   ({', '.join(detail)})")
    print()
    print("  Financing is NOT hedged: whichever way the basket points, one leg")
    print("  pays the borrow rate while the other receives almost nothing back.")
    print()

    # Breakeven: nights of financing equal to one round turn of spread.
    round_turn = 2 * gold.cost_per_unit_per_side() / args.gold_price * notional
    round_turn += commission_usd(gold, notional / args.gold_price)
    for symbol in config.hedges:
        spec = config.spec(symbol)
        price = args.gold_price / args.gold_silver_ratio if symbol == "XAGUSD" else args.dxy_price
        hedge_notional = beta * notional
        round_turn += 2 * spec.cost_per_unit_per_side() / price * hedge_notional
        round_turn += commission_usd(spec, hedge_notional / price)

    nightly_cost = abs(worst)
    print(f"  Round-turn spread + commission  {round_turn:>10,.2f}")
    print(f"  Financing per night             {nightly_cost:>10,.2f}")
    if nightly_cost > 0:
        print(f"  Breakeven holding period        {round_turn / nightly_cost:>10.1f} nights")
        print()
        print("  Shorter than that, spread dominates and financing is a rounding")
        print("  error. Longer, and the swap is the trade's main cost.")
    return 0


def cmd_specs(args: argparse.Namespace) -> int:
    print(f"{'symbol':<10}{'units/lot':>11}{'spread':>10}{'slip(tk)':>10}"
          f"{'comm/lot':>10}{'RT bps @ ref':>14}{'margin':>9}{'swap L/S %':>14}")
    print("-" * 88)
    reference = {"XAUUSD": 2400.0, "XAGUSD": 28.0, "DXY": 104.0}
    for name, spec in DEFAULT_SPECS.items():
        price = reference.get(name, 100.0)
        bps = 2 * spec.cost_per_unit_per_side() / price * 1e4
        swap = f"{spec.swap_long_annual * 100:.1f}/{spec.swap_short_annual * 100:+.1f}"
        print(
            f"{name:<10}{spec.units_per_lot:>11,.0f}{spec.spread:>10.4f}"
            f"{spec.slippage_ticks:>10.1f}{spec.commission_per_lot:>10.2f}{bps:>14.2f}"
            f"{spec.margin_rate * 100:>8.1f}%{swap:>14}"
        )
    print()
    print("RT bps is the round-turn spread+slippage cost as basis points of")
    print("notional. Gold is the cheap leg; every hedge candidate costs more, and")
    print("that gap is what the hedge has to earn back in variance reduction.")
    return 0


def cmd_write_synthetic(args: argparse.Namespace) -> int:
    os.makedirs(args.out, exist_ok=True)
    series = generate_synthetic(n_bars=args.bars, seed=args.seed)
    for symbol, data in series.items():
        path = os.path.join(args.out, f"{symbol}.csv")
        write_csv(data, path)
        print(f"wrote {len(data)} bars -> {path}")
    return 0


def _perf_to_dict(perf) -> Dict[str, Any]:
    def clean(value: Any) -> Any:
        if isinstance(value, float) and math.isinf(value):
            return None
        return value

    return {
        "trades": perf.trades,
        "win_rate": clean(perf.win_rate),
        "net_pnl": clean(perf.net_pnl),
        "total_return": clean(perf.total_return),
        "profit_factor": clean(perf.profit_factor),
        "expectancy": clean(perf.expectancy),
        "sharpe": clean(perf.sharpe),
        "max_drawdown": clean(perf.max_drawdown),
        "max_drawdown_pct": clean(perf.max_drawdown_pct),
        "avg_bars_held": clean(perf.avg_bars_held),
        "exposure": clean(perf.exposure),
        "exit_mix": perf.exit_mix,
        "gross_pnl": clean(perf.costs.gross_pnl),
        "spread_and_slippage": clean(perf.costs.spread_and_slippage),
        "commission": clean(perf.costs.commission),
        "cost_share_of_gross": clean(perf.costs.cost_share_of_gross),
        "avg_cost_bps": clean(perf.costs.avg_cost_bps),
        "leg_pnl": {k: clean(v) for k, v in perf.costs.leg_costs.items()},
        "hedge_effectiveness_fit": clean(perf.fit_hedge_effectiveness),
        "hedge_effectiveness_realized": clean(perf.realized_hedge_effectiveness),
        "halted": perf.halted,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="goldhedge",
        description="Correlated-instrument hedged scalper for gold (XAUUSD).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="JSON strategy config to load")
        p.add_argument("--hedge", help="comma-separated hedge symbols, e.g. XAGUSD,DXY")
        p.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a config field, e.g. --set signal.entry_z=2.5",
        )
        p.add_argument(
            "--micro",
            action="store_true",
            help="use a micro-lot grid (0.001 min lot) instead of standard lots",
        )

    def add_synth(p: argparse.ArgumentParser) -> None:
        p.add_argument("--bars", type=int, default=8000, help="synthetic bars to generate")
        p.add_argument("--seed", type=int, default=7, help="synthetic RNG seed")

    demo = sub.add_parser("demo", help="run on generated data to check the pipeline")
    add_common(demo)
    add_synth(demo)
    demo.add_argument("--json", action="store_true")
    demo.set_defaults(func=cmd_demo)

    backtest = sub.add_parser("backtest", help="run on your own CSV bars")
    add_common(backtest)
    backtest.add_argument(
        "--data", action="append", required=True, metavar="SYMBOL=PATH",
        help="bar CSV per symbol; repeat for each",
    )
    backtest.add_argument("--trades", action="store_true", help="print the trade blotter")
    backtest.add_argument("--json", action="store_true")
    backtest.set_defaults(func=cmd_backtest)

    sweep = sub.add_parser("sweep", help="grid-search parameters")
    add_common(sweep)
    add_synth(sweep)
    sweep.add_argument("--data", action="append", metavar="SYMBOL=PATH")
    sweep.add_argument(
        "--param", action="append", required=True, metavar="KEY=V1,V2",
        help="axis to sweep, e.g. --param signal.entry_z=2.0,2.5,3.0",
    )
    sweep.add_argument("--max-runs", type=int, default=200)
    sweep.set_defaults(func=cmd_sweep)

    costs = sub.add_parser("costs", help="sensitivity to execution quality")
    add_common(costs)
    add_synth(costs)
    costs.add_argument("--data", action="append", metavar="SYMBOL=PATH")
    costs.add_argument("--scale", default="0.25,0.5,1,1.5,2")
    costs.set_defaults(func=cmd_costs)

    specs = sub.add_parser("specs", help="show instrument cost specs")
    specs.set_defaults(func=cmd_specs)

    samples = sub.add_parser("samples", help="distribution of outcomes over many windows")
    add_common(samples)
    add_synth(samples)
    samples.add_argument("--samples", type=int, default=40, help="independent windows to run")
    samples.set_defaults(func=cmd_samples)

    financing = sub.add_parser("financing", help="overnight swap cost and its breakeven")
    add_common(financing)
    financing.add_argument("--notional", type=float, default=100_000.0)
    financing.add_argument("--beta", type=float, default=0.5)
    financing.add_argument("--gold-price", type=float, default=3600.0)
    financing.add_argument("--gold-silver-ratio", type=float, default=88.0)
    financing.add_argument("--dxy-price", type=float, default=104.0)
    financing.set_defaults(func=cmd_financing)

    minsize = sub.add_parser("minsize", help="smallest account that can trade the basket")
    add_common(minsize)
    minsize.add_argument("--gold-price", type=float, default=3600.0)
    minsize.add_argument("--gold-silver-ratio", type=float, default=88.0)
    minsize.add_argument("--dxy-price", type=float, default=104.0)
    minsize.add_argument("--beta", type=float, default=0.5)
    minsize.add_argument("--stop-fraction", type=float, default=0.002)
    minsize.add_argument("--hedge-tolerance", type=float, default=0.10)
    minsize.set_defaults(func=cmd_minsize)

    dump = sub.add_parser("write-synthetic", help="dump synthetic CSVs in the expected format")
    add_synth(dump)
    dump.add_argument("--out", default="data", help="output directory")
    dump.set_defaults(func=cmd_write_synthetic)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
