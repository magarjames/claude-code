"""Command line entry point: ``rithmic-runner run`` / ``rithmic-runner backtest``."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .broker import SimulatedBroker, ticks_from_rows
from .config import (
    ConfigError,
    RithmicConfig,
    instrument_from_env,
    live_trading_enabled,
    risk_limits_from_env,
)
from .engine import Engine
from .models import Instrument
from .risk import RiskManager
from .strategies import MACrossover


def _build_strategy(args: argparse.Namespace):
    return MACrossover(fast=args.fast, slow=args.slow, size=args.size)


def _load_ticks(path: Path, instrument: Instrument):
    """Read a ``timestamp,price,size`` CSV (timestamp in ISO-8601 or epoch seconds)."""
    rows = []
    with path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            raw = record["timestamp"]
            try:
                ts = datetime.fromtimestamp(float(raw), tz=timezone.utc)
            except ValueError:
                ts = datetime.fromisoformat(raw)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
            rows.append((ts, float(record["price"]), int(record.get("size", 1))))
    return ticks_from_rows(rows, instrument)


async def _run_backtest(args: argparse.Namespace) -> int:
    instrument = instrument_from_env()
    ticks = _load_ticks(Path(args.ticks), instrument)
    if not ticks:
        print("no ticks loaded", file=sys.stderr)
        return 1

    broker = SimulatedBroker(ticks, instrument, slippage_ticks=args.slippage)
    engine = Engine(
        broker=broker,
        strategy=_build_strategy(args),
        instrument=instrument,
        risk=RiskManager(risk_limits_from_env()),
        bar_seconds=args.bar_seconds,
    )
    await engine.run()

    p = engine.portfolio
    print(
        f"\nbars replayed from {len(ticks)} ticks | fills: {len(broker.fills)}\n"
        f"final position: {p.position}\n"
        f"realized P&L:   {p.realized_pnl:,.2f}\n"
        f"unrealized P&L: {p.unrealized_pnl:,.2f}\n"
        f"total P&L:      {p.total_pnl:,.2f}"
    )
    return 0


async def _run_live(args: argparse.Namespace) -> int:
    from .rithmic_broker import RithmicBroker

    if args.mode == "live" and not live_trading_enabled():
        print(
            "refusing to start: --mode live also requires RITHMIC_ALLOW_LIVE=1",
            file=sys.stderr,
        )
        return 2

    config = RithmicConfig.from_env()
    instrument = instrument_from_env()
    broker = RithmicBroker(config)

    await broker.connect()
    if args.front_month:
        contract = await broker.resolve_front_month(instrument.symbol, instrument.exchange)
        logging.getLogger(__name__).info("resolved %s -> %s", instrument.symbol, contract)
        instrument = Instrument(
            symbol=contract,
            exchange=instrument.exchange,
            tick_size=instrument.tick_size,
            point_value=instrument.point_value,
        )

    engine = Engine(
        broker=broker,
        strategy=_build_strategy(args),
        instrument=instrument,
        risk=RiskManager(risk_limits_from_env()),
        bar_seconds=args.bar_seconds,
    )

    try:
        await broker.subscribe(instrument)
        engine.strategy.on_start()
        await broker.run()
    except asyncio.CancelledError:
        pass
    finally:
        engine.strategy.on_stop()
        if args.flatten_on_exit:
            await broker.flatten()
        await broker.disconnect()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rithmic-runner")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fast", type=int, default=10)
        p.add_argument("--slow", type=int, default=30)
        p.add_argument("--size", type=int, default=1)
        p.add_argument("--bar-seconds", type=int, default=60)

    run = sub.add_parser("run", help="trade against a Rithmic gateway")
    add_common(run)
    run.add_argument(
        "--mode",
        choices=["paper", "live"],
        default="paper",
        help="live additionally requires RITHMIC_ALLOW_LIVE=1",
    )
    run.add_argument("--front-month", action="store_true",
                     help="treat RITHMIC_SYMBOL as a root and resolve the active contract")
    run.add_argument("--no-flatten-on-exit", dest="flatten_on_exit",
                     action="store_false", default=True)

    back = sub.add_parser("backtest", help="replay a tick CSV through the same engine")
    add_common(back)
    back.add_argument("--ticks", required=True, help="CSV with timestamp,price,size")
    back.add_argument("--slippage", type=float, default=1.0, help="ticks of slippage per fill")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    try:
        if args.command == "backtest":
            return asyncio.run(_run_backtest(args))
        return asyncio.run(_run_live(args))
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
