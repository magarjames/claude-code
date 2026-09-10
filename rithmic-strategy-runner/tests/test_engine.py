import asyncio
from datetime import datetime, timedelta, timezone

from rithmic_runner.broker import SimulatedBroker
from rithmic_runner.engine import Engine
from rithmic_runner.models import Bar, Instrument, Side, Tick
from rithmic_runner.risk import RiskLimits, RiskManager
from rithmic_runner.strategy import Strategy, StrategyContext

ES = Instrument("ESZ6", "CME", tick_size=0.25, point_value=50.0)
BASE = datetime(2026, 9, 10, 14, 0, tzinfo=timezone.utc)


class Scripted(Strategy):
    """Returns a preset target per bar; repeats the last one when exhausted."""

    name = "scripted"

    def __init__(self, targets):
        self.targets = list(targets)
        self.seen: list[Bar] = []

    def on_bar(self, bar, ctx: StrategyContext) -> int:
        self.seen.append(bar)
        idx = min(len(self.seen) - 1, len(self.targets) - 1)
        return self.targets[idx]


def ticks_every_30s(prices):
    return [
        Tick("ESZ6", "CME", price, 1, BASE + timedelta(seconds=30 * i))
        for i, price in enumerate(prices)
    ]


def build(targets, prices, slippage=0.0, limits=None):
    broker = SimulatedBroker(ticks_every_30s(prices), ES, slippage_ticks=slippage)
    engine = Engine(
        broker=broker,
        strategy=Scripted(targets),
        instrument=ES,
        risk=RiskManager(limits or RiskLimits(max_position=5, max_daily_loss=1e9)),
        bar_seconds=60,
    )
    return broker, engine


def test_engine_reaches_target_position_end_to_end():
    prices = [5000.0 + i for i in range(12)]
    broker, engine = build([1], prices)
    asyncio.run(engine.run())

    assert engine.portfolio.position == 1
    assert len(broker.fills) == 1
    assert broker.fills[0].side is Side.BUY


def test_engine_does_not_resend_while_target_unchanged():
    prices = [5000.0 + i for i in range(20)]
    broker, engine = build([1], prices)
    asyncio.run(engine.run())
    # Many bars, one target: exactly one order should ever be sent.
    assert len(broker.fills) == 1
    assert engine.portfolio.position == 1


def test_engine_flips_position():
    prices = [5000.0 + i for i in range(16)]
    broker, engine = build([1, 1, -1, -1, -1, -1, -1], prices)
    asyncio.run(engine.run())
    assert engine.portfolio.position == -1
    # Buy 1, then sell 2 to flip.
    assert [(f.side, f.qty) for f in broker.fills] == [(Side.BUY, 1), (Side.SELL, 2)]


def test_risk_limit_caps_engine_position():
    prices = [5000.0 + i for i in range(12)]
    broker, engine = build([9], prices, limits=RiskLimits(max_position=2, max_daily_loss=1e9))
    asyncio.run(engine.run())
    assert engine.portfolio.position == 2


def test_slippage_is_applied_against_the_order():
    prices = [5000.0] * 8
    broker, engine = build([1], prices, slippage=1.0)
    asyncio.run(engine.run())
    assert broker.fills[0].price == 5000.25  # paid one tick up to buy


def test_no_orders_when_strategy_stays_flat():
    prices = [5000.0 + i for i in range(12)]
    broker, engine = build([0], prices)
    asyncio.run(engine.run())
    assert broker.fills == []
    assert engine.portfolio.position == 0


def test_halted_engine_flattens_and_stops_trading():
    # Ticks are 30s apart and bars are 60s, so: bar 0 closes on tick 2 and the
    # entry fills on tick 3 at 5000. The drop lands afterwards, leaving a real
    # open loss of 10 points ($500) when bar 1 closes on tick 4.
    prices = [5000.0, 5000.0, 5000.0, 5000.0, 4990.0, 4990.0, 4990.0, 4990.0]
    limits = RiskLimits(max_position=1, max_daily_loss=100.0)
    broker, engine = build([1], prices, limits=limits)
    asyncio.run(engine.run())

    assert engine.risk.halted is True
    assert "daily loss limit" in engine.risk.halt_reason
    assert engine.portfolio.position == 0  # flattened by the halt
    assert [(f.side, f.price) for f in broker.fills] == [
        (Side.BUY, 5000.0),
        (Side.SELL, 4990.0),
    ]
    assert engine.portfolio.realized_pnl == -500.0


def test_halted_engine_never_re_enters():
    prices = [5000.0, 5000.0, 5000.0, 5000.0, 4990.0] + [5100.0] * 12
    limits = RiskLimits(max_position=1, max_daily_loss=100.0)
    broker, engine = build([1], prices, limits=limits)
    asyncio.run(engine.run())

    # Price recovers well above the entry, but a halted runner stays flat.
    assert engine.risk.halted is True
    assert engine.portfolio.position == 0
    assert len(broker.fills) == 2
