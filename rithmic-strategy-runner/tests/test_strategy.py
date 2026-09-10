from datetime import datetime, timedelta, timezone

from rithmic_runner.models import Bar
from rithmic_runner.strategies import MACrossover
from rithmic_runner.strategy import StrategyContext

BASE = datetime(2026, 9, 10, tzinfo=timezone.utc)
FLAT = StrategyContext(position=0, realized_pnl=0.0, unrealized_pnl=0.0, avg_price=0.0)


def bar(i: int, close: float) -> Bar:
    start = BASE + timedelta(minutes=i)
    return Bar("ESZ6", "CME", start, start + timedelta(minutes=1),
               close, close, close, close, 1)


def test_stays_flat_until_warmed_up():
    s = MACrossover(fast=2, slow=4)
    targets = [s.on_bar(bar(i, 100.0 + i), FLAT) for i in range(3)]
    assert targets == [0, 0, 0]
    assert s.warmed_up is False


def test_goes_long_on_rising_series():
    s = MACrossover(fast=2, slow=4, size=2)
    target = 0
    for i in range(10):
        target = s.on_bar(bar(i, 100.0 + i), FLAT)
    assert target == 2


def test_goes_short_on_falling_series():
    s = MACrossover(fast=2, slow=4)
    target = 0
    for i in range(10):
        target = s.on_bar(bar(i, 100.0 - i), FLAT)
    assert target == -1


def test_rejects_invalid_windows():
    for kwargs in ({"fast": 5, "slow": 5}, {"fast": 9, "slow": 3}):
        try:
            MACrossover(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
