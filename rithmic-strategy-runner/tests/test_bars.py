from datetime import datetime, timedelta, timezone

from rithmic_runner.bars import TimeBarAggregator
from rithmic_runner.models import Tick

BASE = datetime(2026, 9, 10, 14, 0, 0, tzinfo=timezone.utc)


def tick(offset_seconds: float, price: float, size: int = 1) -> Tick:
    return Tick("ESZ6", "CME", price, size, BASE + timedelta(seconds=offset_seconds))


def test_bar_emitted_only_when_bucket_advances():
    agg = TimeBarAggregator(60)
    assert agg.add(tick(0, 100.0)) is None
    assert agg.add(tick(30, 101.0)) is None
    bar = agg.add(tick(61, 99.0))
    assert bar is not None
    assert (bar.open, bar.high, bar.low, bar.close) == (100.0, 101.0, 100.0, 101.0)


def test_ohlcv_and_boundaries():
    agg = TimeBarAggregator(60)
    for offset, price, size in [(0, 100.0, 2), (10, 105.0, 3), (20, 95.0, 1), (50, 102.0, 4)]:
        agg.add(tick(offset, price, size))
    bar = agg.flush()
    assert bar is not None
    assert (bar.open, bar.high, bar.low, bar.close) == (100.0, 105.0, 95.0, 102.0)
    assert bar.volume == 10
    assert bar.start == BASE and bar.end == BASE + timedelta(seconds=60)


def test_gap_skips_empty_buckets_without_emitting_phantom_bars():
    agg = TimeBarAggregator(60)
    agg.add(tick(0, 100.0))
    bar = agg.add(tick(600, 110.0))  # ten minutes later
    assert bar is not None and bar.close == 100.0
    assert agg.flush().open == 110.0


def test_out_of_order_tick_is_dropped():
    agg = TimeBarAggregator(60)
    agg.add(tick(0, 100.0))
    assert agg.add(tick(61, 110.0)) is not None
    assert agg.add(tick(5, 999.0)) is None  # belongs to a closed bucket
    assert agg.flush().high == 110.0


def test_flush_on_empty_aggregator():
    assert TimeBarAggregator(60).flush() is None
