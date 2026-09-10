from datetime import datetime, timezone

from rithmic_runner.models import Fill, Instrument, Side
from rithmic_runner.portfolio import Portfolio

ES = Instrument("ESZ6", "CME", tick_size=0.25, point_value=50.0)
TS = datetime(2026, 9, 10, tzinfo=timezone.utc)


def fill(side: Side, qty: int, price: float) -> Fill:
    return Fill("o1", "ESZ6", side, qty, price, TS)


def test_round_trip_realizes_pnl():
    p = Portfolio(ES)
    p.apply(fill(Side.BUY, 1, 5000.0))
    p.apply(fill(Side.SELL, 1, 5002.0))
    assert p.position == 0
    assert p.realized_pnl == 2.0 * 50.0
    assert p.unrealized_pnl == 0.0


def test_short_round_trip_realizes_pnl():
    p = Portfolio(ES)
    p.apply(fill(Side.SELL, 1, 5000.0))
    p.apply(fill(Side.BUY, 1, 4998.0))
    assert p.position == 0
    assert p.realized_pnl == 2.0 * 50.0


def test_averaging_in():
    p = Portfolio(ES)
    p.apply(fill(Side.BUY, 1, 5000.0))
    p.apply(fill(Side.BUY, 3, 5004.0))
    assert p.position == 4
    assert p.avg_price == 5003.0


def test_position_flip_realizes_closed_leg_and_rebases():
    p = Portfolio(ES)
    p.apply(fill(Side.BUY, 1, 5000.0))
    p.apply(fill(Side.SELL, 3, 5010.0))  # close +1, open -2
    assert p.position == -2
    assert p.realized_pnl == 10.0 * 50.0
    assert p.avg_price == 5010.0


def test_unrealized_tracks_mark():
    p = Portfolio(ES)
    p.apply(fill(Side.BUY, 2, 5000.0))
    p.mark(5001.0)
    assert p.unrealized_pnl == 1.0 * 2 * 50.0
    assert p.total_pnl == p.unrealized_pnl
