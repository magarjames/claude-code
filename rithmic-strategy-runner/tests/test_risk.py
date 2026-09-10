from datetime import datetime, time, timedelta, timezone

from rithmic_runner.models import Fill, Instrument, Side
from rithmic_runner.portfolio import Portfolio
from rithmic_runner.risk import RiskLimits, RiskManager

ES = Instrument("ESZ6", "CME", point_value=50.0)
NOW = datetime(2026, 9, 10, 15, 0, tzinfo=timezone.utc)


def test_position_is_clamped_to_limit():
    rm = RiskManager(RiskLimits(max_position=2))
    assert rm.clamp(5, Portfolio(ES), NOW).target == 2
    assert rm.clamp(-5, Portfolio(ES), NOW).target == -2


def test_daily_loss_halts_and_stays_halted():
    rm = RiskManager(RiskLimits(max_position=5, max_daily_loss=100.0))
    p = Portfolio(ES)
    p.apply(Fill("o", "ESZ6", Side.BUY, 1, 5000.0, NOW))
    p.apply(Fill("o", "ESZ6", Side.SELL, 1, 4996.0, NOW))  # -4 pts * 50 = -200

    decision = rm.clamp(1, p, NOW)
    assert decision.halted and decision.target == 0

    # A later, healthier portfolio must not un-halt the runner.
    assert rm.clamp(1, Portfolio(ES), NOW).halted is True


def test_kill_switch_file_halts(tmp_path):
    switch = tmp_path / "STOP"
    rm = RiskManager(RiskLimits(kill_switch_file=switch))
    assert rm.clamp(1, Portfolio(ES), NOW).target == 1
    switch.touch()
    decision = rm.clamp(1, Portfolio(ES), NOW)
    assert decision.halted and decision.target == 0


def test_order_rate_limit():
    rm = RiskManager(RiskLimits(max_orders_per_minute=2))
    assert rm.allow_order(NOW) is True
    assert rm.allow_order(NOW) is True
    assert rm.allow_order(NOW) is False
    # The window rolls forward.
    assert rm.allow_order(NOW + timedelta(minutes=2)) is True


def test_outside_session_forces_flat_without_halting():
    limits = RiskLimits(
        max_position=1,
        session_start=time(13, 30),
        session_end=time(20, 0),
        flatten_before_close=timedelta(minutes=5),
    )
    rm = RiskManager(limits)
    assert rm.clamp(1, Portfolio(ES), NOW).target == 1

    late = NOW.replace(hour=19, minute=58)
    decision = rm.clamp(1, Portfolio(ES), late)
    assert decision.target == 0 and decision.halted is False

    early = NOW.replace(hour=12, minute=0)
    assert rm.clamp(1, Portfolio(ES), early).target == 0


def test_overnight_session_window():
    limits = RiskLimits(session_start=time(23, 0), session_end=time(4, 0),
                        flatten_before_close=timedelta(minutes=0))
    rm = RiskManager(limits)
    assert rm.clamp(1, Portfolio(ES), NOW.replace(hour=23, minute=30)).target == 1
    assert rm.clamp(1, Portfolio(ES), NOW.replace(hour=2)).target == 1
    assert rm.clamp(1, Portfolio(ES), NOW.replace(hour=12)).target == 0
