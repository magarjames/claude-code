"""CFD mechanics: overnight financing, margin, and broker stop-out."""

import math
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from goldhedge.config import (
    DXY,
    XAGUSD,
    XAUUSD,
    CfdConfig,
    RiskConfig,
    SessionConfig,
    SignalConfig,
    StrategyConfig,
    swap_points_to_annual,
)
from goldhedge.costs import margin_level
from goldhedge.data import align, generate_synthetic
from goldhedge.engine import Backtester, Leg, Position, rollover_nights
from goldhedge.hedge import HedgeEstimate
from goldhedge.metrics import evaluate
from goldhedge.signal import Direction, ExitReason, SignalState

UTC = timezone.utc
CFD = CfdConfig()


def at(day, hour, month=1):
    return datetime(2024, month, day, hour, tzinfo=UTC)


class TestRolloverNights:
    """2024-01-01 is a Monday, so day-of-month maps cleanly to weekday."""

    def test_no_crossing_charges_nothing(self):
        assert rollover_nights(at(1, 10), at(1, 11), CFD) == 0.0

    def test_crossing_rollover_charges_one_night(self):
        assert rollover_nights(at(1, 20), at(1, 22), CFD) == 1.0

    def test_exactly_at_rollover_hour_counts(self):
        assert rollover_nights(at(1, 20), at(1, 21), CFD) == 1.0

    def test_wednesday_is_triple(self):
        assert rollover_nights(at(3, 20), at(3, 22), CFD) == 3.0

    def test_weekend_rollovers_are_not_charged_separately(self):
        # Friday 20:00 to Monday 08:00 crosses Fri, Sat and Sun rollovers, but
        # only Friday's is real -- the weekend is covered by Wednesday's triple.
        assert rollover_nights(at(5, 20), at(8, 8), CFD) == 1.0

    def test_multiple_days_accumulate_with_the_triple(self):
        # Mon 20:00 -> Thu 22:00 crosses four rollovers:
        # Mon 1 + Tue 1 + Wed 3 (triple) + Thu 1 = 6 nights.
        assert rollover_nights(at(1, 20), at(4, 22), CFD) == 6.0

    def test_backwards_time_charges_nothing(self):
        assert rollover_nights(at(3, 22), at(1, 10), CFD) == 0.0

    def test_a_different_rollover_hour_moves_the_boundary(self):
        cfd = replace(CFD, rollover_hour=17)
        assert rollover_nights(at(1, 16), at(1, 18), cfd) == 1.0
        assert rollover_nights(at(1, 18), at(1, 20), cfd) == 0.0

    def test_triple_weekday_is_configurable(self):
        friday = replace(CFD, triple_swap_weekday=4)
        assert rollover_nights(at(5, 20), at(5, 22), friday) == 3.0
        assert rollover_nights(at(3, 20), at(3, 22), friday) == 1.0


class TestSpecFinancing:
    def test_long_pays_and_short_receives(self):
        assert XAUUSD.financing(100_000, 1) < 0
        assert XAUUSD.financing(-100_000, 1) > 0

    def test_scales_with_notional(self):
        assert XAUUSD.financing(200_000, 1) == pytest.approx(2 * XAUUSD.financing(100_000, 1))

    def test_scales_with_nights(self):
        assert XAUUSD.financing(100_000, 3) == pytest.approx(3 * XAUUSD.financing(100_000, 1))

    def test_matches_the_annual_rate(self):
        expected = 100_000 * XAUUSD.swap_long_annual / 360
        assert XAUUSD.financing(100_000, 1) == pytest.approx(expected)

    def test_zero_nights_or_zero_notional_is_free(self):
        assert XAUUSD.financing(100_000, 0) == 0.0
        assert XAUUSD.financing(0, 5) == 0.0

    def test_a_realistic_gold_lot_matches_broker_quotes(self):
        # One lot is 100 oz; at 3,600/oz that is 360k notional.
        nightly = XAUUSD.financing(100 * 3600.0, 1)
        assert -100.0 < nightly < -30.0

    def test_swap_rate_selects_by_side(self):
        assert XAUUSD.swap_rate(1.0) == XAUUSD.swap_long_annual
        assert XAUUSD.swap_rate(-1.0) == XAUUSD.swap_short_annual

    def test_day_count_basis_is_honored(self):
        by_360 = XAUUSD.financing(100_000, 1, day_count=360)
        by_365 = XAUUSD.financing(100_000, 1, day_count=365)
        assert abs(by_365) < abs(by_360)


class TestSwapPointsConversion:
    def test_converts_an_mt5_quote(self):
        # -70 points on a 0.01-tick gold at 3,600 is -0.70/oz/night = -7%/yr.
        assert swap_points_to_annual(-70, 0.01, 3600.0) == pytest.approx(-0.07)

    def test_round_trips_against_the_spec_calculation(self):
        annual = swap_points_to_annual(-70, 0.01, 3600.0)
        spec = replace(XAUUSD, swap_long_annual=annual)
        # One lot = 100 oz, so -0.70/oz/night is -70/lot/night.
        assert spec.financing(100 * 3600.0, 1) == pytest.approx(-70.0, rel=1e-9)

    def test_rejects_a_nonpositive_price(self):
        with pytest.raises(ValueError):
            swap_points_to_annual(-70, 0.01, 0.0)


class TestMargin:
    def test_required_margin_scales_with_notional(self):
        assert XAUUSD.required_margin(100_000) == pytest.approx(5_000)
        assert XAGUSD.required_margin(100_000) == pytest.approx(10_000)

    def test_margin_is_sign_independent(self):
        assert XAUUSD.required_margin(-100_000) == XAUUSD.required_margin(100_000)

    def test_margin_level_is_equity_over_margin(self):
        assert margin_level(10_000, 5_000) == pytest.approx(2.0)

    def test_flat_account_has_infinite_margin_level(self):
        assert margin_level(10_000, 0.0) == math.inf

    def test_gold_is_capped_at_twenty_to_one(self):
        assert XAUUSD.margin_rate == pytest.approx(0.05)

    def test_silver_is_capped_at_ten_to_one(self):
        assert XAGUSD.margin_rate == pytest.approx(0.10)


def make_position(gold_units=10.0, silver_units=-500.0):
    return Position(
        direction=Direction.LONG,
        entry_index=0,
        entry_ts=at(1, 10),
        entry_z=-2.5,
        betas={"XAGUSD": 0.5},
        legs={
            "XAUUSD": Leg("XAUUSD", gold_units, 3600.0, 3600.0),
            "XAGUSD": Leg("XAGUSD", silver_units, 41.0, 41.0),
        },
        gold_notional=gold_units * 3600.0,
        risk_budget=250.0,
        hard_stop_usd=500.0,
        commission=10.0,
        entry_cost=20.0,
        bars_held=1,
    )


class TestPositionFinancing:
    MIDS = {"XAUUSD": 3600.0, "XAGUSD": 41.0}

    def test_accrual_accumulates(self):
        config = StrategyConfig()
        position = make_position()
        first = position.accrue_financing(self.MIDS, config, 1.0)
        second = position.accrue_financing(self.MIDS, config, 1.0)
        assert first == pytest.approx(second)
        assert position.financing == pytest.approx(first + second)
        assert position.nights_held == 2.0

    def test_a_hedged_basket_still_pays(self):
        """Long gold pays the borrow; the short silver rebate does not cover it."""
        position = make_position()
        charge = position.accrue_financing(self.MIDS, StrategyConfig(), 1.0)
        assert charge < 0

    def test_the_reverse_basket_also_pays(self):
        """Flipping the basket moves the cost onto the other leg, not away."""
        position = make_position(gold_units=-10.0, silver_units=500.0)
        charge = position.accrue_financing(self.MIDS, StrategyConfig(), 1.0)
        assert charge < 0

    def test_zero_nights_accrues_nothing(self):
        position = make_position()
        assert position.accrue_financing(self.MIDS, StrategyConfig(), 0.0) == 0.0
        assert position.financing == 0.0

    def test_financing_enters_open_pnl(self):
        position = make_position()
        before = position.open_pnl(self.MIDS)
        position.accrue_financing(self.MIDS, StrategyConfig(), 1.0)
        assert position.open_pnl(self.MIDS) < before

    def test_used_margin_is_additive_across_legs(self):
        config = StrategyConfig()
        position = make_position()
        expected = 0.05 * abs(10.0 * 3600.0) + 0.10 * abs(-500.0 * 41.0)
        assert position.used_margin(self.MIDS, config) == pytest.approx(expected)


class TestStopOut:
    def _reasoner(self, config=None):
        return Backtester(config or StrategyConfig())

    def test_stop_out_fires_below_the_broker_level(self):
        backtester = self._reasoner()
        healthy = SignalState(0.0, -2.0, 0.001, 1.0, True)
        valid = HedgeEstimate({"XAGUSD": 0.5}, 0.5, 0.7, 0.001, 0.002, 240, True)
        reason = backtester._exit_reason(
            make_position(), healthy, valid, {"XAUUSD": 3600.0, "XAGUSD": 41.0},
            in_session=True, drawdown_breached=False, daily_breached=False,
            margin_level_now=0.4,
        )
        assert reason is ExitReason.STOP_OUT

    def test_stop_out_outranks_every_other_exit(self):
        backtester = self._reasoner()
        healthy = SignalState(0.0, -2.0, 0.001, 1.0, True)
        invalid = HedgeEstimate({"XAGUSD": 0.0}, 0.0, 0.1, 0.002, 0.002, 240, False, "corr")
        reason = backtester._exit_reason(
            make_position(), healthy, invalid, {"XAUUSD": 3600.0, "XAGUSD": 41.0},
            in_session=False, drawdown_breached=True, daily_breached=True,
            margin_level_now=0.1,
        )
        assert reason is ExitReason.STOP_OUT

    def test_healthy_margin_does_not_stop_out(self):
        backtester = self._reasoner()
        healthy = SignalState(0.0, -2.0, 0.001, 1.0, True)
        valid = HedgeEstimate({"XAGUSD": 0.5}, 0.5, 0.7, 0.001, 0.002, 240, True)
        reason = backtester._exit_reason(
            make_position(), healthy, valid, {"XAUUSD": 3600.0, "XAGUSD": 41.0},
            in_session=True, drawdown_breached=False, daily_breached=False,
            margin_level_now=5.0,
        )
        assert reason is None


@pytest.fixture(scope="module")
def data():
    return align(generate_synthetic(n_bars=8000, seed=7), StrategyConfig().symbols())


class TestEngineIntegration:
    def test_default_session_pays_no_financing(self, data):
        """The session closes at 20:00 UTC, before the 21:00 rollover."""
        result = Backtester(StrategyConfig()).run(data)
        assert result.financing_paid == 0.0
        assert all(t.financing == 0.0 for t in result.trades)

    def _overnight(self, **overrides):
        base = StrategyConfig(
            session=SessionConfig(start_hour=0, end_hour=24, rollover_start_hour=20,
                                  rollover_end_hour=22, flatten_outside_session=False),
            signal=SignalConfig(max_hold_bars=2000),
        )
        return replace(base, **overrides) if overrides else base

    def test_holding_overnight_incurs_financing(self, data):
        result = Backtester(self._overnight()).run(data)
        assert result.financing_paid < 0
        assert any(t.nights_held > 0 for t in result.trades)

    def test_disabling_financing_removes_the_charge(self, data):
        config = replace(self._overnight(), cfd=CfdConfig(charge_financing=False))
        result = Backtester(config).run(data)
        assert result.financing_paid == 0.0

    def test_financing_makes_overnight_holds_worse(self, data):
        with_swap = Backtester(self._overnight()).run(data)
        without = Backtester(
            replace(self._overnight(), cfd=CfdConfig(charge_financing=False))
        ).run(data)
        overnight_trades = [t for t in with_swap.trades if t.nights_held > 0]
        assert overnight_trades
        assert sum(t.financing for t in overnight_trades) < 0
        assert without.financing_paid == 0.0

    def test_accounting_still_reconciles_with_financing(self, data):
        result = Backtester(self._overnight()).run(data)
        for trade in result.trades:
            expected = trade.gross_pnl - trade.cost - trade.commission + trade.financing
            assert trade.net_pnl == pytest.approx(expected, abs=1e-6)
        total = sum(t.net_pnl for t in result.trades)
        assert result.ending_equity == pytest.approx(
            result.starting_equity + total, abs=1e-6
        )

    def test_result_financing_matches_trade_financing(self, data):
        result = Backtester(self._overnight()).run(data)
        assert result.financing_paid == pytest.approx(
            sum(t.financing for t in result.trades), abs=1e-6
        )

    def test_reckless_leverage_is_blocked_by_margin(self, data):
        config = StrategyConfig(
            risk=RiskConfig(max_gross_leverage=25.0, risk_per_trade=0.05)
        )
        result = Backtester(config).run(data)
        assert result.blocked["insufficient margin"] > 0

    def test_default_leverage_never_hits_a_margin_call(self, data):
        result = Backtester(StrategyConfig()).run(data)
        assert result.blocked["insufficient margin"] == 0
        assert result.stop_outs == 0

    def test_metrics_report_financing(self, data):
        perf = evaluate(Backtester(self._overnight()).run(data))
        assert perf.costs.financing < 0
        assert perf.costs.nights_held > 0


class TestCfdConfigValidation:
    def test_defaults_validate(self):
        StrategyConfig().validate()

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"rollover_hour": 24}, "rollover_hour"),
            ({"triple_swap_weekday": 9}, "triple_swap_weekday"),
            ({"nights_on_triple_swap": 0.0}, "nights_on_triple_swap"),
            ({"financing_day_count": 0.0}, "financing_day_count"),
            ({"stop_out_level": 2.0, "margin_call_level": 1.0}, "stop_out"),
        ],
    )
    def test_rejects_bad_values(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            StrategyConfig(cfd=CfdConfig(**kwargs)).validate()

    def test_rejects_an_impossible_margin_rate(self):
        specs = dict(StrategyConfig().specs)
        specs["XAUUSD"] = replace(XAUUSD, margin_rate=0.0)
        with pytest.raises(ValueError, match="margin_rate"):
            StrategyConfig(specs=specs).validate()

    def test_survives_a_json_round_trip(self):
        original = StrategyConfig(cfd=CfdConfig(rollover_hour=22, stop_out_level=0.3))
        restored = StrategyConfig.from_dict(
            __import__("json").loads(original.to_json())
        )
        assert restored.cfd.rollover_hour == 22
        assert restored.cfd.stop_out_level == 0.3
        assert restored.spec("XAUUSD").swap_long_annual == XAUUSD.swap_long_annual
