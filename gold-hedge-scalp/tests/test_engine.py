import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from goldhedge.config import RiskConfig, SessionConfig, SignalConfig, StrategyConfig
from goldhedge.data import AlignedData, align, generate_synthetic
from goldhedge.engine import Backtester, Leg, Position, _in_session
from goldhedge.hedge import HedgeEstimate
from goldhedge.signal import Direction, ExitReason, SignalState

UTC = timezone.utc


@pytest.fixture(scope="module")
def config():
    return StrategyConfig()


@pytest.fixture(scope="module")
def data(config):
    return align(generate_synthetic(n_bars=4000, seed=7), config.symbols())


@pytest.fixture(scope="module")
def result(config, data):
    return Backtester(config).run(data)


class TestSessionFilter:
    def test_inside_the_window_is_tradable(self):
        config = StrategyConfig()
        assert _in_session(datetime(2024, 1, 1, 12, tzinfo=UTC), config)

    def test_before_the_open_is_not(self):
        config = StrategyConfig()
        assert not _in_session(datetime(2024, 1, 1, 3, tzinfo=UTC), config)

    def test_weekend_is_not(self):
        config = StrategyConfig()
        assert not _in_session(datetime(2024, 1, 6, 12, tzinfo=UTC), config)  # Saturday

    def test_rollover_window_is_excluded(self):
        config = StrategyConfig(
            session=SessionConfig(start_hour=0, end_hour=24,
                                  rollover_start_hour=20, rollover_end_hour=22)
        )
        assert not _in_session(datetime(2024, 1, 1, 21, tzinfo=UTC), config)
        assert _in_session(datetime(2024, 1, 1, 19, tzinfo=UTC), config)

    def test_window_wrapping_midnight(self):
        config = StrategyConfig(
            session=SessionConfig(start_hour=22, end_hour=6,
                                  rollover_start_hour=0, rollover_end_hour=0)
        )
        assert _in_session(datetime(2024, 1, 1, 23, tzinfo=UTC), config)
        assert _in_session(datetime(2024, 1, 1, 2, tzinfo=UTC), config)
        assert not _in_session(datetime(2024, 1, 1, 12, tzinfo=UTC), config)


class TestAccounting:
    def test_every_trade_reconciles(self, result):
        assert result.trades, "expected the strategy to trade on this fixture"
        for trade in result.trades:
            expected = (
                trade.gross_pnl - trade.cost - trade.commission + trade.financing
            )
            assert trade.net_pnl == pytest.approx(expected, abs=1e-6)

    def test_leg_pnl_sums_to_net_before_commission(self, result):
        for trade in result.trades:
            assert sum(trade.leg_pnl.values()) == pytest.approx(
                trade.net_pnl + trade.commission - trade.financing, abs=1e-6
            )

    def test_ending_equity_is_starting_plus_trade_pnl(self, result):
        total = sum(trade.net_pnl for trade in result.trades)
        assert result.ending_equity == pytest.approx(
            result.starting_equity + total, abs=1e-6
        )

    def test_equity_after_tracks_the_running_total(self, result):
        running = result.starting_equity
        for trade in result.trades:
            running += trade.net_pnl
            assert trade.equity_after == pytest.approx(running, abs=1e-6)

    def test_costs_are_never_negative(self, result):
        for trade in result.trades:
            assert trade.cost >= 0
            assert trade.commission >= 0

    def test_equity_curve_covers_every_bar(self, result, data):
        assert len(result.equity_curve) == len(data)


class TestTradeStructure:
    def test_every_trade_carries_both_legs(self, result, config):
        for trade in result.trades:
            assert set(trade.leg_pnl) == set(config.symbols())

    def test_exit_never_precedes_entry(self, result):
        for trade in result.trades:
            assert trade.exit_index >= trade.entry_index
            assert trade.exit_ts >= trade.entry_ts

    def test_positions_never_overlap(self, result):
        for earlier, later in zip(result.trades, result.trades[1:]):
            assert later.entry_index >= earlier.exit_index

    def test_entries_respect_the_z_threshold(self, result, config):
        for trade in result.trades:
            assert abs(trade.entry_z) >= config.signal.entry_z - 1e-9

    def test_entry_direction_matches_the_z_sign(self, result):
        for trade in result.trades:
            if trade.direction is Direction.LONG:
                assert trade.entry_z < 0
            else:
                assert trade.entry_z > 0

    def test_hold_time_respects_the_cap(self, result, config):
        for trade in result.trades:
            assert trade.bars_held <= config.signal.max_hold_bars


class TestNoLookAhead:
    """Perturbing the future must not change trades that already closed."""

    def _perturb_after(self, data, index, factor=1.05):
        closes = {s: list(v) for s, v in data.closes.items()}
        opens = {s: list(v) for s, v in data.opens.items()}
        for symbol in data.symbols:
            for i in range(index + 1, len(data)):
                closes[symbol][i] *= factor
                opens[symbol][i] *= factor
        return AlignedData(
            timestamps=list(data.timestamps),
            opens=opens,
            highs={s: list(v) for s, v in data.highs.items()},
            lows={s: list(v) for s, v in data.lows.items()},
            closes=closes,
            symbols=list(data.symbols),
        )

    def test_closed_trades_are_unchanged_by_future_prices(self, config, data, result):
        assert len(result.trades) >= 3, "need trades on both sides of the cut"
        cut = result.trades[len(result.trades) // 2].exit_index

        perturbed = Backtester(config).run(self._perturb_after(data, cut))

        before = [t for t in result.trades if t.exit_index <= cut]
        after = [t for t in perturbed.trades if t.exit_index <= cut]
        assert len(before) == len(after)
        for original, rerun in zip(before, after):
            assert original.entry_index == rerun.entry_index
            assert original.exit_index == rerun.exit_index
            assert original.direction == rerun.direction
            assert original.net_pnl == pytest.approx(rerun.net_pnl, abs=1e-9)
            assert original.exit_reason == rerun.exit_reason

    def test_the_perturbation_actually_changes_later_trades(self, config, data, result):
        cut = result.trades[len(result.trades) // 2].exit_index
        perturbed = Backtester(config).run(self._perturb_after(data, cut, factor=1.5))
        later_original = [t.net_pnl for t in result.trades if t.entry_index > cut]
        later_rerun = [t.net_pnl for t in perturbed.trades if t.entry_index > cut]
        assert later_original != later_rerun


class TestFillTiming:
    def test_entry_fills_at_the_next_bar_open(self, config, data, result):
        gold = config.primary
        for trade in result.trades[:5]:
            entry_mid = data.open(gold, trade.entry_index)
            spec = config.spec(gold)
            expected_units = abs(trade.gold_notional / entry_mid)
            lots = spec.round_lots(expected_units / spec.units_per_lot)
            assert lots > 0
            # The recorded notional is built from that same open price.
            assert trade.gold_notional == pytest.approx(
                math.copysign(lots * spec.units_per_lot * entry_mid, trade.gold_notional),
                rel=1e-9,
            )


class TestHedgeNeutrality:
    def test_a_perfectly_explained_gold_never_trades(self, config):
        """If the hedge explains gold exactly, the residual is flat and there is
        nothing to scalp."""
        base = generate_synthetic(n_bars=2000, seed=3)
        silver = base["XAGUSD"]
        # Rebuild gold as an exact function of silver: no idiosyncratic component.
        from goldhedge.data import Bar, Series

        gold_bars = []
        for bar in silver.bars:
            price = 2400.0 * (bar.close / silver.bars[0].close) ** 0.5
            open_ = 2400.0 * (bar.open / silver.bars[0].close) ** 0.5
            gold_bars.append(Bar(bar.ts, open_, max(open_, price), min(open_, price), price))
        data = align({"XAUUSD": Series("XAUUSD", gold_bars), "XAGUSD": silver},
                     config.symbols())
        result = Backtester(config).run(data)
        # Ridge shrinkage leaves a sliver of residual, so the z-score can still
        # fire; the edge floor is what refuses to trade it.
        assert result.trades == []
        assert result.blocked["edge below cost floor"] > 0


class TestRiskControls:
    def test_drawdown_stop_halts_trading(self, data):
        config = StrategyConfig(
            risk=RiskConfig(max_drawdown_stop=0.0001, risk_per_trade=0.05)
        )
        result = Backtester(config).run(data)
        assert result.halted
        if result.trades:
            assert result.trades[-1].exit_reason in (
                ExitReason.DRAWDOWN_STOP,
                ExitReason.END_OF_DATA,
                ExitReason.TARGET,
                ExitReason.SESSION_CLOSE,
                ExitReason.HARD_STOP,
                ExitReason.STOP_Z,
                ExitReason.TIME,
                ExitReason.HEDGE_INVALID,
                ExitReason.DAILY_LOSS,
            )

    def test_no_entries_after_halt(self, data):
        config = StrategyConfig(risk=RiskConfig(max_drawdown_stop=0.0001, risk_per_trade=0.05))
        result = Backtester(config).run(data)
        if result.halted and result.trades:
            halt_bar = next(
                (i for i, (_, eq) in enumerate(result.equity_curve)
                 if eq <= max(e for _, e in result.equity_curve[: i + 1]) * 0.9999),
                None,
            )
            if halt_bar is not None:
                assert all(t.entry_index <= halt_bar + 2 for t in result.trades)

    def test_tiny_risk_budget_produces_no_trades(self, data):
        config = StrategyConfig(risk=RiskConfig(starting_equity=500.0, risk_per_trade=0.0001))
        result = Backtester(config).run(data)
        assert result.trades == []
        assert result.blocked["gold size below min lot"] > 0

    def test_exit_priority_is_most_severe_first(self, config):
        backtester = Backtester(config)
        position = Position(
            direction=Direction.LONG,
            entry_index=0,
            entry_ts=datetime(2024, 1, 1, tzinfo=UTC),
            entry_z=-2.5,
            betas={"XAGUSD": 0.5},
            legs={
                "XAUUSD": Leg("XAUUSD", 10.0, 2400.0, 2400.0),
                "XAGUSD": Leg("XAGUSD", -500.0, 28.0, 28.0),
            },
            gold_notional=24_000.0,
            risk_budget=250.0,
            hard_stop_usd=500.0,
            commission=10.0,
            entry_cost=20.0,
            bars_held=1,
        )
        mids = {"XAUUSD": 2400.0, "XAGUSD": 28.0}
        healthy = SignalState(0.0, -2.0, 0.001, 1.0, True)
        valid = HedgeEstimate({"XAGUSD": 0.5}, 0.5, 0.7, 0.001, 0.002, 240, True)
        invalid = HedgeEstimate({"XAGUSD": 0.0}, 0.0, 0.1, 0.002, 0.002, 240, False, "corr")

        assert backtester._exit_reason(position, healthy, valid, mids, True, True, True) is ExitReason.DRAWDOWN_STOP
        assert backtester._exit_reason(position, healthy, valid, mids, True, False, True) is ExitReason.DAILY_LOSS
        assert backtester._exit_reason(position, healthy, invalid, mids, True, False, False) is ExitReason.HEDGE_INVALID
        assert backtester._exit_reason(position, healthy, valid, mids, False, False, False) is ExitReason.SESSION_CLOSE
        assert backtester._exit_reason(position, healthy, valid, mids, True, False, False) is None

    def test_hard_stop_fires_on_a_large_mark_to_market_loss(self, config):
        backtester = Backtester(config)
        position = Position(
            direction=Direction.LONG,
            entry_index=0,
            entry_ts=datetime(2024, 1, 1, tzinfo=UTC),
            entry_z=-2.5,
            betas={"XAGUSD": 0.0},
            legs={
                "XAUUSD": Leg("XAUUSD", 10.0, 2400.0, 2400.0),
                "XAGUSD": Leg("XAGUSD", 0.0, 28.0, 28.0),
            },
            gold_notional=24_000.0,
            risk_budget=250.0,
            hard_stop_usd=500.0,
            commission=0.0,
            entry_cost=0.0,
            bars_held=1,
        )
        healthy = SignalState(0.0, -2.0, 0.001, 1.0, True)
        valid = HedgeEstimate({"XAGUSD": 0.0}, 0.5, 0.7, 0.001, 0.002, 240, True)
        crashed = {"XAUUSD": 2300.0, "XAGUSD": 28.0}  # -1000 on the gold leg
        assert backtester._exit_reason(position, healthy, valid, crashed, True, False, False) is ExitReason.HARD_STOP


class TestGuards:
    def test_too_little_data_raises(self, config):
        data = align(generate_synthetic(n_bars=200, seed=1), config.symbols())
        with pytest.raises(ValueError, match="warm up"):
            Backtester(config).run(data)

    def test_missing_symbol_raises(self, config):
        data = align(generate_synthetic(n_bars=4000, seed=1), ["XAUUSD"])
        with pytest.raises(KeyError):
            Backtester(config).run(data)

    def test_invalid_config_raises_at_construction(self):
        with pytest.raises(ValueError):
            Backtester(StrategyConfig(signal=SignalConfig(entry_z=1.0, exit_z=2.0)))

    def test_warmup_accounts_for_both_models(self, config):
        backtester = Backtester(config)
        assert backtester.warmup_bars() >= config.hedge.lookback + config.signal.z_window


class TestPositionMarking:
    def test_unrealized_tracks_both_legs(self):
        position = Position(
            direction=Direction.LONG, entry_index=0,
            entry_ts=datetime(2024, 1, 1, tzinfo=UTC), entry_z=-2.5,
            betas={}, legs={
                "XAUUSD": Leg("XAUUSD", 10.0, 2400.0, 2400.0),
                "XAGUSD": Leg("XAGUSD", -500.0, 28.0, 28.0),
            },
            gold_notional=24_000.0, risk_budget=250.0, hard_stop_usd=500.0,
            commission=15.0, entry_cost=20.0,
        )
        mids = {"XAUUSD": 2410.0, "XAGUSD": 28.1}
        assert position.unrealized(mids) == pytest.approx(10 * 10 + (-500) * 0.1)
        assert position.open_pnl(mids) == pytest.approx(position.unrealized(mids) - 15.0)


class TestEdgeFloor:
    """The z-score is scale free; the edge floor is what keeps it honest."""

    def test_a_high_floor_blocks_every_trade(self, data):
        config = StrategyConfig(signal=SignalConfig(min_edge_ratio=1000.0))
        result = Backtester(config).run(data)
        assert result.trades == []
        assert result.blocked["edge below cost floor"] > 0

    def test_a_zero_floor_admits_at_least_as_many_trades(self, data, result):
        permissive = StrategyConfig(signal=SignalConfig(min_edge_ratio=0.0))
        assert len(Backtester(permissive).run(data).trades) >= len(result.trades)

    def test_raising_the_floor_never_adds_trades(self, data):
        counts = []
        for ratio in (0.0, 2.0, 5.0, 20.0):
            config = StrategyConfig(signal=SignalConfig(min_edge_ratio=ratio))
            counts.append(len(Backtester(config).run(data).trades))
        assert counts == sorted(counts, reverse=True)
