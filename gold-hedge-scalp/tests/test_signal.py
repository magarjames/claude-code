import pytest

from goldhedge.config import SignalConfig
from goldhedge.signal import (
    Direction,
    ExitReason,
    SignalEngine,
    SignalState,
    stop_distance_fraction,
)

CFG = SignalConfig(
    z_window=20,
    vol_ratio_window=40,
    entry_z=2.0,
    exit_z=0.3,
    stop_z=3.0,
    max_hold_bars=5,
    min_vol_ratio=0.0,
    max_vol_ratio=99.0,
)


def state(z, ready=True, vol_ratio=1.0, index_sd=0.001):
    return SignalState(
        residual_index=0.0, z=z, index_sd=index_sd, vol_ratio=vol_ratio, ready=ready
    )


def warm(engine, bars=60, amplitude=0.0001):
    result = None
    for i in range(bars):
        result = engine.update(amplitude * ((-1) ** i))
    return result


class TestEngineWarmup:
    def test_not_ready_before_z_window_fills(self):
        engine = SignalEngine(CFG)
        for _ in range(CFG.z_window - 1):
            result = engine.update(0.001)
        assert not result.ready
        assert "warming up" in result.reason

    def test_not_ready_before_vol_window_fills(self):
        engine = SignalEngine(CFG)
        for _ in range(CFG.z_window + 2):
            result = engine.update(0.0001 * ((-1) ** _))
        assert not result.ready
        assert "vol-window" in result.reason

    def test_ready_after_both_windows(self):
        assert warm(SignalEngine(CFG)).ready

    def test_flat_residual_never_becomes_ready(self):
        engine = SignalEngine(CFG)
        for _ in range(100):
            result = engine.update(0.0)
        assert not result.ready
        assert "flat" in result.reason

    def test_warmup_bars_reports_the_longer_window(self):
        assert SignalEngine(CFG).warmup_bars() == CFG.vol_ratio_window

    def test_reset_clears_state(self):
        engine = SignalEngine(CFG)
        warm(engine)
        engine.reset()
        assert engine.residual_index == 0.0
        assert not engine.update(0.001).ready


class TestResidualIndex:
    def test_index_accumulates_returns(self):
        engine = SignalEngine(CFG)
        engine.update(0.01)
        engine.update(-0.004)
        assert engine.residual_index == pytest.approx(0.006)

    def test_non_finite_returns_are_treated_as_zero(self):
        engine = SignalEngine(CFG)
        engine.update(0.01)
        engine.update(float("nan"))
        assert engine.residual_index == pytest.approx(0.01)

    def test_z_is_negative_after_a_drop(self):
        engine = SignalEngine(CFG)
        warm(engine)
        for _ in range(5):
            result = engine.update(-0.004)
        assert result.z < -1.5

    def test_z_is_positive_after_a_rally(self):
        engine = SignalEngine(CFG)
        warm(engine)
        for _ in range(5):
            result = engine.update(0.004)
        assert result.z > 1.5


class TestEntries:
    def test_drop_triggers_long(self):
        assert state(-2.5).entry_direction(CFG) is Direction.LONG

    def test_rally_triggers_short(self):
        assert state(2.5).entry_direction(CFG) is Direction.SHORT

    def test_inside_the_band_is_no_setup(self):
        assert state(1.0).entry_direction(CFG) is None

    def test_exactly_at_threshold_triggers(self):
        assert state(-2.0).entry_direction(CFG) is Direction.LONG

    def test_not_ready_blocks_entry(self):
        assert state(-3.0, ready=False).entry_direction(CFG) is None

    def test_volatility_below_band_blocks_entry(self):
        cfg = SignalConfig(min_vol_ratio=0.8, max_vol_ratio=1.2)
        assert state(-3.0, vol_ratio=0.5).entry_direction(cfg) is None

    def test_volatility_above_band_blocks_entry(self):
        cfg = SignalConfig(min_vol_ratio=0.8, max_vol_ratio=1.2)
        assert state(-3.0, vol_ratio=3.0).entry_direction(cfg) is None

    def test_volatility_inside_band_allows_entry(self):
        cfg = SignalConfig(entry_z=2.0, min_vol_ratio=0.8, max_vol_ratio=1.2)
        assert state(-3.0, vol_ratio=1.0).entry_direction(cfg) is Direction.LONG


class TestExits:
    @pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
    def test_reversion_to_the_mean_is_a_target(self, direction):
        z = -0.2 * direction.sign
        assert state(z).exit_reason(direction, 1, CFG) is ExitReason.TARGET

    @pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
    def test_further_divergence_is_a_stop(self, direction):
        z = -3.5 * direction.sign
        assert state(z).exit_reason(direction, 1, CFG) is ExitReason.STOP_Z

    @pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
    def test_holding_too_long_is_a_time_stop(self, direction):
        z = -1.5 * direction.sign
        assert state(z).exit_reason(direction, CFG.max_hold_bars, CFG) is ExitReason.TIME

    @pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
    def test_still_working_is_no_exit(self, direction):
        z = -1.5 * direction.sign
        assert state(z).exit_reason(direction, 1, CFG) is None

    def test_stop_takes_priority_over_time(self):
        assert state(-4.0).exit_reason(Direction.LONG, 99, CFG) is ExitReason.STOP_Z

    def test_long_and_short_are_mirror_images(self):
        for z in (-4.0, -2.0, -0.1, 0.1, 2.0, 4.0):
            long_exit = state(z).exit_reason(Direction.LONG, 1, CFG)
            short_exit = state(-z).exit_reason(Direction.SHORT, 1, CFG)
            assert long_exit == short_exit


class TestStopDistance:
    def test_scales_with_the_gap_to_the_stop(self):
        distance = stop_distance_fraction(-2.0, CFG, index_sd=0.002)
        assert distance == pytest.approx((3.0 - 2.0) * 0.002)

    def test_never_returns_a_nonpositive_distance(self):
        assert stop_distance_fraction(-5.0, CFG, index_sd=0.002) > 0

    def test_floors_the_z_gap(self):
        # An entry already past the stop still sizes off a quarter-sigma floor.
        assert stop_distance_fraction(-99.0, CFG, index_sd=0.002) == pytest.approx(0.25 * 0.002)

    def test_is_symmetric_in_entry_sign(self):
        assert stop_distance_fraction(-2.0, CFG, 0.002) == stop_distance_fraction(2.0, CFG, 0.002)


class TestDirection:
    def test_signs(self):
        assert Direction.LONG.sign == 1
        assert Direction.SHORT.sign == -1
