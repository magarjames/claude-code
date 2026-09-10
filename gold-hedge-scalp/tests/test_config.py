import json

import pytest

from goldhedge.config import (
    XAUUSD,
    HedgeConfig,
    InstrumentSpec,
    RiskConfig,
    SignalConfig,
    StrategyConfig,
)


def test_default_config_is_valid():
    StrategyConfig().validate()


def test_primary_cannot_be_its_own_hedge():
    config = StrategyConfig(primary="XAUUSD", hedges=["XAUUSD"])
    with pytest.raises(ValueError, match="cannot also be a hedge"):
        config.validate()


def test_duplicate_hedges_rejected():
    config = StrategyConfig(hedges=["XAGUSD", "XAGUSD"])
    with pytest.raises(ValueError, match="duplicate"):
        config.validate()


def test_empty_hedges_rejected():
    with pytest.raises(ValueError, match="at least one hedge"):
        StrategyConfig(hedges=[]).validate()


def test_unknown_symbol_has_no_spec():
    config = StrategyConfig(hedges=["NOPE"])
    with pytest.raises(KeyError, match="NOPE"):
        config.validate()


@pytest.mark.parametrize(
    "signal_kwargs, message",
    [
        ({"entry_z": 1.0, "exit_z": 1.0}, "entry_z must exceed"),
        ({"entry_z": 2.0, "stop_z": 1.5}, "stop_z must exceed"),
        ({"z_window": 3}, "z_window"),
        ({"max_hold_bars": 0}, "max_hold_bars"),
        ({"min_vol_ratio": 3.0, "max_vol_ratio": 1.0}, "vol ratio band"),
    ],
)
def test_signal_validation(signal_kwargs, message):
    config = StrategyConfig(signal=SignalConfig(**signal_kwargs))
    with pytest.raises(ValueError, match=message):
        config.validate()


@pytest.mark.parametrize(
    "risk_kwargs, message",
    [
        ({"risk_per_trade": 0.0}, "risk_per_trade"),
        ({"risk_per_trade": 1.5}, "risk_per_trade"),
        ({"starting_equity": 0.0}, "starting_equity"),
        ({"max_gross_leverage": -1.0}, "max_gross_leverage"),
        ({"daily_loss_limit": 0.0}, "daily_loss_limit"),
        ({"hard_stop_multiple": 0.5}, "hard_stop_multiple"),
    ],
)
def test_risk_validation(risk_kwargs, message):
    config = StrategyConfig(risk=RiskConfig(**risk_kwargs))
    with pytest.raises(ValueError, match=message):
        config.validate()


def test_hedge_validation():
    with pytest.raises(ValueError, match="lookback"):
        StrategyConfig(hedge=HedgeConfig(lookback=5)).validate()
    with pytest.raises(ValueError, match="min_abs_corr"):
        StrategyConfig(hedge=HedgeConfig(min_abs_corr=1.5)).validate()


def test_with_overrides_is_non_mutating():
    base = StrategyConfig()
    tweaked = base.with_overrides(**{"signal.entry_z": 3.0, "risk.risk_per_trade": 0.01})
    assert tweaked.signal.entry_z == 3.0
    assert tweaked.risk.risk_per_trade == 0.01
    assert base.signal.entry_z == StrategyConfig().signal.entry_z
    assert base.risk.risk_per_trade == StrategyConfig().risk.risk_per_trade


def test_with_overrides_rejects_unknown_keys():
    with pytest.raises(KeyError):
        StrategyConfig().with_overrides(**{"signal.nonesuch": 1})
    with pytest.raises(KeyError):
        StrategyConfig().with_overrides(**{"nogroup.field": 1})


def test_json_roundtrip_preserves_everything():
    original = StrategyConfig().with_overrides(
        **{"signal.entry_z": 2.75, "hedge.half_life": 30.0, "hedges": ["XAGUSD", "DXY"]}
    )
    restored = StrategyConfig.from_dict(json.loads(original.to_json()))
    assert restored.signal.entry_z == 2.75
    assert restored.hedge.half_life == 30.0
    assert restored.hedges == ["XAGUSD", "DXY"]
    assert restored.spec("XAGUSD").spread == original.spec("XAGUSD").spread
    assert restored.session.weekdays == original.session.weekdays


class TestLotRounding:
    def test_rounds_down_to_lot_step(self):
        assert XAUUSD.round_lots(0.237) == pytest.approx(0.23)

    def test_below_min_lot_is_zero(self):
        assert XAUUSD.round_lots(0.004) == 0.0

    def test_preserves_sign(self):
        assert XAUUSD.round_lots(-1.267) == pytest.approx(-1.26)

    def test_clamps_to_max_lot(self):
        spec = InstrumentSpec("X", 100.0, 0.01, 0.1, max_lot=5.0)
        assert spec.round_lots(9.0) == pytest.approx(5.0)

    def test_cost_per_side_combines_half_spread_and_slippage(self):
        spec = InstrumentSpec("X", 100.0, tick_size=0.01, spread=0.20, slippage_ticks=2.0)
        assert spec.cost_per_unit_per_side() == pytest.approx(0.10 + 0.02)


class TestLotRoundingFloatingPoint:
    """0.29 / 0.01 is 28.999999999999996 in binary floating point."""

    @pytest.mark.parametrize("lots", [0.29, 0.07, 0.14, 0.28, 0.56, 1.13, 2.29])
    def test_exact_lot_sizes_survive_rounding(self, lots):
        assert XAUUSD.round_lots(lots) == pytest.approx(lots)

    def test_round_trip_through_units_is_stable(self):
        for lots in (0.29, 1.07, 3.13):
            units = lots * XAUUSD.units_per_lot
            assert XAUUSD.round_lots(units / XAUUSD.units_per_lot) == pytest.approx(lots)

    def test_still_rounds_genuine_partials_down(self):
        assert XAUUSD.round_lots(0.2999) == pytest.approx(0.29)
        assert XAUUSD.round_lots(0.2901) == pytest.approx(0.29)

    def test_min_edge_ratio_validates(self):
        config = StrategyConfig(signal=SignalConfig(min_edge_ratio=-1.0))
        with pytest.raises(ValueError, match="min_edge_ratio"):
            config.validate()
