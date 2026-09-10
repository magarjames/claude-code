import pytest

from goldhedge.config import XAGUSD, XAUUSD, InstrumentSpec, RiskConfig
from goldhedge.costs import (
    close_fill,
    commission_usd,
    execute,
    fill_price,
    hedge_units,
    size_position,
)

SPEC = InstrumentSpec("T", units_per_lot=100.0, tick_size=0.01, spread=0.20,
                      commission_per_lot=6.0, slippage_ticks=1.0)
# cost per unit per side = 0.10 + 0.01 = 0.11


class TestFillPrices:
    def test_buying_pays_above_mid(self):
        assert fill_price(SPEC, 100.0, 1) == pytest.approx(100.11)

    def test_selling_receives_below_mid(self):
        assert fill_price(SPEC, 100.0, -1) == pytest.approx(99.89)

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            fill_price(SPEC, 100.0, 0)


class TestExecute:
    def test_snaps_units_to_the_lot_grid(self):
        fill = execute(SPEC, 237.0, 100.0)
        assert fill.lots == pytest.approx(2.37)
        assert fill.units == pytest.approx(237.0)

    def test_rounds_down_a_partial_lot(self):
        fill = execute(SPEC, 236.5, 100.0)
        assert fill.lots == pytest.approx(2.36)
        assert fill.units == pytest.approx(236.0)

    def test_below_min_lot_returns_none(self):
        assert execute(SPEC, 0.4, 100.0) is None

    def test_invalid_price_returns_none(self):
        assert execute(SPEC, 100.0, 0.0) is None

    def test_short_fills_below_mid(self):
        fill = execute(SPEC, -200.0, 100.0)
        assert fill.units == pytest.approx(-200.0)
        assert fill.fill_price == pytest.approx(99.89)

    def test_slippage_cost_scales_with_size(self):
        fill = execute(SPEC, 200.0, 100.0)
        assert fill.slippage_cost == pytest.approx(200 * 0.11)

    def test_notional_uses_mid_not_fill(self):
        fill = execute(SPEC, 200.0, 100.0)
        assert fill.notional == pytest.approx(20_000.0)


class TestCloseFill:
    def test_closing_a_long_sells(self):
        fill = close_fill(SPEC, 200.0, 105.0)
        assert fill.units == pytest.approx(-200.0)
        assert fill.fill_price == pytest.approx(104.89)

    def test_closing_a_short_buys(self):
        fill = close_fill(SPEC, -200.0, 105.0)
        assert fill.units == pytest.approx(200.0)
        assert fill.fill_price == pytest.approx(105.11)

    def test_always_closable_even_below_min_lot(self):
        assert close_fill(SPEC, 0.001, 100.0) is not None


class TestRoundTurnIdentity:
    """P&L from fill prices must equal mid-to-mid P&L minus both sides' costs."""

    @pytest.mark.parametrize("units", [200.0, -200.0])
    @pytest.mark.parametrize("exit_mid", [105.0, 95.0])
    def test_identity_holds(self, units, exit_mid):
        entry_mid = 100.0
        entry = execute(SPEC, units, entry_mid)
        exit_ = close_fill(SPEC, entry.units, exit_mid)
        pnl_from_fills = entry.units * (exit_.fill_price - entry.fill_price)
        gross_at_mid = entry.units * (exit_mid - entry_mid)
        total_slippage = entry.slippage_cost + exit_.slippage_cost
        assert pnl_from_fills == pytest.approx(gross_at_mid - total_slippage)

    def test_a_flat_market_round_turn_loses_exactly_the_spread(self):
        entry = execute(SPEC, 100.0, 100.0)
        exit_ = close_fill(SPEC, entry.units, 100.0)
        pnl = entry.units * (exit_.fill_price - entry.fill_price)
        assert pnl == pytest.approx(-2 * 100 * 0.11)


class TestCommission:
    def test_scales_with_lots(self):
        assert commission_usd(SPEC, 200.0) == pytest.approx(2 * 6.0)

    def test_is_sign_independent(self):
        assert commission_usd(SPEC, -200.0) == commission_usd(SPEC, 200.0)

    def test_zero_commission_spec(self):
        spec = InstrumentSpec("Z", 100.0, 0.01, 0.1, commission_per_lot=0.0)
        assert commission_usd(spec, 500.0) == 0.0


class TestSizing:
    def test_risk_budget_matches_stop_distance(self):
        risk = RiskConfig(starting_equity=100_000, risk_per_trade=0.01)
        result = size_position(100_000, 2000.0, stop_fraction=0.005, risk=risk, direction_sign=1)
        # 1% of 100k = 1000 risked; a 0.5% stop implies 200k notional.
        assert result.gold_notional == pytest.approx(200_000.0)
        assert result.risk_budget == pytest.approx(1000.0)

    def test_a_tighter_stop_sizes_larger(self):
        risk = RiskConfig()
        wide = size_position(100_000, 2000.0, 0.01, risk, 1).gold_notional
        tight = size_position(100_000, 2000.0, 0.001, risk, 1).gold_notional
        assert tight > wide

    def test_leverage_cap_binds(self):
        risk = RiskConfig(max_gross_leverage=2.0)
        result = size_position(100_000, 2000.0, 0.00001, risk, 1)
        assert result.gold_notional == pytest.approx(200_000.0)
        assert result.capped_by == "gross leverage"

    def test_short_direction_is_negative(self):
        result = size_position(100_000, 2000.0, 0.005, RiskConfig(), -1)
        assert result.gold_notional < 0
        assert result.gold_units < 0

    def test_units_match_notional_over_price(self):
        result = size_position(100_000, 2000.0, 0.005, RiskConfig(), 1)
        assert result.gold_units == pytest.approx(result.gold_notional / 2000.0)

    def test_hard_stop_is_a_multiple_of_risk_budget(self):
        risk = RiskConfig(risk_per_trade=0.01, hard_stop_multiple=3.0)
        result = size_position(100_000, 2000.0, 0.005, risk, 1)
        assert result.hard_stop_usd == pytest.approx(3.0 * result.risk_budget)

    @pytest.mark.parametrize("equity,price,stop", [(0, 2000, 0.005), (100, 0, 0.005), (100, 2000, 0)])
    def test_invalid_inputs_size_to_zero(self, equity, price, stop):
        result = size_position(equity, price, stop, RiskConfig(), 1)
        assert result.gold_units == 0.0
        assert result.capped_by == "invalid inputs"


class TestHedgeUnits:
    def test_hedge_notional_is_minus_beta_times_gold(self):
        units = hedge_units(100_000.0, {"H": 0.5}, {"H": 25.0})
        assert units["H"] * 25.0 == pytest.approx(-50_000.0)

    def test_short_gold_flips_the_hedge(self):
        units = hedge_units(-100_000.0, {"H": 0.5}, {"H": 25.0})
        assert units["H"] * 25.0 == pytest.approx(50_000.0)

    def test_negative_beta_hedges_the_same_way(self):
        units = hedge_units(100_000.0, {"H": -0.4}, {"H": 100.0})
        assert units["H"] * 100.0 == pytest.approx(40_000.0)

    def test_zero_beta_means_no_hedge(self):
        assert hedge_units(100_000.0, {"H": 0.0}, {"H": 25.0})["H"] == 0.0

    def test_missing_price_means_no_hedge(self):
        assert hedge_units(100_000.0, {"H": 0.5}, {})["H"] == 0.0

    def test_the_basket_isolates_the_residual(self):
        """Gold P&L plus hedge P&L must equal notional times the residual return."""
        gold_notional, beta, hedge_price = 100_000.0, 0.6, 28.0
        units = hedge_units(gold_notional, {"H": beta}, {"H": hedge_price})["H"]
        gold_return, hedge_return = 0.004, 0.005

        gold_pnl = gold_notional * gold_return
        hedge_pnl = units * hedge_price * hedge_return
        residual = gold_return - beta * hedge_return

        assert gold_pnl + hedge_pnl == pytest.approx(gold_notional * residual)

    def test_multiple_hedges_each_neutralize(self):
        units = hedge_units(100_000.0, {"A": 0.5, "B": -0.2}, {"A": 25.0, "B": 100.0})
        assert units["A"] * 25.0 == pytest.approx(-50_000.0)
        assert units["B"] * 100.0 == pytest.approx(20_000.0)


class TestRealSpecs:
    def test_silver_costs_far_more_than_gold_per_notional(self):
        """The premise behind the strategy's wide entry threshold."""
        gold_bps = 2 * XAUUSD.cost_per_unit_per_side() / 2400.0 * 1e4
        silver_bps = 2 * XAGUSD.cost_per_unit_per_side() / 28.0 * 1e4
        assert silver_bps > 5 * gold_bps


class TestAccountViability:
    """Lot granularity, not signal quality, is what locks out a small account."""

    def _config(self, equity, specs=None):
        from goldhedge.config import RiskConfig, StrategyConfig

        kwargs = {"risk": RiskConfig(starting_equity=equity)}
        if specs is not None:
            kwargs["specs"] = specs
        return StrategyConfig(**kwargs)

    def test_a_small_account_cannot_trade(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert not check.tradable
        assert check.minimum_viable_equity > 1000.0

    def test_a_large_account_can(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(200_000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert check.tradable

    def test_the_minimum_lot_hedge_is_flagged_as_unreachable(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert check.hedge_detail["XAGUSD"]["reachable_at_min_gold"] == 0.0
        assert any("cannot be hedged" in note for note in check.notes)

    def test_micro_lots_lower_the_minimum_by_roughly_ten_times(self):
        from goldhedge.config import micro_lot_specs
        from goldhedge.costs import check_account_viability

        standard = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        micro = check_account_viability(
            self._config(1000.0, micro_lot_specs()), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert micro.minimum_viable_equity < standard.minimum_viable_equity / 5

    def test_leverage_is_reported_against_equity(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert check.min_gold_notional == pytest.approx(3600.0)
        assert check.min_gold_leverage == pytest.approx(3.6)

    def test_a_looser_risk_budget_lowers_the_minimum(self):
        from goldhedge.config import RiskConfig, StrategyConfig
        from goldhedge.costs import check_account_viability

        tight = check_account_viability(
            StrategyConfig(risk=RiskConfig(starting_equity=1000.0, risk_per_trade=0.0025)),
            3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5},
        )
        loose = check_account_viability(
            StrategyConfig(risk=RiskConfig(starting_equity=1000.0, risk_per_trade=0.01)),
            3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5},
        )
        assert loose.minimum_viable_equity < tight.minimum_viable_equity

    def test_zero_beta_hedge_is_skipped(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.0}
        )
        assert "XAGUSD" not in check.hedge_detail

    def test_binding_constraint_is_named(self):
        from goldhedge.costs import check_account_viability

        check = check_account_viability(
            self._config(1000.0), 3600.0, {"XAGUSD": 41.0}, {"XAGUSD": 0.5}
        )
        assert check.binding_constraint in ("risk per trade", "gross leverage")


class TestMicroLotSpecs:
    def test_lowers_min_lot_and_step(self):
        from goldhedge.config import micro_lot_specs

        specs = micro_lot_specs()
        assert specs["XAUUSD"].min_lot == 0.001
        assert specs["XAUUSD"].lot_step == 0.001

    def test_leaves_contract_size_and_spread_alone(self):
        from goldhedge.config import DEFAULT_SPECS, micro_lot_specs

        specs = micro_lot_specs()
        assert specs["XAUUSD"].units_per_lot == DEFAULT_SPECS["XAUUSD"].units_per_lot
        assert specs["XAUUSD"].spread == DEFAULT_SPECS["XAUUSD"].spread

    def test_does_not_mutate_the_defaults(self):
        from goldhedge.config import DEFAULT_SPECS, micro_lot_specs

        micro_lot_specs()
        assert DEFAULT_SPECS["XAUUSD"].min_lot == 0.01

    def test_enables_a_position_the_standard_grid_refuses(self):
        from goldhedge.config import micro_lot_specs
        from goldhedge.costs import execute

        assert execute(XAUUSD, 0.3, 3600.0) is None
        assert execute(micro_lot_specs()["XAUUSD"], 0.3, 3600.0) is not None
