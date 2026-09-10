import math
from datetime import datetime, timedelta, timezone

import pytest

from goldhedge.config import StrategyConfig
from goldhedge.data import align, generate_synthetic
from goldhedge.engine import Backtester
from goldhedge.metrics import (
    evaluate,
    format_report,
    max_drawdown,
    periods_per_year,
    sharpe_ratio,
)

UTC = timezone.utc


@pytest.fixture(scope="module")
def result():
    config = StrategyConfig()
    data = align(generate_synthetic(n_bars=4000, seed=7), config.symbols())
    return Backtester(config).run(data)


class TestMaxDrawdown:
    def test_monotonic_rise_has_no_drawdown(self):
        assert max_drawdown([100, 110, 120]) == (0.0, 0.0)

    def test_computes_peak_to_trough(self):
        absolute, fraction = max_drawdown([100, 120, 90, 130])
        assert absolute == pytest.approx(30.0)
        assert fraction == pytest.approx(0.25)

    def test_uses_the_worst_of_several_drawdowns(self):
        absolute, _ = max_drawdown([100, 90, 100, 50, 100])
        assert absolute == pytest.approx(50.0)

    def test_empty_curve(self):
        assert max_drawdown([]) == (0.0, 0.0)

    def test_single_point(self):
        assert max_drawdown([100]) == (0.0, 0.0)


class TestSharpe:
    def test_zero_when_flat(self):
        assert sharpe_ratio([100.0] * 50, 252) == 0.0

    def test_positive_for_a_rising_curve(self):
        curve = [100.0 * (1.001**i) for i in range(200)]
        assert sharpe_ratio(curve, 252) > 0

    def test_negative_for_a_falling_curve(self):
        curve = [100.0 * (0.999**i) for i in range(200)]
        assert sharpe_ratio(curve, 252) < 0

    def test_zero_for_too_few_points(self):
        assert sharpe_ratio([100.0, 101.0], 252) == 0.0

    def test_zero_periods_gives_zero(self):
        assert sharpe_ratio([100.0, 101.0, 102.0], 0) == 0.0

    def test_scales_with_annualization(self):
        curve = [100.0 * (1.0 + 0.001 * ((-1) ** i) + 0.0005) for i in range(100)]
        low = abs(sharpe_ratio(curve, 100))
        high = abs(sharpe_ratio(curve, 400))
        assert high == pytest.approx(low * 2, rel=1e-6)


class TestPeriodsPerYear:
    def test_derives_from_the_data_span(self, result):
        periods = periods_per_year(result)
        # 5-minute bars, weekends skipped: roughly 75k-110k bars a year.
        assert 50_000 < periods < 130_000

    def test_zero_for_a_degenerate_curve(self, result):
        from goldhedge.engine import BacktestResult

        empty = BacktestResult(
            config=result.config, trades=[], equity_curve=[],
            starting_equity=1.0, ending_equity=1.0, bars=0, bar_seconds=0.0,
        )
        assert periods_per_year(empty) == 0.0


class TestEvaluate:
    def test_counts_reconcile(self, result):
        perf = evaluate(result)
        assert perf.wins + perf.losses == perf.trades
        assert perf.win_rate == pytest.approx(perf.wins / perf.trades)

    def test_net_pnl_matches_equity_change(self, result):
        perf = evaluate(result)
        assert perf.net_pnl == pytest.approx(perf.ending_equity - perf.starting_equity)

    def test_expectancy_is_mean_trade_pnl(self, result):
        perf = evaluate(result)
        mean = sum(t.net_pnl for t in result.trades) / len(result.trades)
        assert perf.expectancy == pytest.approx(mean)

    def test_cost_decomposition_reconciles(self, result):
        costs = evaluate(result).costs
        assert costs.net_pnl == pytest.approx(
            costs.gross_pnl
            - costs.spread_and_slippage
            - costs.commission
            + costs.financing
        )

    def test_leg_pnl_sums_to_net_plus_commission(self, result):
        costs = evaluate(result).costs
        assert sum(costs.leg_costs.values()) == pytest.approx(
            costs.net_pnl + costs.commission - costs.financing, abs=1e-6
        )

    def test_profit_factor_is_positive_when_profitable(self, result):
        perf = evaluate(result)
        if perf.net_pnl > 0:
            assert perf.profit_factor > 1.0

    def test_exposure_is_a_fraction(self, result):
        assert 0.0 <= evaluate(result).exposure <= 1.0

    def test_hedge_effectiveness_is_a_fraction(self, result):
        perf = evaluate(result)
        assert 0.0 <= perf.fit_hedge_effectiveness <= 1.0
        assert perf.realized_hedge_effectiveness <= 1.0

    def test_survives_costs_flag_matches_net(self, result):
        costs = evaluate(result).costs
        assert costs.survives_costs == (costs.net_pnl > 0)

    def test_avg_cost_bps_is_positive(self, result):
        assert evaluate(result).costs.avg_cost_bps > 0


class TestEmptyBacktest:
    def test_evaluate_handles_no_trades(self, result):
        from goldhedge.engine import BacktestResult

        empty = BacktestResult(
            config=result.config, trades=[],
            equity_curve=[(datetime(2024, 1, 1, tzinfo=UTC), 100_000.0),
                          (datetime(2024, 1, 2, tzinfo=UTC), 100_000.0)],
            starting_equity=100_000.0, ending_equity=100_000.0,
            bars=2, bar_seconds=300.0,
        )
        perf = evaluate(empty)
        assert perf.trades == 0
        assert perf.win_rate == 0.0
        assert perf.expectancy == 0.0
        assert perf.net_pnl == 0.0
        assert perf.profit_factor == 0.0

    def test_report_renders_with_no_trades(self, result):
        from goldhedge.engine import BacktestResult

        empty = BacktestResult(
            config=result.config, trades=[],
            equity_curve=[(datetime(2024, 1, 1, tzinfo=UTC), 100_000.0)],
            starting_equity=100_000.0, ending_equity=100_000.0,
            bars=1, bar_seconds=300.0,
        )
        assert "Count" in format_report(empty)


class TestReport:
    def test_contains_the_headline_sections(self, result):
        report = format_report(result)
        for section in ("RESULT", "TRADES", "COSTS", "HEDGE"):
            assert section in report

    def test_names_both_instruments(self, result):
        report = format_report(result)
        assert "XAUUSD" in report
        assert "XAGUSD" in report

    def test_custom_title_is_used(self, result):
        assert "My Title" in format_report(result, "My Title")

    def test_report_is_plain_text(self, result):
        report = format_report(result)
        assert report.strip()
        assert all(len(line) < 200 for line in report.splitlines())
