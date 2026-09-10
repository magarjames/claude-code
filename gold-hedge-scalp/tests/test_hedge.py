import math
import random

import pytest

from goldhedge.config import HedgeConfig
from goldhedge.hedge import HedgeModel, residual_return, solve_symmetric


def build_returns(beta, n=600, noise=0.0002, seed=1):
    """gold = beta * hedge + noise, with a leading zero so indices align."""
    rng = random.Random(seed)
    hedge = [rng.gauss(0, 0.001) for _ in range(n)]
    gold = [beta * h + rng.gauss(0, noise) for h in hedge]
    return [0.0] + gold, [0.0] + hedge


class TestSolver:
    def test_solves_a_known_system(self):
        solution = solve_symmetric([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0])
        assert solution == pytest.approx([1 / 11, 7 / 11])

    def test_returns_none_when_singular(self):
        assert solve_symmetric([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) is None

    def test_handles_pivoting(self):
        solution = solve_symmetric([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0])
        assert solution == pytest.approx([3.0, 2.0])

    def test_empty_system(self):
        assert solve_symmetric([], []) == []


class TestBetaEstimation:
    def test_recovers_a_known_beta(self):
        gold, hedge = build_returns(0.6)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert estimate.valid
        assert estimate.betas["H"] == pytest.approx(0.6, abs=0.02)

    def test_recovers_a_negative_beta(self):
        gold, hedge = build_returns(-0.8)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert estimate.betas["H"] == pytest.approx(-0.8, abs=0.02)

    def test_high_correlation_gives_high_r_squared(self):
        gold, hedge = build_returns(0.6, noise=1e-6)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert estimate.r_squared > 0.99
        assert estimate.hedge_effectiveness() > 0.99

    def test_uncorrelated_hedge_is_rejected_and_zeroed(self):
        rng = random.Random(5)
        gold = [0.0] + [rng.gauss(0, 0.001) for _ in range(600)]
        hedge = [0.0] + [rng.gauss(0, 0.001) for _ in range(600)]
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert not estimate.valid
        assert "correlation" in estimate.reason
        assert estimate.betas["H"] == 0.0

    def test_beta_is_clamped(self):
        gold, hedge = build_returns(3.0)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None, max_abs_beta=1.0), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert estimate.betas["H"] == pytest.approx(1.0)

    def test_insufficient_history_is_invalid(self):
        gold, hedge = build_returns(0.6, n=100)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 50)
        assert not estimate.valid
        assert estimate.reason == "insufficient history"

    def test_flat_market_is_invalid(self):
        flat = [0.0] * 600
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(flat, {"H": flat}, 550)
        assert not estimate.valid

    def test_two_hedges_recover_both_betas(self):
        rng = random.Random(11)
        n = 800
        h1 = [rng.gauss(0, 0.001) for _ in range(n)]
        h2 = [rng.gauss(0, 0.001) for _ in range(n)]
        gold = [0.5 * a + 0.3 * b + rng.gauss(0, 5e-5) for a, b in zip(h1, h2)]
        model = HedgeModel(HedgeConfig(lookback=700, half_life=None), ["A", "B"])
        estimate = model.estimate(
            [0.0] + gold, {"A": [0.0] + h1, "B": [0.0] + h2}, 750
        )
        assert estimate.betas["A"] == pytest.approx(0.5, abs=0.03)
        assert estimate.betas["B"] == pytest.approx(0.3, abs=0.03)

    def test_collinear_hedges_stay_solvable_via_ridge(self):
        rng = random.Random(13)
        n = 700
        h1 = [rng.gauss(0, 0.001) for _ in range(n)]
        h2 = [x + rng.gauss(0, 1e-9) for x in h1]  # essentially identical
        gold = [0.4 * x + rng.gauss(0, 1e-4) for x in h1]
        model = HedgeModel(HedgeConfig(lookback=600, half_life=None, ridge=1e-3), ["A", "B"])
        estimate = model.estimate([0.0] + gold, {"A": [0.0] + h1, "B": [0.0] + h2}, 650)
        assert estimate.valid
        combined = estimate.betas["A"] + estimate.betas["B"]
        assert combined == pytest.approx(0.4, abs=0.05)

    def test_residual_vol_is_below_primary_vol_when_hedged(self):
        gold, hedge = build_returns(0.6)
        model = HedgeModel(HedgeConfig(lookback=500, half_life=None), ["H"])
        estimate = model.estimate(gold, {"H": hedge}, 550)
        assert estimate.residual_vol < estimate.primary_vol
        assert 0.0 <= estimate.hedge_effectiveness() <= 1.0


class TestWeights:
    def test_equal_weights_when_no_half_life(self):
        weights = HedgeModel._build_weights(5, None)
        assert weights == [1.0] * 5

    def test_newest_bar_has_unit_weight(self):
        weights = HedgeModel._build_weights(10, 3.0)
        assert weights[-1] == pytest.approx(1.0)

    def test_weights_increase_toward_the_present(self):
        weights = HedgeModel._build_weights(10, 3.0)
        assert all(weights[i] < weights[i + 1] for i in range(len(weights) - 1))

    def test_half_life_halves_weight(self):
        weights = HedgeModel._build_weights(11, 5.0)
        assert weights[-6] == pytest.approx(0.5, abs=1e-9)

    def test_ewma_tracks_a_regime_change_faster(self):
        rng = random.Random(21)
        n = 400
        hedge = [rng.gauss(0, 0.001) for _ in range(n)]
        # Beta flips from 0.2 to 1.0 halfway through the window.
        gold = [
            (0.2 if i < n // 2 else 1.0) * h + rng.gauss(0, 2e-5)
            for i, h in enumerate(hedge)
        ]
        gold, hedge = [0.0] + gold, [0.0] + hedge
        slow = HedgeModel(HedgeConfig(lookback=400, half_life=None), ["H"])
        fast = HedgeModel(HedgeConfig(lookback=400, half_life=20.0), ["H"])
        slow_beta = slow.estimate(gold, {"H": hedge}, 400).betas["H"]
        fast_beta = fast.estimate(gold, {"H": hedge}, 400).betas["H"]
        assert abs(fast_beta - 1.0) < abs(slow_beta - 1.0)

    def test_rejects_empty_hedge_list(self):
        with pytest.raises(ValueError):
            HedgeModel(HedgeConfig(), [])


class TestResidualReturn:
    def test_subtracts_the_hedge_component(self):
        assert residual_return(0.01, {"H": 0.008}, {"H": 0.5}) == pytest.approx(0.006)

    def test_no_betas_leaves_the_return_untouched(self):
        assert residual_return(0.01, {"H": 0.008}, {}) == 0.01

    def test_handles_multiple_hedges(self):
        value = residual_return(0.01, {"A": 0.004, "B": -0.002}, {"A": 0.5, "B": 1.0})
        assert value == pytest.approx(0.01 - 0.002 + 0.002)

    def test_missing_hedge_return_treated_as_zero(self):
        assert residual_return(0.01, {}, {"H": 0.5}) == 0.01
