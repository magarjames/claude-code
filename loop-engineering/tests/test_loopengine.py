"""Tests for the loop engine.

The interesting ones are the negative controls: a signal that only works because
it was fitted must be *rejected*. A loop that never rejects anything is the
failure mode this whole design exists to prevent.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loopengine import (  # noqa: E402
    Genome,
    LoopConfig,
    Term,
    Thresholds,
    analyse_decay,
    backtest,
    diagnose,
    out_of_sample_gate,
    refine,
    run_loop,
    split_panel,
    synthetic_market,
)
from loopengine.backtest import daily_ic  # noqa: E402
from loopengine.data import load_csv  # noqa: E402
from loopengine.decay import fit_half_life  # noqa: E402
from loopengine.features import (  # noqa: E402
    rolling_mean,
    rolling_std,
    rolling_sum,
    spearman,
    xs_zscore,
)
from loopengine.loop import score_variant  # noqa: E402
from loopengine.report import render_console, render_html  # noqa: E402
from loopengine.strategy import build_positions, build_signal  # noqa: E402

# One small market shared by the whole module: the loop is deterministic, so
# rebuilding it per test would only cost time.
PANEL = synthetic_market(n_days=900, n_assets=24, seed=3)
SPLITS = split_panel(PANEL)

TRAP = Genome(terms=(Term("rev", 1, 1.0),), smooth=1)
SLOW = Genome(terms=(Term("lowvol", 60, 0.6), Term("mom", 40, 0.4)), smooth=3)


class TestFeatures(unittest.TestCase):
    def test_rolling_sum_ends_on_the_current_row(self):
        panel = np.arange(12, dtype=float).reshape(6, 2)
        out = rolling_sum(panel, 2)
        self.assertTrue(np.isnan(out[0]).all())  # no full window yet
        np.testing.assert_allclose(out[1], panel[0] + panel[1])
        np.testing.assert_allclose(out[5], panel[4] + panel[5])

    def test_rolling_std_ends_on_the_current_row(self):
        panel = np.array([[1.0], [3.0], [100.0], [5.0]])
        out = rolling_std(panel, 2)
        np.testing.assert_allclose(out[1], np.std([1.0, 3.0]))
        np.testing.assert_allclose(out[2], np.std([3.0, 100.0]))

    def test_features_never_see_the_future(self):
        """Changing a future row must not change any earlier feature value."""
        rng = np.random.default_rng(0)
        panel = rng.normal(size=(40, 3))
        tampered = panel.copy()
        tampered[30:] += 5.0
        for fn in (rolling_sum, rolling_std, rolling_mean):
            base, alt = fn(panel, 5), fn(tampered, 5)
            np.testing.assert_allclose(base[:30], alt[:30], equal_nan=True)

    def test_xs_zscore_normalises_each_row(self):
        z = xs_zscore(np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]))
        np.testing.assert_allclose(z.mean(axis=1), [0, 0], atol=1e-12)
        np.testing.assert_allclose(z[0], z[1])  # scale-free

    def test_spearman_is_rank_based(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(spearman(a, a**3), 1.0, places=9)
        self.assertAlmostEqual(spearman(a, -a), -1.0, places=9)


class TestData(unittest.TestCase):
    def test_synthetic_is_deterministic(self):
        a = synthetic_market(n_days=200, n_assets=6, seed=5)
        b = synthetic_market(n_days=200, n_assets=6, seed=5)
        np.testing.assert_allclose(a.returns, b.returns)
        self.assertFalse(
            np.allclose(a.returns, synthetic_market(n_days=200, n_assets=6, seed=6).returns)
        )

    def test_holdout_is_chronologically_last(self):
        self.assertGreater(SPLITS.holdout.dates[0], SPLITS.validation.dates[0])
        self.assertEqual(SPLITS.holdout.dates[-1], PANEL.dates[-1])
        # Overlap exists only as warmup history, never as scored rows.
        scored_holdout = SPLITS.holdout.dates[SPLITS.holdout.score_from]
        self.assertGreater(scored_holdout, SPLITS.validation.dates[-1])

    def test_csv_round_trip(self):
        import csv
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prices.csv"
            with path.open("w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["date", "ticker", "close"])
                for i in range(5):
                    for t in ("AAA", "BBB"):
                        writer.writerow([f"2024-01-0{i + 1}", t, 100 + i])
            panel = load_csv(path)
        self.assertEqual(panel.tickers, ["AAA", "BBB"])
        self.assertEqual(len(panel), 5)
        np.testing.assert_allclose(panel.returns[0], [0.0, 0.0])


class TestBacktest(unittest.TestCase):
    def test_perfect_foresight_scores_high(self):
        panel = SPLITS.train
        signal = np.zeros_like(panel.returns)
        signal[:-1] = panel.returns[1:]  # tomorrow's return, cheating on purpose
        ic = daily_ic(signal, panel.returns, panel.score_from)
        self.assertGreater(np.nanmean(ic), 0.9)

    def test_random_signal_has_no_edge(self):
        rng = np.random.default_rng(0)
        panel = SPLITS.train
        ic = daily_ic(
            rng.normal(size=panel.returns.shape), panel.returns, panel.score_from
        )
        self.assertLess(abs(float(np.nanmean(ic))), 0.05)

    def test_costs_reduce_pnl(self):
        cheap = backtest(SLOW, SPLITS.train, cost_bps=0.0)
        pricey = backtest(SLOW, SPLITS.train, cost_bps=50.0)
        self.assertGreater(cheap.total_return, pricey.total_return)

    def test_positions_are_dollar_neutral(self):
        pos = build_positions(build_signal(SLOW, SPLITS.train))
        gross = np.abs(pos).sum(axis=1)
        live = gross > 1e-9
        np.testing.assert_allclose(pos.sum(axis=1)[live], 0.0, atol=1e-9)
        np.testing.assert_allclose(gross[live], 1.0, atol=1e-9)


class TestDecay(unittest.TestCase):
    def test_fit_recovers_known_half_life(self):
        horizons = np.array([1, 2, 3, 5, 8, 13, 21, 34, 50], dtype=float)
        tau = 14.4  # half-life of 10 days
        ics = 0.05 * np.exp(-(horizons - 1) / tau)
        self.assertAlmostEqual(fit_half_life(horizons, ics), 10.0, delta=0.6)

    def test_flat_signal_has_no_half_life(self):
        horizons = np.array([1, 2, 3, 5], dtype=float)
        self.assertEqual(fit_half_life(horizons, np.zeros(4)), 0.0)

    def test_one_day_reversal_trap_is_rejected(self):
        """The trap pays only at horizon 1 — that is a fee generator, not an edge."""
        rng = np.random.default_rng(1)
        trap = analyse_decay(TRAP, SPLITS.train, rng)
        slow = analyse_decay(SLOW, SPLITS.train, rng)
        self.assertLess(trap.half_life, 5.0)
        self.assertFalse(trap.survives)
        self.assertGreater(slow.half_life, trap.half_life)
        self.assertTrue(slow.survives)


class TestDiagnoseAndRefine(unittest.TestCase):
    def test_fast_decay_is_named(self):
        rng = np.random.default_rng(2)
        result = backtest(TRAP, SPLITS.validation)
        profile = analyse_decay(TRAP, SPLITS.validation, rng)
        diag = diagnose(result, profile)
        self.assertIn("fast_decay", diag.reasons)
        self.assertTrue(diag.lines)

    def test_refine_acts_on_the_reason(self):
        rng = np.random.default_rng(4)
        refined = refine(TRAP, ("fast_decay", "high_turnover"), rng)
        self.assertGreaterEqual(refined.smooth, 5)  # slower book
        longest = max(t.lookback for t in refined.terms)
        self.assertGreater(longest, 1)  # stretched horizon
        self.assertEqual(refined.parent, TRAP.id)
        self.assertEqual(refined.origin, "refine")

    def test_refine_keeps_genomes_valid(self):
        rng = np.random.default_rng(5)
        genome = SLOW
        for _ in range(25):
            genome = refine(genome, ("low_ic", "regime_fragile", "drawdown"), rng)
            self.assertTrue(genome.terms)
            self.assertLessEqual(len(genome.terms), 4)
            self.assertAlmostEqual(sum(abs(t.weight) for t in genome.terms), 1.0, delta=0.05)
            self.assertLessEqual(genome.vol_filter, 0.4)


class TestLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = LoopConfig(population=8, generations=3, seed=21)
        cls.result = run_loop(SPLITS, cls.config)

    def test_is_deterministic(self):
        again = run_loop(SPLITS, LoopConfig(population=8, generations=3, seed=21))
        self.assertEqual(
            [round(g.best.fitness, 6) for g in self.result.generations],
            [round(g.best.fitness, 6) for g in again.generations],
        )

    def test_feedback_improves_the_population(self):
        first = self.result.generations[0]
        last = self.result.generations[-1]
        self.assertGreaterEqual(last.best.fitness, first.best.fitness)
        self.assertGreater(
            np.median([v.fitness for v in last.variants]),
            np.median([v.fitness for v in first.variants]),
        )

    def test_statuses_are_assigned(self):
        statuses = {v.status for g in self.result.generations[:-1] for v in g.variants}
        self.assertEqual(statuses, {"elite", "kept", "culled"})

    def test_survivors_clear_every_research_gate(self):
        bar = self.config.thresholds
        for v in self.result.survivors:
            self.assertGreaterEqual(v.validation.icir, bar.min_icir)
            self.assertTrue(v.decay.survives)
            self.assertLessEqual(v.validation.turnover, bar.max_turnover)

    def test_fitness_penalises_the_overfit_gap(self):
        rng = np.random.default_rng(7)
        variant = score_variant(SLOW, SPLITS.train, SPLITS.validation, rng, self.config)
        self.assertLessEqual(variant.fitness, variant.validation.icir + 1e-9)

    def test_reports_render(self):
        console = render_console(self.result, [])
        self.assertIn("VARIANT POPULATION", console)
        page = render_html(self.result, [])
        self.assertIn("<!doctype html>", page)
        self.assertIn("Out-of-sample gate", page)


class TestOutOfSampleGate(unittest.TestCase):
    def test_fitted_signal_dies_on_fresh_data(self):
        """The trap is live in research and dead in the holdout — the gate must catch it."""
        rng = np.random.default_rng(8)
        config = LoopConfig(population=4, generations=1, seed=1)
        variant = score_variant(TRAP, SPLITS.train, SPLITS.validation, rng, config)
        self.assertGreater(variant.validation.icir, 0.2)  # looks good in research

        verdict = out_of_sample_gate(variant, SPLITS.holdout, thresholds=Thresholds())
        self.assertFalse(verdict.passed)
        self.assertTrue(verdict.reasons)
        self.assertLess(verdict.holdout_icir, variant.validation.icir)

    def test_durable_edge_survives(self):
        rng = np.random.default_rng(9)
        config = LoopConfig(population=4, generations=1, seed=1)
        variant = score_variant(SLOW, SPLITS.train, SPLITS.validation, rng, config)
        verdict = out_of_sample_gate(variant, SPLITS.holdout, thresholds=Thresholds())
        self.assertTrue(verdict.passed, msg=str(verdict.reasons))
        self.assertGreater(verdict.retention, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
