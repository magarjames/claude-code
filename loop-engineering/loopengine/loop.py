"""The loop itself: generate → backtest → score → diagnose → refine → repeat.

One pass through this is ordinary strategy research. Doing it in a loop, where
each generation is seeded by the *reasons* the last one failed, is what the
video calls loop engineering. The rules that keep it from degenerating into
noise-fitting:

* variants are **scored on a validation window**, never on the window their
  refinement reasons came from;
* a variant whose edge has no shelf life is penalised no matter how good its
  headline number is;
* the holdout is not touched here at all — that is :mod:`loopengine.gate`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backtest import BacktestResult, backtest
from .data import Panel, Splits
from .decay import DecayProfile, analyse_decay
from .diagnose import Diagnosis, Thresholds, diagnose
from .genome import Genome, crossover, random_genome, refine


@dataclass
class LoopConfig:
    population: int = 16
    generations: int = 6
    elite_frac: float = 0.25
    refine_frac: float = 0.5
    cost_bps: float = 2.0
    seed: int = 11
    thresholds: Thresholds = field(default_factory=Thresholds)

    def to_dict(self) -> dict:
        return {
            "population": self.population,
            "generations": self.generations,
            "elite_frac": self.elite_frac,
            "refine_frac": self.refine_frac,
            "cost_bps": self.cost_bps,
            "seed": self.seed,
            "thresholds": vars(self.thresholds),
        }


@dataclass
class Variant:
    """One scored strategy in one generation."""

    genome: Genome
    train: BacktestResult
    validation: BacktestResult
    decay: DecayProfile
    diagnosis: Diagnosis
    fitness: float
    status: str = "scored"  # scored | elite | kept | culled

    @property
    def overfit_gap(self) -> float:
        return self.train.icir - self.validation.icir

    def to_dict(self) -> dict:
        return {
            "genome": self.genome.to_dict(),
            "recipe": self.genome.describe(),
            "fitness": round(self.fitness, 4),
            "status": self.status,
            "overfit_gap": round(self.overfit_gap, 4),
            "train": self.train.to_dict(),
            "validation": self.validation.to_dict(),
            "decay": self.decay.to_dict(),
            "diagnosis": self.diagnosis.to_dict(),
        }


@dataclass
class Generation:
    index: int
    variants: list[Variant]
    log: list[str] = field(default_factory=list)

    @property
    def best(self) -> Variant:
        return max(self.variants, key=lambda v: v.fitness)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "best_fitness": round(self.best.fitness, 4),
            "best_icir": round(self.best.validation.icir, 4),
            "variants": [v.to_dict() for v in self.variants],
            "log": list(self.log),
        }


@dataclass
class LoopResult:
    config: LoopConfig
    generations: list[Generation]
    survivors: list[Variant]
    log: list[str]

    @property
    def best(self) -> Variant | None:
        return self.survivors[0] if self.survivors else None

    def to_dict(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "generations": [g.to_dict() for g in self.generations],
            "survivors": [v.to_dict() for v in self.survivors],
            "log": list(self.log),
        }


def score_variant(
    genome: Genome,
    train: Panel,
    validation: Panel,
    rng: np.random.Generator,
    config: LoopConfig,
) -> Variant:
    """Backtest, score, and diagnose one genome. No holdout data is touched."""
    tr = backtest(genome, train, config.cost_bps)
    va = backtest(genome, validation, config.cost_bps)
    profile = analyse_decay(
        genome, train, rng, min_half_life=config.thresholds.min_half_life
    )
    diag = diagnose(va, profile, config.thresholds)
    return Variant(
        genome=genome,
        train=tr,
        validation=va,
        decay=profile,
        diagnosis=diag,
        fitness=fitness(tr, va, profile, config.thresholds),
    )


def fitness(
    train: BacktestResult,
    validation: BacktestResult,
    decay: DecayProfile,
    thresholds: Thresholds,
) -> float:
    """Rank variants by consistency that is likely to *persist*.

    Starts from validation ICIR, then charges for the three ways a good-looking
    number lies: it was fitted (train ≫ validation), it has no shelf life, or it
    only holds in one regime.
    """
    score = validation.icir
    score -= 0.5 * max(0.0, train.icir - validation.icir)  # overfit gap
    if not decay.survives:
        score -= 0.35
    if decay.half_life < thresholds.min_half_life:
        score *= 0.4
    if validation.regime_icir:
        worst = min(validation.regime_icir.values())
        if worst < thresholds.min_regime_icir:
            score -= 0.15
    if validation.turnover > thresholds.max_turnover:
        score -= 0.1
    return float(score)


def _rank(variants: list[Variant], config: LoopConfig) -> list[Variant]:
    """Sort by fitness and label each variant elite / kept / culled."""
    ranked = sorted(variants, key=lambda v: v.fitness, reverse=True)
    n_elite = max(1, int(round(len(ranked) * config.elite_frac)))
    n_refine = max(1, int(round(len(ranked) * config.refine_frac)))
    for i, v in enumerate(ranked):
        v.status = "elite" if i < n_elite else ("kept" if i < n_elite + n_refine else "culled")
    return ranked


def _next_population(
    variants: list[Variant], config: LoopConfig, rng: np.random.Generator
) -> list[Genome]:
    """Elites carry over untouched, the middle is refined, the tail is replaced."""
    ranked = _rank(variants, config)
    n_elite = max(1, int(round(len(ranked) * config.elite_frac)))
    n_refine = max(1, int(round(len(ranked) * config.refine_frac)))
    elites = ranked[:n_elite]
    population = [v.genome for v in elites]

    for v in ranked[n_elite : n_elite + n_refine]:
        reasons = v.diagnosis.reasons or ("low_ic",)
        population.append(refine(v.genome, reasons, rng))

    while len(population) < config.population:
        if len(elites) >= 2 and rng.random() < 0.5:
            a, b = rng.choice(len(elites), size=2, replace=False)
            population.append(crossover(elites[int(a)].genome, elites[int(b)].genome, rng))
        else:
            population.append(random_genome(rng, origin="fresh"))
    return population[: config.population]


def run_loop(splits: Splits, config: LoopConfig | None = None) -> LoopResult:
    """Run the full research loop over the train/validation windows."""
    config = config or LoopConfig()
    rng = np.random.default_rng(config.seed)
    thresholds = config.thresholds

    population = [random_genome(rng) for _ in range(config.population)]
    generations: list[Generation] = []
    log: list[str] = [
        f"loop engine started · seed={config.seed} · population={config.population}",
        f"train {splits.train.span()} · validation {splits.validation.span()} · "
        f"holdout sealed ({splits.holdout.span()})",
    ]

    for gen_index in range(1, config.generations + 1):
        variants = [
            score_variant(g, splits.train, splits.validation, rng, config)
            for g in population
        ]
        gen_log = [f"gen{gen_index} · propose {len(variants)} variants"]
        gen_log.append(
            f"gen{gen_index} · replay {len(splits.train)}d history + "
            f"{len(splits.validation)}d validation"
        )

        best = max(variants, key=lambda v: v.fitness)
        gen_log.append(
            f"gen{gen_index} · best ICIR {best.validation.icir:.2f} "
            f"({best.genome.name}) · half-life {best.decay.half_life:.0f}d"
        )
        worst_reasons = [v for v in variants if v.diagnosis.reasons]
        if worst_reasons:
            sample = min(worst_reasons, key=lambda v: v.fitness)
            gen_log.append(f"gen{gen_index} · diagnose {sample.genome.name}: {sample.diagnosis.headline}")

        generation = Generation(index=gen_index, variants=variants, log=gen_log)
        generations.append(generation)

        if gen_index < config.generations:
            population = _next_population(variants, config, rng)
        else:
            # Rank the final generation the same way, so the population grid is
            # readable, but do not build a successor for it.
            _rank(variants, config)
        gen_log.append(
            f"gen{gen_index} · feed failures back → "
            f"{sum(1 for v in variants if v.status == 'elite')} elite kept, "
            f"{sum(1 for v in variants if v.status == 'kept')} refined, "
            f"{sum(1 for v in variants if v.status == 'culled')} culled"
        )
        log.extend(gen_log)

    survivors = _survivors(generations, thresholds)
    log.append(
        f"{config.generations} generations complete · "
        f"{len(survivors)} variant(s) cleared every research gate, best first"
    )
    if survivors:
        log.append(
            f"best candidate {survivors[0].genome.name} · ICIR {survivors[0].validation.icir:.2f} "
            f"· half-life {survivors[0].decay.half_life:.0f}d"
        )
    return LoopResult(
        config=config, generations=generations, survivors=survivors, log=log
    )


def _survivors(generations: list[Generation], thresholds: Thresholds) -> list[Variant]:
    """Best-scoring variants that clear every research gate, de-duplicated."""
    seen: set[int] = set()
    pool: list[Variant] = []
    for gen in generations:
        for v in gen.variants:
            if v.genome.id in seen:
                continue
            seen.add(v.genome.id)
            passes = (
                v.validation.icir >= thresholds.min_icir
                and v.decay.survives
                and v.validation.turnover <= thresholds.max_turnover
                and v.validation.max_drawdown >= thresholds.max_drawdown
            )
            if passes:
                pool.append(v)
    return sorted(pool, key=lambda v: v.fitness, reverse=True)
