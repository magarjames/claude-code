"""The strategy genome: what a variant *is*, and how it gets refined.

A genome is a small, readable recipe — a handful of weighted cross-sectional
features, a smoothing span that controls turnover, and a volatility filter. That
keeps every variant explainable, which matters because the loop's refinement
step is driven by *named failure reasons*, not by blind search.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from .features import FAST_FEATURES, FEATURES, LOOKBACKS

_ids = itertools.count(1)

MAX_TERMS = 4


@dataclass(frozen=True)
class Term:
    """One weighted feature inside a genome."""

    feature: str
    lookback: int
    weight: float

    def describe(self) -> str:
        return f"{self.weight:+.2f}·{self.feature}({self.lookback})"


@dataclass(frozen=True)
class Genome:
    """A scoreable strategy definition.

    Attributes:
        terms: weighted feature blocks combined into one cross-sectional score.
        smooth: EMA span applied to the signal — the turnover dial.
        vol_filter: fraction of the highest-volatility names excluded.
        gross: gross exposure of the long/short book (1.0 = fully invested).
        parent: id of the genome this one was refined from, if any.
        origin: how it was created — ``seed``, ``refine``, ``cross`` or ``fresh``.
        notes: the failure reasons that shaped this refinement.
    """

    terms: tuple[Term, ...]
    smooth: int = 1
    vol_filter: float = 0.0
    gross: float = 1.0
    id: int = field(default_factory=lambda: next(_ids))
    parent: int | None = None
    origin: str = "seed"
    notes: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return f"v{self.id:02d}"

    def describe(self) -> str:
        terms = " ".join(t.describe() for t in self.terms)
        bits = [terms, f"smooth={self.smooth}"]
        if self.vol_filter > 0:
            bits.append(f"volfilter={self.vol_filter:.0%}")
        return "  ".join(bits)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "terms": [
                {"feature": t.feature, "lookback": t.lookback, "weight": t.weight}
                for t in self.terms
            ],
            "smooth": self.smooth,
            "vol_filter": self.vol_filter,
            "gross": self.gross,
            "parent": self.parent,
            "origin": self.origin,
            "notes": list(self.notes),
        }


def random_genome(rng: np.random.Generator, origin: str = "seed") -> Genome:
    """A fresh random variant — step 1 of the loop, "generate a strategy"."""
    n_terms = int(rng.integers(1, 3 + 1))
    names = list(FEATURES)
    terms = []
    for _ in range(n_terms):
        terms.append(
            Term(
                feature=str(rng.choice(names)),
                lookback=int(rng.choice(LOOKBACKS)),
                weight=float(np.round(rng.uniform(-1.0, 1.0), 2)) or 0.5,
            )
        )
    return Genome(
        terms=_normalise(tuple(terms)),
        smooth=int(rng.choice([1, 2, 3, 5, 10])),
        vol_filter=float(rng.choice([0.0, 0.0, 0.1, 0.2])),
        origin=origin,
    )


def _normalise(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Drop dead terms, merge duplicates, and scale weights to unit L1 norm."""
    merged: dict[tuple[str, int], float] = {}
    for t in terms:
        if abs(t.weight) < 0.05:
            continue
        merged[(t.feature, t.lookback)] = merged.get((t.feature, t.lookback), 0.0) + t.weight
    if not merged:
        return (Term("mom", 20, 1.0),)
    items = sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:MAX_TERMS]
    total = sum(abs(w) for _, w in items) or 1.0
    return tuple(
        Term(feature=f, lookback=lb, weight=float(np.round(w / total, 3)))
        for (f, lb), w in items
    )


def _shift_lookback(lookback: int, steps: int) -> int:
    idx = min(range(len(LOOKBACKS)), key=lambda i: abs(LOOKBACKS[i] - lookback))
    return LOOKBACKS[int(np.clip(idx + steps, 0, len(LOOKBACKS) - 1))]


def refine(
    genome: Genome, reasons: tuple[str, ...], rng: np.random.Generator
) -> Genome:
    """Mutate a genome *in response to why it failed*.

    This is the feedback edge of the loop. A random mutation would be a search;
    reading the diagnosis and acting on it is what makes the next generation
    better rather than merely different.

    Recognised reasons: ``fast_decay``, ``high_turnover``, ``unstable_ic``,
    ``low_ic``, ``regime_fragile``, ``drawdown``.
    """
    terms = list(genome.terms)
    smooth = genome.smooth
    vol_filter = genome.vol_filter

    if "fast_decay" in reasons:
        # The edge dies before costs are earned back: stretch horizons and drop
        # the structurally short-lived features.
        terms = [
            replace(t, lookback=_shift_lookback(t.lookback, 2))
            if t.feature in FAST_FEATURES
            else replace(t, lookback=_shift_lookback(t.lookback, 1))
            for t in terms
        ]
        if len(terms) > 1:
            fast = [i for i, t in enumerate(terms) if t.feature in FAST_FEATURES]
            if fast:
                terms.pop(int(rng.choice(fast)))
        smooth = max(smooth, 5)

    if "high_turnover" in reasons:
        smooth = min(int(smooth * 2) + 1, 30)

    if "unstable_ic" in reasons and len(terms) > 1:
        # Consistency, not size: shrink the biggest bet and lean on the rest.
        biggest = max(range(len(terms)), key=lambda i: abs(terms[i].weight))
        terms[biggest] = replace(terms[biggest], weight=terms[biggest].weight * 0.5)

    if "regime_fragile" in reasons:
        # Add a slow, regime-agnostic anchor.
        anchor = str(rng.choice(["lowvol", "trend"]))
        terms.append(
            Term(anchor, int(rng.choice([60, 120])), float(rng.uniform(0.3, 0.8)))
        )
        smooth = max(smooth, 3)

    if "low_ic" in reasons:
        if len(terms) < MAX_TERMS and rng.random() < 0.7:
            terms.append(
                Term(
                    str(rng.choice(list(FEATURES))),
                    int(rng.choice(LOOKBACKS)),
                    float(np.round(rng.uniform(-1, 1), 2)),
                )
            )
        else:
            idx = int(rng.integers(0, len(terms)))
            terms[idx] = replace(terms[idx], feature=str(rng.choice(list(FEATURES))))

    if "drawdown" in reasons:
        vol_filter = float(min(vol_filter + 0.1, 0.4))

    # Always jitter a little so identical diagnoses still explore.
    idx = int(rng.integers(0, len(terms)))
    terms[idx] = replace(
        terms[idx], weight=float(np.round(terms[idx].weight * rng.uniform(0.7, 1.4), 3))
    )
    if rng.random() < 0.3:
        idx = int(rng.integers(0, len(terms)))
        terms[idx] = replace(
            terms[idx],
            lookback=_shift_lookback(terms[idx].lookback, int(rng.choice([-1, 1]))),
        )

    return Genome(
        terms=_normalise(tuple(terms)),
        smooth=int(smooth),
        vol_filter=vol_filter,
        gross=genome.gross,
        parent=genome.id,
        origin="refine",
        notes=reasons,
    )


def crossover(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
    """Blend two survivors — keeps the elite pool from collapsing to one lineage."""
    pool = list(a.terms) + list(b.terms)
    rng.shuffle(pool)
    keep = pool[: max(2, min(MAX_TERMS, len(pool) // 2 + 1))]
    return Genome(
        terms=_normalise(tuple(keep)),
        smooth=int(round((a.smooth + b.smooth) / 2)),
        vol_filter=float(max(a.vol_filter, b.vol_filter)),
        gross=(a.gross + b.gross) / 2,
        parent=a.id,
        origin="cross",
        notes=("crossover",),
    )
