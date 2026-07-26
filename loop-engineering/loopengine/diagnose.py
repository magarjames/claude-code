"""Read *why* a variant failed, in words the refiner can act on.

This module is the hinge of the whole system. Scoring a strategy tells you it
was bad; diagnosing it tells the next generation what to change. Each reason
returned here maps to a specific mutation in :func:`loopengine.genome.refine`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .backtest import BacktestResult
from .decay import DecayProfile


@dataclass(frozen=True)
class Diagnosis:
    reasons: tuple[str, ...]
    lines: tuple[str, ...]

    @property
    def headline(self) -> str:
        return self.lines[0] if self.lines else "no material weakness found"

    def to_dict(self) -> dict:
        return {"reasons": list(self.reasons), "lines": list(self.lines)}


@dataclass(frozen=True)
class Thresholds:
    """What "good" means. Every gate in the system reads its bar from here."""

    min_icir: float = 0.25
    min_half_life: float = 5.0
    max_turnover: float = 0.45
    max_drawdown: float = -0.25
    min_regime_icir: float = 0.05
    min_win_weeks: float = 0.50
    #: Fraction of research ICIR the holdout must retain to count as real.
    min_oos_retention: float = 0.50


def diagnose(
    result: BacktestResult, decay: DecayProfile, thresholds: Thresholds = Thresholds()
) -> Diagnosis:
    """Turn metrics into ranked failure reasons plus human-readable lines."""
    reasons: list[str] = []
    lines: list[str] = []

    if decay.half_life < thresholds.min_half_life:
        reasons.append("fast_decay")
        lines.append(
            f"edge decays in {decay.half_life:.1f}d — under the {thresholds.min_half_life:.0f}d "
            "shelf life, that is fees chasing noise"
        )

    if result.turnover > thresholds.max_turnover:
        reasons.append("high_turnover")
        lines.append(
            f"turnover {result.turnover:.2f}/day — costs eat the edge before it pays"
        )

    if result.ic_std > 1e-9 and result.icir < thresholds.min_icir:
        if result.ic_mean > 0 and result.ic_std > 2 * abs(result.ic_mean):
            reasons.append("unstable_ic")
            lines.append(
                f"IC swings {result.ic_std:.3f} around a mean of {result.ic_mean:.3f} — "
                "right on average, wrong week to week"
            )
        else:
            reasons.append("low_ic")
            lines.append(f"weekly IC only {result.ic_mean:.3f} — barely ranks anything")

    if result.regime_icir:
        worst = min(result.regime_icir.values())
        if worst < thresholds.min_regime_icir:
            reasons.append("regime_fragile")
            worst_id = min(result.regime_icir, key=lambda k: result.regime_icir[k])
            lines.append(
                f"ICIR {worst:.2f} in regime {worst_id} vs {max(result.regime_icir.values()):.2f} "
                "elsewhere — it only works in one weather"
            )

    if result.max_drawdown < thresholds.max_drawdown:
        reasons.append("drawdown")
        lines.append(f"drawdown {result.max_drawdown:.1%} — position sizing is too hot")

    if result.win_weeks < thresholds.min_win_weeks and "unstable_ic" not in reasons:
        reasons.append("unstable_ic")
        lines.append(
            f"only {result.win_weeks:.0%} of weeks positive — the PnL is lumpy, not repeatable"
        )

    if not reasons:
        lines.append(
            f"ICIR {result.icir:.2f}, {result.win_weeks:.0%} positive weeks, "
            f"half-life {decay.half_life:.0f}d — consistency holds"
        )
    return Diagnosis(reasons=tuple(reasons), lines=tuple(lines))
