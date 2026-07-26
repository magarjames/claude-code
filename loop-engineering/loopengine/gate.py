"""The out-of-sample gate — the step most people skip.

Iterating on one dataset does not find better strategies faster; it finds
prettier noise faster, because every extra generation is another chance to fit
the past. The only defence is data the loop has never seen. Survivors are
replayed once on the sealed holdout: if the consistency holds, the score is
real; if it does not, the candidate is thrown out no matter how good the
research numbers looked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backtest import BacktestResult, backtest
from .data import Panel
from .decay import DecayProfile, analyse_decay
from .diagnose import Thresholds
from .loop import Variant


@dataclass
class GateVerdict:
    """Result of running one candidate against never-seen data."""

    genome_name: str
    passed: bool
    research_icir: float
    holdout_icir: float
    retention: float
    holdout: BacktestResult
    decay: DecayProfile
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "genome": self.genome_name,
            "passed": self.passed,
            "research_icir": round(self.research_icir, 4),
            "holdout_icir": round(self.holdout_icir, 4),
            "retention": round(self.retention, 4),
            "reasons": list(self.reasons),
            "holdout_result": self.holdout.to_dict(),
            "holdout_decay": self.decay.to_dict(),
        }


def out_of_sample_gate(
    variant: Variant,
    holdout: Panel,
    cost_bps: float = 2.0,
    thresholds: Thresholds = Thresholds(),
    seed: int = 99,
) -> GateVerdict:
    """Replay one candidate on the holdout exactly once and rule on it."""
    rng = np.random.default_rng(seed)
    result = backtest(variant.genome, holdout, cost_bps)
    profile = analyse_decay(
        variant.genome, holdout, rng, min_half_life=thresholds.min_half_life
    )

    research = variant.validation.icir
    retention = result.icir / research if abs(research) > 1e-9 else 0.0

    reasons: list[str] = []
    if result.icir < thresholds.min_icir:
        reasons.append(
            f"holdout ICIR {result.icir:.2f} below the {thresholds.min_icir:.2f} bar"
        )
    if retention < thresholds.min_oos_retention:
        reasons.append(
            f"kept only {retention:.0%} of its research ICIR on fresh data "
            f"(need {thresholds.min_oos_retention:.0%})"
        )
    if not profile.survives:
        reasons.append(
            f"half-life collapses to {profile.half_life:.1f}d out of sample"
        )
    if result.win_weeks < thresholds.min_win_weeks:
        reasons.append(
            f"only {result.win_weeks:.0%} of holdout weeks positive — consistency did not hold"
        )

    passed = not reasons
    if passed:
        reasons.append(
            f"consistency held on unseen data: ICIR {result.icir:.2f} "
            f"({retention:.0%} of research), {result.win_weeks:.0%} positive weeks, "
            f"half-life {profile.half_life:.0f}d"
        )
    return GateVerdict(
        genome_name=variant.genome.name,
        passed=passed,
        research_icir=research,
        holdout_icir=result.icir,
        retention=retention,
        holdout=result,
        decay=profile,
        reasons=tuple(reasons),
    )


def run_gate(
    survivors: list[Variant],
    holdout: Panel,
    cost_bps: float = 2.0,
    thresholds: Thresholds = Thresholds(),
    max_candidates: int = 5,
) -> list[GateVerdict]:
    """Gate the top candidates. Testing everything would leak the holdout.

    Each extra candidate is another lottery ticket against the same fresh data,
    so the number of shots is capped deliberately.
    """
    return [
        out_of_sample_gate(v, holdout, cost_bps, thresholds, seed=99 + i)
        for i, v in enumerate(survivors[:max_candidates])
    ]
