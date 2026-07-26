"""Signal decay analysis — the "shelf life" check.

Every real edge fades. What matters is *how fast*: a signal whose information
is gone in two days is indistinguishable from noise once fees are paid, while
one that still ranks the universe fifty days out is a traceable edge worth
trading.

We measure the IC at increasing horizons, fit an exponential ``IC(h) = A·e^(-h/τ)``
by grid search over τ, and convert to a half-life. The noise floor is estimated
by shuffling the signal cross-sectionally, so "above noise" is measured against
this panel rather than a hard-coded constant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backtest import daily_ic
from .data import Panel
from .features import spearman
from .genome import Genome
from .strategy import build_signal

HORIZONS = (1, 2, 3, 5, 8, 13, 21, 34, 50)


@dataclass
class DecayProfile:
    horizons: tuple[int, ...]
    ic_by_horizon: np.ndarray
    half_life: float
    noise_floor: float
    survives: bool

    def to_dict(self) -> dict:
        return {
            "horizons": list(self.horizons),
            "ic_by_horizon": [round(float(v), 5) for v in self.ic_by_horizon],
            "half_life_days": round(self.half_life, 2),
            "noise_floor": round(self.noise_floor, 5),
            "survives": self.survives,
        }


def noise_floor(
    signal: np.ndarray,
    returns: np.ndarray,
    start: int,
    rng: np.random.Generator,
    draws: int = 120,
) -> float:
    """How large a *mean* IC this panel hands out for free.

    The signal is shuffled across the universe (destroying any real ranking) and
    scored on random days. Two standard errors of the resulting mean IC is the
    line a genuine edge has to clear — measured on this data rather than assumed.
    """
    last = returns.shape[0] - 1
    n_days = last - start
    if n_days < 10:
        return 0.0
    samples = []
    for _ in range(draws):
        t = int(rng.integers(start, last))
        ic = spearman(rng.permutation(signal[t]), returns[t + 1])
        if np.isfinite(ic):
            samples.append(ic)
    if len(samples) < 3:
        return 0.0
    # std of the per-day IC under the null → standard error of its mean.
    return float(2.0 * np.std(samples) / np.sqrt(n_days))


def fit_half_life(horizons: np.ndarray, ics: np.ndarray) -> float:
    """Half-life in days of the best-fitting exponential decay.

    Returns 0 for a signal with no usable edge at horizon 1, and caps at the
    longest horizon tested — we cannot claim a shelf life we did not measure.
    """
    ics = np.asarray(ics, dtype=float)
    if ics.size == 0 or not np.isfinite(ics[0]) or ics[0] <= 1e-6:
        return 0.0
    amp = ics[0]
    taus = np.exp(np.linspace(np.log(0.3), np.log(400.0), 400))
    best_tau, best_err = taus[0], np.inf
    for tau in taus:
        pred = amp * np.exp(-(horizons - horizons[0]) / tau)
        err = float(np.nansum((pred - ics) ** 2))
        if err < best_err:
            best_tau, best_err = tau, err
    return float(min(best_tau * np.log(2.0), float(horizons[-1])))


def analyse_decay(
    genome: Genome,
    panel: Panel,
    rng: np.random.Generator,
    min_half_life: float = 5.0,
    horizons: tuple[int, ...] = HORIZONS,
) -> DecayProfile:
    """Profile how quickly a genome's edge fades on ``panel``."""
    signal = build_signal(genome, panel)
    start = panel.score_from
    ics = []
    for h in horizons:
        ic = daily_ic(signal, panel.returns, start, horizon=h)
        ic = ic[np.isfinite(ic)]
        ics.append(float(np.mean(ic)) if ic.size else 0.0)
    ic_arr = np.array(ics)

    # A negative-IC strategy is just an inverted one; judge the magnitude.
    if ic_arr[0] < 0:
        ic_arr = -ic_arr

    floor = noise_floor(signal, panel.returns, start, rng)
    hl = fit_half_life(np.array(horizons, dtype=float), ic_arr)
    survives = bool(hl >= min_half_life and ic_arr[0] > floor)
    return DecayProfile(
        horizons=tuple(horizons),
        ic_by_horizon=ic_arr,
        half_life=hl,
        noise_floor=floor,
        survives=survives,
    )
