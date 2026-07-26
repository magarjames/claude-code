"""Turn a genome into a tradeable signal and a book of positions."""

from __future__ import annotations

import numpy as np

from .data import Panel
from .features import compute_feature, ema, rolling_std, xs_zscore
from .genome import Genome


def build_signal(genome: Genome, panel: Panel) -> np.ndarray:
    """Cross-sectional score per (day, asset), aligned to *tradeable* information.

    Row ``t`` uses only data up to and including row ``t - 1`` (every feature is
    built from trailing windows), so it may be traded against the return on row
    ``t + 1``.
    """
    signal = np.zeros_like(panel.returns, dtype=float)
    for term in genome.terms:
        signal += term.weight * compute_feature(
            term.feature, term.lookback, panel.returns, panel.prices
        )

    if genome.smooth > 1:
        signal = ema(signal, genome.smooth)

    if genome.vol_filter > 0:
        vol = rolling_std(panel.returns, 20)
        cutoff = np.full((vol.shape[0], 1), np.inf)
        warm = np.isfinite(vol).any(axis=1)
        if warm.any():
            cutoff[warm] = np.nanquantile(
                vol[warm], 1.0 - genome.vol_filter, axis=1, keepdims=True
            )
        signal = np.where(np.isfinite(vol) & (vol > cutoff), 0.0, signal)

    return xs_zscore(signal)


def build_positions(signal: np.ndarray, gross: float = 1.0) -> np.ndarray:
    """Dollar-neutral long/short weights scaled to ``gross`` gross exposure."""
    pos = signal - np.nanmean(signal, axis=1, keepdims=True)
    scale = np.nansum(np.abs(pos), axis=1, keepdims=True)
    scale = np.where(scale < 1e-12, np.nan, scale)
    pos = np.nan_to_num(pos / scale, nan=0.0) * gross
    return pos
