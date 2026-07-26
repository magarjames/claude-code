"""Array helpers and the feature library strategies are assembled from.

Everything here is pure numpy and operates on a ``(T, N)`` panel of daily
returns: ``T`` days by ``N`` instruments. Features are cross-sectional, so a
"signal" is always a per-day ranking across the universe.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# rolling / cross-sectional primitives
# --------------------------------------------------------------------------


def rolling_sum(panel: np.ndarray, window: int) -> np.ndarray:
    """Trailing sum over ``window`` rows, inclusive of the current row.

    Row ``t`` sees rows ``(t - window, t]``: everything known by the close of
    day ``t``. Signals built from it are traded into day ``t + 1``, so there is
    no look-ahead — see :func:`loopengine.backtest.backtest`.
    """
    out = np.full_like(panel, np.nan, dtype=float)
    if window < 1:
        return out
    cum = np.cumsum(np.nan_to_num(panel, nan=0.0), axis=0)
    out[window - 1 :] = cum[window - 1 :] - np.vstack(
        [np.zeros((1, panel.shape[1])), cum[:-window]]
    )
    return out


def _rolling_view(panel: np.ndarray, window: int) -> np.ndarray:
    """Stack of trailing windows, shape ``(T - window + 1, window, N)``.

    View row ``i`` is ``panel[i : i + window]``, so writing it to
    ``out[window - 1:]`` lines each row up with the window ending on it.
    """
    panel = np.ascontiguousarray(panel, dtype=float)
    shape = (panel.shape[0] - window + 1, window, panel.shape[1])
    strides = (panel.strides[0], panel.strides[0], panel.strides[1])
    return np.lib.stride_tricks.as_strided(panel, shape=shape, strides=strides)


def rolling_std(panel: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(panel, np.nan, dtype=float)
    if window < 2 or panel.shape[0] < window:
        return out
    out[window - 1 :] = _rolling_view(panel, window).std(axis=1)
    return out


def rolling_mean(panel: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(panel, np.nan, dtype=float)
    if window < 1 or panel.shape[0] < window:
        return out
    out[window - 1 :] = _rolling_view(panel, window).mean(axis=1)
    return out


def rolling_max(panel: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(panel, np.nan, dtype=float)
    if window < 1 or panel.shape[0] < window:
        return out
    out[window - 1 :] = _rolling_view(panel, window).max(axis=1)
    return out


def rolling_min(panel: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(panel, np.nan, dtype=float)
    if window < 1 or panel.shape[0] < window:
        return out
    out[window - 1 :] = _rolling_view(panel, window).min(axis=1)
    return out


def xs_zscore(panel: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score: each row centred and scaled across the universe.

    Rows that are entirely NaN (the warmup) come back as zeros rather than NaN,
    so a half-warm feature contributes nothing instead of poisoning the sum.
    """
    finite = np.isfinite(panel)
    counts = finite.sum(axis=1, keepdims=True)
    denom = np.maximum(counts, 1)
    values = np.where(finite, panel, 0.0)
    mu = values.sum(axis=1, keepdims=True) / denom
    var = np.where(finite, (values - mu) ** 2, 0.0).sum(axis=1, keepdims=True) / denom
    sd = np.sqrt(var)
    usable = finite & (counts > 1) & (sd > 1e-12)
    return np.where(usable, (values - mu) / np.where(sd > 1e-12, sd, 1.0), 0.0)


def ema(panel: np.ndarray, span: float) -> np.ndarray:
    """Exponential smoothing down the time axis (span in days, 1 = no smoothing)."""
    if span <= 1:
        return panel.copy()
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(panel, dtype=float)
    acc = np.nan_to_num(panel[0], nan=0.0)
    out[0] = acc
    for t in range(1, panel.shape[0]):
        acc = alpha * np.nan_to_num(panel[t], nan=0.0) + (1 - alpha) * acc
        out[t] = acc
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two 1-D vectors; NaN when it cannot be computed."""
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 3:
        return np.nan
    ra = np.argsort(np.argsort(a[good])).astype(float)
    rb = np.argsort(np.argsort(b[good])).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    if denom < 1e-12:
        return np.nan
    return float((ra * rb).sum() / denom)


# --------------------------------------------------------------------------
# feature library
# --------------------------------------------------------------------------

#: Lookbacks a genome is allowed to pick, per feature family.
LOOKBACKS = (1, 2, 3, 5, 10, 20, 40, 60, 120)


def _mom(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    return rolling_sum(returns, lb)


def _rev(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    return -rolling_sum(returns, lb)


def _lowvol(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    return -rolling_std(returns, max(lb, 5))


def _breakout(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    lb = max(lb, 5)
    hi = rolling_max(prices, lb)
    lo = rolling_min(prices, lb)
    rng = np.where((hi - lo) < 1e-12, np.nan, hi - lo)
    return (prices - lo) / rng


def _trend(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    lb = max(lb, 5)
    fast = rolling_mean(prices, max(lb // 4, 2))
    slow = rolling_mean(prices, lb)
    return (fast - slow) / np.where(np.abs(slow) < 1e-12, np.nan, slow)


def _accel(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    lb = max(lb, 4)
    return rolling_sum(returns, lb // 2) - 0.5 * rolling_sum(returns, lb)


def _skew(returns: np.ndarray, prices: np.ndarray, lb: int) -> np.ndarray:
    lb = max(lb, 10)
    if returns.shape[0] < lb:
        return np.full_like(returns, np.nan, dtype=float)
    out = np.full_like(returns, np.nan, dtype=float)
    win = _rolling_view(returns, lb)
    mu = win.mean(axis=1, keepdims=True)
    sd = win.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, np.nan, sd)
    out[lb - 1 :] = -(((win - mu) / sd) ** 3).mean(axis=1)
    return out


#: name -> callable(returns, prices, lookback) -> (T, N) raw feature
FEATURES = {
    "mom": _mom,
    "rev": _rev,
    "lowvol": _lowvol,
    "breakout": _breakout,
    "trend": _trend,
    "accel": _accel,
    "skew": _skew,
}

#: Features whose edge is structurally short-lived. The refiner biases away
#: from these when the decay analyser reports a short half-life.
FAST_FEATURES = ("rev", "accel")


def compute_feature(
    name: str, lookback: int, returns: np.ndarray, prices: np.ndarray
) -> np.ndarray:
    """Raw feature panel, cross-sectionally z-scored so weights are comparable."""
    if name not in FEATURES:
        raise KeyError(f"unknown feature {name!r}")
    return xs_zscore(FEATURES[name](returns, prices, lookback))
