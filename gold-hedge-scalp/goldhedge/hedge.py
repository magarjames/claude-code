"""Rolling hedge-ratio estimation for the correlated-instrument leg.

Gold's short-horizon variance is dominated by a factor it shares with the rest
of the metals/dollar complex. Regressing gold returns on one or more correlated
instruments and trading only what is left over is what turns a directional gold
scalp into a relative-value one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .config import HedgeConfig


@dataclass(frozen=True)
class HedgeEstimate:
    """One bar's hedge ratios plus the diagnostics used to trust or reject them."""

    betas: Dict[str, float]
    r_squared: float
    correlation: float
    residual_vol: float
    primary_vol: float
    n_obs: int
    valid: bool
    reason: str = ""

    def hedge_effectiveness(self) -> float:
        """Fraction of gold's variance the hedge removes, in [0, 1]."""
        if self.primary_vol <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.residual_vol**2) / (self.primary_vol**2))


def solve_symmetric(matrix: List[List[float]], rhs: List[float]) -> List[float] | None:
    """Solve ``matrix @ x = rhs`` by Gauss-Jordan with partial pivoting.

    Returns ``None`` when the system is numerically singular. The matrices here
    are at most a handful of rows, so an explicit solver beats a dependency.
    """
    n = len(rhs)
    if n == 0:
        return []
    augmented = [list(matrix[i]) + [rhs[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(augmented[r][col]))
        pivot = augmented[pivot_row][col]
        if abs(pivot) < 1e-18:
            return None
        augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]
        pivot = augmented[col][col]
        for j in range(col, n + 1):
            augmented[col][j] /= pivot
        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                augmented[row][j] -= factor * augmented[col][j]

    solution = [augmented[i][n] for i in range(n)]
    if not all(math.isfinite(value) for value in solution):
        return None
    return solution


def _invalid(reason: str, n_obs: int, symbols: Sequence[str]) -> HedgeEstimate:
    return HedgeEstimate(
        betas={symbol: 0.0 for symbol in symbols},
        r_squared=0.0,
        correlation=0.0,
        residual_vol=0.0,
        primary_vol=0.0,
        n_obs=n_obs,
        valid=False,
        reason=reason,
    )


class HedgeModel:
    """Estimates hedge ratios over a trailing window of aligned returns."""

    def __init__(self, config: HedgeConfig, hedge_symbols: Sequence[str]) -> None:
        if not hedge_symbols:
            raise ValueError("at least one hedge symbol is required")
        self.config = config
        self.hedge_symbols = list(hedge_symbols)
        self._weights = self._build_weights(config.lookback, config.half_life)
        self._weight_sum = sum(self._weights)

    @staticmethod
    def _build_weights(lookback: int, half_life: float | None) -> List[float]:
        """Weights oldest-first; the newest bar always weighs 1.0."""
        if half_life is None:
            return [1.0] * lookback
        decay = 0.5 ** (1.0 / half_life)
        # age counts backwards: index lookback-1 is the newest bar (age 0).
        return [decay ** (lookback - 1 - i) for i in range(lookback)]

    def warmup_bars(self) -> int:
        """Bars of history needed before the first estimate can be produced."""
        return self.config.lookback + 1

    def estimate(
        self,
        primary_returns: Sequence[float],
        hedge_returns: Dict[str, Sequence[float]],
        end_index: int,
    ) -> HedgeEstimate:
        """Fit hedge ratios on the window ending at ``end_index`` (inclusive)."""
        cfg = self.config
        lookback = cfg.lookback
        start = end_index - lookback + 1
        if start < 1 or end_index >= len(primary_returns):
            return _invalid("insufficient history", max(0, end_index), self.hedge_symbols)

        weights = self._weights
        weight_sum = self._weight_sum
        symbols = self.hedge_symbols
        m = len(symbols)

        primary_window = primary_returns[start : end_index + 1]
        hedge_windows = [list(hedge_returns[symbol][start : end_index + 1]) for symbol in symbols]

        # Weighted means. Demeaning is equivalent to fitting an intercept and
        # keeps beta at the textbook cov/var ratio.
        primary_mean = sum(w * r for w, r in zip(weights, primary_window)) / weight_sum
        hedge_means = [
            sum(w * r for w, r in zip(weights, window)) / weight_sum
            for window in hedge_windows
        ]

        primary_var = (
            sum(w * (r - primary_mean) ** 2 for w, r in zip(weights, primary_window))
            / weight_sum
        )
        if primary_var <= 0 or not math.isfinite(primary_var):
            return _invalid("primary variance is zero", lookback, symbols)

        cov_hh = [[0.0] * m for _ in range(m)]
        cov_hg = [0.0] * m
        for i in range(m):
            window_i = hedge_windows[i]
            mean_i = hedge_means[i]
            for j in range(i, m):
                window_j = hedge_windows[j]
                mean_j = hedge_means[j]
                total = 0.0
                for k in range(lookback):
                    total += weights[k] * (window_i[k] - mean_i) * (window_j[k] - mean_j)
                value = total / weight_sum
                cov_hh[i][j] = value
                cov_hh[j][i] = value
            total_g = 0.0
            for k in range(lookback):
                total_g += weights[k] * (window_i[k] - mean_i) * (primary_window[k] - primary_mean)
            cov_hg[i] = total_g / weight_sum

        hedge_var_mean = sum(cov_hh[i][i] for i in range(m)) / m
        if hedge_var_mean <= 0 or not math.isfinite(hedge_var_mean):
            return _invalid("hedge variance is zero", lookback, symbols)

        # Scale-relative ridge: keeps near-collinear hedge baskets solvable
        # without distorting a well-conditioned single-instrument fit.
        ridge = cfg.ridge * hedge_var_mean
        for i in range(m):
            cov_hh[i][i] += ridge

        solution = solve_symmetric(cov_hh, cov_hg)
        if solution is None:
            return _invalid("singular hedge covariance", lookback, symbols)

        clamped = [
            max(-cfg.max_abs_beta, min(cfg.max_abs_beta, beta)) for beta in solution
        ]

        # Residual variance under the clamped betas -- the ratios actually traded.
        residual_var = primary_var
        for i in range(m):
            residual_var -= 2.0 * clamped[i] * cov_hg[i]
            for j in range(m):
                residual_var += clamped[i] * clamped[j] * cov_hh[i][j]
        residual_var = max(residual_var, 0.0)

        r_squared = 1.0 - residual_var / primary_var
        correlation = math.sqrt(max(r_squared, 0.0))
        betas = {symbol: clamped[i] for i, symbol in enumerate(symbols)}

        if correlation < cfg.min_abs_corr:
            estimate = HedgeEstimate(
                betas={symbol: 0.0 for symbol in symbols},
                r_squared=r_squared,
                correlation=correlation,
                residual_vol=math.sqrt(primary_var),
                primary_vol=math.sqrt(primary_var),
                n_obs=lookback,
                valid=False,
                reason=f"correlation {correlation:.2f} below {cfg.min_abs_corr:.2f}",
            )
            return estimate

        return HedgeEstimate(
            betas=betas,
            r_squared=r_squared,
            correlation=correlation,
            residual_vol=math.sqrt(residual_var),
            primary_vol=math.sqrt(primary_var),
            n_obs=lookback,
            valid=True,
        )


def residual_return(
    primary_return: float,
    hedge_returns: Dict[str, float],
    betas: Dict[str, float],
) -> float:
    """Gold's return with the hedge-explained component stripped out."""
    residual = primary_return
    for symbol, beta in betas.items():
        residual -= beta * hedge_returns.get(symbol, 0.0)
    return residual
