"""Replay a signal over history and score it on consistency.

The scoring metric is **ICIR** — the information coefficient's information
ratio. Per day, the IC is the rank correlation between the signal and the next
day's returns; ICIR is the mean of the weekly ICs divided by their standard
deviation. It answers "how *reliably* does this rank the universe", which is a
different and much harder question than "how much did it make".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Panel
from .features import spearman
from .genome import Genome
from .strategy import build_positions, build_signal

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    """Everything the loop needs to judge one variant on one panel."""

    genome_id: int
    panel: str
    icir: float
    ic_mean: float
    ic_std: float
    weekly_ic: np.ndarray
    weekly_pnl: np.ndarray
    equity: np.ndarray
    daily_pnl: np.ndarray
    sharpe: float
    total_return: float
    win_weeks: float
    max_drawdown: float
    turnover: float
    regime_icir: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "panel": self.panel,
            "icir": round(self.icir, 4),
            "ic_mean": round(self.ic_mean, 5),
            "ic_std": round(self.ic_std, 5),
            "sharpe": round(self.sharpe, 3),
            "total_return": round(self.total_return, 4),
            "win_weeks": round(self.win_weeks, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "turnover": round(self.turnover, 4),
            "regime_icir": {str(k): round(v, 4) for k, v in self.regime_icir.items()},
            "weeks": int(self.weekly_ic.size),
        }


def _weekly(values: np.ndarray, how: str = "mean") -> np.ndarray:
    """Chop a daily series into 5-day weeks (partial tail week dropped)."""
    usable = (values.size // 5) * 5
    if usable == 0:
        return np.array([])
    blocks = values[:usable].reshape(-1, 5)
    return blocks.mean(axis=1) if how == "mean" else blocks.sum(axis=1)


def daily_ic(signal: np.ndarray, returns: np.ndarray, start: int, horizon: int = 1) -> np.ndarray:
    """Rank correlation between the signal on day t and the return *on* day t+h.

    Deliberately not the cumulative return to t+h: cumulative IC grows with the
    horizon even for a signal whose information is long gone, which would hide
    exactly the decay the shelf-life gate is looking for.
    """
    last = returns.shape[0] - horizon
    out = np.full(max(last - start, 0), np.nan)
    for i, t in enumerate(range(start, last)):
        out[i] = spearman(signal[t], returns[t + horizon])
    return out


def max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(np.min((equity - peak) / np.where(peak == 0, 1.0, peak)))


def backtest(
    genome: Genome, panel: Panel, cost_bps: float = 2.0
) -> BacktestResult:
    """Replay ``genome`` over ``panel``: step 2 of the loop, "backtest it, score it"."""
    signal = build_signal(genome, panel)
    positions = build_positions(signal, genome.gross)
    start = panel.score_from

    # Position formed on day t earns day t+1's return; costs are charged on the
    # turnover needed to get into it.
    held = positions[start:-1]
    fwd_returns = panel.returns[start + 1 :]
    gross_pnl = (held * fwd_returns).sum(axis=1)

    prev = np.vstack([positions[start - 1 : start], held[:-1]]) if start > 0 else np.vstack(
        [np.zeros((1, held.shape[1])), held[:-1]]
    )
    turnover = np.abs(held - prev).sum(axis=1)
    daily_pnl = gross_pnl - turnover * (cost_bps / 10_000.0)

    equity = np.cumprod(1.0 + daily_pnl)
    ic = daily_ic(signal, panel.returns, start)
    weekly_ic = _weekly(ic[np.isfinite(ic)])
    weekly_pnl = _weekly(daily_pnl, how="sum")

    ic_mean = float(np.mean(weekly_ic)) if weekly_ic.size else 0.0
    ic_std = float(np.std(weekly_ic, ddof=1)) if weekly_ic.size > 1 else 0.0
    icir = float(ic_mean / ic_std) if ic_std > 1e-9 else 0.0

    sharpe = (
        float(np.mean(daily_pnl) / np.std(daily_pnl) * np.sqrt(TRADING_DAYS))
        if daily_pnl.size > 2 and np.std(daily_pnl) > 1e-12
        else 0.0
    )

    return BacktestResult(
        genome_id=genome.id,
        panel=panel.label,
        icir=icir,
        ic_mean=ic_mean,
        ic_std=ic_std,
        weekly_ic=weekly_ic,
        weekly_pnl=weekly_pnl,
        equity=equity,
        daily_pnl=daily_pnl,
        sharpe=sharpe,
        total_return=float(equity[-1] - 1.0) if equity.size else 0.0,
        win_weeks=float(np.mean(weekly_pnl > 0)) if weekly_pnl.size else 0.0,
        max_drawdown=max_drawdown(equity),
        turnover=float(np.mean(turnover)) if turnover.size else 0.0,
        regime_icir=_regime_icir(ic, panel, start),
    )


def _regime_icir(ic: np.ndarray, panel: Panel, start: int) -> dict[int, float]:
    """ICIR computed separately per market regime.

    A strategy that only works in one regime is not consistent, however good its
    headline number looks.
    """
    out: dict[int, float] = {}
    regimes = panel.regimes[start : start + ic.size]
    for r in np.unique(regimes):
        block = ic[(regimes == r) & np.isfinite(ic)]
        weekly = _weekly(block)
        if weekly.size > 2:
            sd = float(np.std(weekly, ddof=1))
            out[int(r)] = float(np.mean(weekly) / sd) if sd > 1e-9 else 0.0
    return out
