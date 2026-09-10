"""Performance statistics and reporting.

Beyond the usual return/Sharpe/drawdown set, this module reports the numbers
that actually decide whether a two-legged scalp is viable: what fraction of
gross P&L the spread eats, and how far the residual has to travel before a round
turn breaks even.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .engine import BacktestResult, Trade

SECONDS_PER_YEAR = 365.25 * 24 * 3600


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


@dataclass(frozen=True)
class CostAnalysis:
    """Where the money went, and what it costs to get in and out."""

    gross_pnl: float
    spread_and_slippage: float
    commission: float
    financing: float             # signed as P&L: negative is a charge
    nights_held: float
    net_pnl: float
    avg_cost_per_trade: float
    avg_cost_bps: float          # of gold-leg notional, round turn, both legs
    cost_share_of_gross: float   # costs / |gross|; above 1.0 means costs ate it all
    leg_costs: Dict[str, float] = field(default_factory=dict)

    @property
    def survives_costs(self) -> bool:
        return self.net_pnl > 0


@dataclass(frozen=True)
class Performance:
    """Full performance summary for one backtest."""

    trades: int
    wins: int
    losses: int
    win_rate: float
    net_pnl: float
    total_return: float
    starting_equity: float
    ending_equity: float
    profit_factor: float
    expectancy: float
    largest_win: float
    largest_loss: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe: float
    avg_bars_held: float
    avg_notional: float
    exposure: float              # fraction of bars with a position on
    exit_mix: Dict[str, int]
    costs: CostAnalysis
    fit_hedge_effectiveness: float
    realized_hedge_effectiveness: float
    bars: int
    periods_per_year: float
    halted: bool


def max_drawdown(equity_curve: Sequence[float]) -> tuple:
    """Largest peak-to-trough decline, returned as ``(absolute, fraction)``."""
    if not equity_curve:
        return 0.0, 0.0
    peak = equity_curve[0]
    worst_abs = 0.0
    worst_pct = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        drop = peak - value
        if drop > worst_abs:
            worst_abs = drop
        if peak > 0:
            worst_pct = max(worst_pct, drop / peak)
    return worst_abs, worst_pct


def periods_per_year(result: BacktestResult) -> float:
    """Bars per year implied by the data's own span, not an assumed calendar."""
    curve = result.equity_curve
    if len(curve) < 2:
        return 0.0
    span = (curve[-1][0] - curve[0][0]).total_seconds()
    if span <= 0:
        return 0.0
    return len(curve) / (span / SECONDS_PER_YEAR)


def sharpe_ratio(equity_curve: Sequence[float], periods: float) -> float:
    """Annualized Sharpe of bar-over-bar equity returns, at a zero risk-free rate."""
    if len(equity_curve) < 3 or periods <= 0:
        return 0.0
    returns = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1]
        if prev <= 0:
            continue
        returns.append((equity_curve[i] - prev) / prev)
    if len(returns) < 2:
        return 0.0
    sd = _stdev(returns)
    if sd <= 0:
        return 0.0
    return (_mean(returns) / sd) * math.sqrt(periods)


def analyze_costs(trades: Sequence[Trade], result: BacktestResult) -> CostAnalysis:
    gross = sum(t.gross_pnl for t in trades)
    spread = sum(t.cost for t in trades)
    commission = sum(t.commission for t in trades)
    financing = sum(t.financing for t in trades)
    nights = sum(t.nights_held for t in trades)
    net = sum(t.net_pnl for t in trades)
    n = len(trades)

    avg_cost = (spread + commission - financing) / n if n else 0.0
    avg_notional = _mean([abs(t.gold_notional) for t in trades]) if n else 0.0
    avg_cost_bps = (avg_cost / avg_notional * 1e4) if avg_notional > 0 else 0.0

    # Per-leg net P&L, before commission and financing (those are charged at
    # basket level). Reading gold against the hedge leg is the fastest way to
    # see whether the hedge is paying for itself or just bleeding spread.
    leg_costs: Dict[str, float] = {}
    for trade in trades:
        for symbol, pnl in trade.leg_pnl.items():
            leg_costs[symbol] = leg_costs.get(symbol, 0.0) + pnl

    return CostAnalysis(
        gross_pnl=gross,
        spread_and_slippage=spread,
        commission=commission,
        net_pnl=net,
        financing=financing,
        nights_held=nights,
        avg_cost_per_trade=avg_cost,
        avg_cost_bps=avg_cost_bps,
        cost_share_of_gross=(
            (spread + commission - financing) / abs(gross) if gross else math.inf
        ),
        leg_costs=leg_costs,
    )


def evaluate(result: BacktestResult) -> Performance:
    """Reduce a backtest to its summary statistics."""
    trades = result.trades
    equity_values = [value for _, value in result.equity_curve]
    dd_abs, dd_pct = max_drawdown(equity_values)
    periods = periods_per_year(result)

    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))

    bars_in_trade = sum(t.bars_held for t in trades)

    return Performance(
        trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=(len(wins) / len(trades)) if trades else 0.0,
        net_pnl=result.ending_equity - result.starting_equity,
        total_return=(
            (result.ending_equity / result.starting_equity - 1.0)
            if result.starting_equity
            else 0.0
        ),
        starting_equity=result.starting_equity,
        ending_equity=result.ending_equity,
        profit_factor=(gross_win / gross_loss) if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0),
        expectancy=_mean([t.net_pnl for t in trades]),
        largest_win=max(wins) if wins else 0.0,
        largest_loss=min(losses) if losses else 0.0,
        max_drawdown=dd_abs,
        max_drawdown_pct=dd_pct,
        sharpe=sharpe_ratio(equity_values, periods),
        avg_bars_held=_mean([float(t.bars_held) for t in trades]),
        avg_notional=_mean([abs(t.gold_notional) for t in trades]),
        exposure=(bars_in_trade / result.bars) if result.bars else 0.0,
        exit_mix=dict(Counter(t.exit_reason.value for t in trades).most_common()),
        costs=analyze_costs(trades, result),
        fit_hedge_effectiveness=result.mean_hedge_effectiveness(),
        realized_hedge_effectiveness=result.realized_hedge_effectiveness(),
        bars=result.bars,
        periods_per_year=periods,
        halted=result.halted,
    )


def format_report(result: BacktestResult, title: str = "Hedged gold scalp") -> str:
    """Human-readable summary of a backtest."""
    perf = evaluate(result)
    config = result.config
    costs = perf.costs
    lines: List[str] = []

    def rule(char: str = "-") -> None:
        lines.append(char * 62)

    rule("=")
    lines.append(f" {title}")
    rule("=")
    lines.append(
        f" {config.primary} hedged with {', '.join(config.hedges)}"
        f"   |  {result.bars} bars @ {result.bar_seconds / 60:.0f}m"
    )
    if result.equity_curve:
        start = result.equity_curve[0][0].date()
        end = result.equity_curve[-1][0].date()
        lines.append(f" {start} -> {end}")
    rule()

    lines.append(" RESULT")
    lines.append(f"   Net P&L            {perf.net_pnl:>14,.2f}")
    lines.append(f"   Total return       {perf.total_return * 100:>13.2f}%")
    lines.append(f"   Equity        {perf.starting_equity:>10,.0f} -> {perf.ending_equity:>12,.2f}")
    lines.append(f"   Max drawdown       {perf.max_drawdown:>14,.2f}  ({perf.max_drawdown_pct * 100:.2f}%)")
    sharpe = "n/a" if perf.sharpe == 0 else f"{perf.sharpe:.2f}"
    lines.append(f"   Sharpe (annual)    {sharpe:>14}")
    if perf.halted:
        lines.append("   ** halted by max-drawdown stop **")
    rule()

    lines.append(" TRADES")
    lines.append(f"   Count              {perf.trades:>14d}")
    if perf.trades:
        pf = "inf" if math.isinf(perf.profit_factor) else f"{perf.profit_factor:.2f}"
        lines.append(f"   Win rate           {perf.win_rate * 100:>13.1f}%  ({perf.wins}W / {perf.losses}L)")
        lines.append(f"   Profit factor      {pf:>14}")
        lines.append(f"   Expectancy/trade   {perf.expectancy:>14,.2f}")
        lines.append(f"   Best / worst       {perf.largest_win:>7,.0f} / {perf.largest_loss:,.0f}")
        lines.append(f"   Avg bars held      {perf.avg_bars_held:>14.1f}")
        lines.append(f"   Avg gold notional  {perf.avg_notional:>14,.0f}")
        lines.append(f"   Time in market     {perf.exposure * 100:>13.1f}%")
        mix = "  ".join(f"{k}={v}" for k, v in perf.exit_mix.items())
        lines.append(f"   Exits              {mix}")
    rule()

    lines.append(" COSTS  (the binding constraint for a two-legged scalp)")
    lines.append(f"   Gross P&L (mid)    {costs.gross_pnl:>14,.2f}")
    lines.append(f"   Spread + slippage  {-costs.spread_and_slippage:>14,.2f}")
    lines.append(f"   Commission         {-costs.commission:>14,.2f}")
    lines.append(f"   Financing (swap)   {costs.financing:>14,.2f}"
                 f"   over {costs.nights_held:.0f} nights")
    lines.append(f"   Net                {costs.net_pnl:>14,.2f}")
    if perf.trades:
        share = (
            "inf" if math.isinf(costs.cost_share_of_gross) else f"{costs.cost_share_of_gross * 100:.0f}%"
        )
        lines.append(f"   Cost / gross       {share:>14}")
        lines.append(f"   Avg cost/trade     {costs.avg_cost_per_trade:>14,.2f}")
        lines.append(
            f"   Round-turn cost    {costs.avg_cost_bps:>13.2f} bps of notional"
            "  <- breakeven move"
        )
    lines.append("   Per-leg net P&L:")
    for symbol, pnl in sorted(costs.leg_costs.items(), key=lambda kv: kv[1]):
        lines.append(f"     {symbol:<10}       {pnl:>14,.2f}")
    rule()

    if result.stop_outs:
        lines.append(f"   ** {result.stop_outs} broker stop-out(s) **")
    rule()

    lines.append(" HEDGE")
    lines.append(f"   Variance removed (rolling fit)  {perf.fit_hedge_effectiveness * 100:>8.1f}%")
    lines.append(f"   Variance removed (realized)     {perf.realized_hedge_effectiveness * 100:>8.1f}%")
    rule()

    if result.blocked:
        lines.append(" ENTRIES BLOCKED")
        for reason, count in result.blocked.most_common(6):
            lines.append(f"   {reason:<34} {count:>8d}")
        rule()

    return "\n".join(lines)
