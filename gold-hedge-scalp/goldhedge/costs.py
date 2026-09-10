"""Execution modelling: fills, transaction costs, and position sizing.

Scalping lives or dies on costs. A gold round turn at a 25-point spread plus
$7/lot commission is roughly 0.35 USD/oz -- against a residual dislocation the
strategy is trying to capture in single-digit dollars. Both legs pay, so a
correlated hedge doubles the bill; the hedge has to earn its spread back in
reduced variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

from .config import InstrumentSpec, RiskConfig


@dataclass(frozen=True)
class Fill:
    """A single executed leg."""

    symbol: str
    units: float          # signed: positive is long the underlying
    lots: float           # signed, snapped to the broker's lot grid
    mid_price: float
    fill_price: float     # mid adjusted adversely for spread and slippage
    slippage_cost: float  # USD paid versus a mid-price fill, this side only

    @property
    def notional(self) -> float:
        return self.units * self.mid_price


def fill_price(spec: InstrumentSpec, mid: float, side: int) -> float:
    """Price actually paid or received. ``side`` is +1 to buy, -1 to sell."""
    if side not in (1, -1):
        raise ValueError("side must be +1 (buy) or -1 (sell)")
    return mid + side * spec.cost_per_unit_per_side()


def execute(spec: InstrumentSpec, units: float, mid: float) -> Fill | None:
    """Turn a desired unit size into a fill, or ``None`` if it is below min lot."""
    if mid <= 0 or not math.isfinite(mid):
        return None
    lots = spec.round_lots(units / spec.units_per_lot)
    if lots == 0.0:
        return None
    actual_units = lots * spec.units_per_lot
    side = 1 if actual_units > 0 else -1
    price = fill_price(spec, mid, side)
    return Fill(
        symbol=spec.symbol,
        units=actual_units,
        lots=lots,
        mid_price=mid,
        fill_price=price,
        slippage_cost=abs(actual_units) * spec.cost_per_unit_per_side(),
    )


def close_fill(spec: InstrumentSpec, units: float, mid: float) -> Fill:
    """Fill that flattens an existing ``units`` position at ``mid``.

    Unlike :func:`execute` this never returns ``None``: an open position must
    always be closable, whatever the lot grid says.
    """
    side = -1 if units > 0 else 1  # sell to close a long
    price = fill_price(spec, mid, side)
    return Fill(
        symbol=spec.symbol,
        units=-units,
        lots=-units / spec.units_per_lot,
        mid_price=mid,
        fill_price=price,
        slippage_cost=abs(units) * spec.cost_per_unit_per_side(),
    )


def commission_usd(spec: InstrumentSpec, units: float) -> float:
    """Round-turn commission for a position of ``units``, charged once per trade."""
    return abs(units / spec.units_per_lot) * spec.commission_per_lot


@dataclass(frozen=True)
class SizingResult:
    gold_units: float
    gold_notional: float
    risk_budget: float
    hard_stop_usd: float
    capped_by: str = ""


def size_position(
    equity: float,
    price: float,
    stop_fraction: float,
    risk: RiskConfig,
    direction_sign: int,
) -> SizingResult:
    """Size the gold leg so a move to the z-stop costs ``risk_per_trade`` of equity.

    ``stop_fraction`` is the expected adverse move to the stop as a fraction of
    price, so ``notional = risk_budget / stop_fraction``. The result is then
    capped by gross leverage.
    """
    if equity <= 0 or price <= 0 or stop_fraction <= 0:
        return SizingResult(0.0, 0.0, 0.0, 0.0, "invalid inputs")

    risk_budget = equity * risk.risk_per_trade
    notional = risk_budget / stop_fraction
    capped_by = ""

    max_notional = equity * risk.max_gross_leverage
    if notional > max_notional:
        notional = max_notional
        capped_by = "gross leverage"

    units = direction_sign * notional / price
    return SizingResult(
        gold_units=units,
        gold_notional=direction_sign * notional,
        risk_budget=risk_budget,
        hard_stop_usd=risk_budget * risk.hard_stop_multiple,
        capped_by=capped_by,
    )


def hedge_units(
    gold_notional: float,
    betas: Dict[str, float],
    hedge_prices: Dict[str, float],
) -> Dict[str, float]:
    """Units of each hedge instrument that neutralize the factor exposure.

    Portfolio return is ``gold_notional * r_gold + sum(hedge_notional_i * r_i)``.
    Setting ``hedge_notional_i = -beta_i * gold_notional`` cancels the
    hedge-explained component and leaves the residual. The sign carries through
    automatically for short positions.
    """
    units: Dict[str, float] = {}
    for symbol, beta in betas.items():
        price = hedge_prices.get(symbol, 0.0)
        if price <= 0 or beta == 0.0:
            units[symbol] = 0.0
            continue
        units[symbol] = -beta * gold_notional / price
    return units
