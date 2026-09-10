"""Automated futures strategy runner for the Rithmic Protocol Buffer API."""

from .bars import TimeBarAggregator
from .broker import Broker, SimulatedBroker
from .engine import Engine
from .models import Bar, Fill, Instrument, OrderIntent, Side, Tick
from .portfolio import Portfolio
from .risk import RiskLimits, RiskManager
from .strategy import Strategy, StrategyContext

__all__ = [
    "Bar", "Broker", "Engine", "Fill", "Instrument", "OrderIntent",
    "Portfolio", "RiskLimits", "RiskManager", "Side", "SimulatedBroker",
    "Strategy", "StrategyContext", "Tick", "TimeBarAggregator",
]
__version__ = "0.1.0"
