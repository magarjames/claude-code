"""Configuration, loaded from environment variables.

Credentials never live in a config file that could be committed. The live-trading
gate is deliberately awkward: reaching a real account requires both an explicit
``--mode live`` on the command line *and* ``RITHMIC_ALLOW_LIVE=1`` in the
environment, so no single typo can route orders to a funded account.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from .models import Instrument
from .risk import RiskLimits


class ConfigError(RuntimeError):
    pass


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"missing required environment variable: {name}")
    return value


@dataclass(slots=True)
class RithmicConfig:
    user: str
    password: str
    system_name: str
    gateway: str
    app_name: str
    app_version: str

    @classmethod
    def from_env(cls) -> "RithmicConfig":
        return cls(
            user=_require("RITHMIC_USER"),
            password=_require("RITHMIC_PASSWORD"),
            system_name=_require("RITHMIC_SYSTEM_NAME"),
            gateway=_require("RITHMIC_GATEWAY"),
            # Rithmic issues the app name/version during conformance; they are
            # not free-form for production use.
            app_name=os.environ.get("RITHMIC_APP_NAME", "rithmic-strategy-runner"),
            app_version=os.environ.get("RITHMIC_APP_VERSION", "0.1.0"),
        )


def live_trading_enabled() -> bool:
    return os.environ.get("RITHMIC_ALLOW_LIVE", "").strip() == "1"


def instrument_from_env() -> Instrument:
    return Instrument(
        symbol=os.environ.get("RITHMIC_SYMBOL", "ES"),
        exchange=os.environ.get("RITHMIC_EXCHANGE", "CME"),
        tick_size=float(os.environ.get("RITHMIC_TICK_SIZE", "0.25")),
        point_value=float(os.environ.get("RITHMIC_POINT_VALUE", "50")),
    )


def risk_limits_from_env() -> RiskLimits:
    kill_switch = os.environ.get("RITHMIC_KILL_SWITCH_FILE", "").strip()
    return RiskLimits(
        max_position=int(os.environ.get("RISK_MAX_POSITION", "1")),
        max_daily_loss=float(os.environ.get("RISK_MAX_DAILY_LOSS", "500")),
        max_orders_per_minute=int(os.environ.get("RISK_MAX_ORDERS_PER_MINUTE", "10")),
        flatten_before_close=timedelta(
            minutes=float(os.environ.get("RISK_FLATTEN_BEFORE_CLOSE_MINUTES", "5"))
        ),
        kill_switch_file=Path(kill_switch) if kill_switch else None,
    )
