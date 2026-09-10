# rithmic-strategy-runner

An automated futures strategy runner for the Rithmic Protocol Buffer API, built on
[`async_rithmic`](https://github.com/rundef/async_rithmic).

You write a strategy that returns a **target position**; the runner handles market
data, bar aggregation, risk limits, order reconciliation and P&L tracking.

## Why target positions

A strategy's `on_bar` returns the position it wants to hold — `1`, `0`, `-1` — not
"buy" or "sell". The engine diffs that target against the actual position plus
anything in flight, and sends only the difference.

This is the single most important design choice here. Target positions are
idempotent: a duplicate signal, a restart mid-session, or a fill notification that
arrives late all leave the strategy saying "I want to be long 1" rather than "buy
one more". Signal-based systems compound those events into an oversized position.

## Architecture

```
Rithmic ticker plant ─┐
                      ├─> Tick ─> TimeBarAggregator ─> Bar ─> Strategy ─> target
recorded tick CSV ────┘                                                     │
                                                                            v
                                            Portfolio <─ Fill <─ Broker <─ RiskManager
```

Everything above the broker line is shared between live trading and backtesting.
`SimulatedBroker` and `RithmicBroker` implement the same interface, so the strategy,
bars, risk limits and P&L math you test offline are the exact objects that run live.

| Module | Role |
|---|---|
| `models.py` | `Tick`, `Bar`, `Fill`, `OrderIntent`, `Instrument` |
| `bars.py` | Tick → closed time bars, aligned to the epoch |
| `strategy.py` | `Strategy` ABC; returns a target position per bar |
| `risk.py` | Position cap, daily loss halt, rate limit, session window, kill switch |
| `portfolio.py` | Position, average price, realized/unrealized P&L |
| `engine.py` | Reconciles target vs. actual, tracks in-flight quantity |
| `broker.py` | `Broker` interface + `SimulatedBroker` (next-tick fills, slippage) |
| `rithmic_broker.py` | Live adapter over `async_rithmic` |
| `cli.py` | `run` and `backtest` commands |

## Quickstart

```bash
pip install -e ".[dev]"
pytest                       # 28 tests, no network required
cp .env.example .env         # then edit
```

Backtest against a recorded `timestamp,price,size` CSV:

```bash
rithmic-runner backtest --ticks ticks.csv --fast 5 --slow 20 --bar-seconds 60
```

Trade the Rithmic test system:

```bash
set -a && source .env && set +a
rithmic-runner run --mode paper --front-month --fast 5 --slow 20
```

## Writing a strategy

```python
from rithmic_runner.strategy import Strategy, StrategyContext
from rithmic_runner.models import Bar

class Breakout(Strategy):
    name = "breakout"

    def __init__(self, lookback: int = 20):
        self.highs, self.lookback = [], lookback

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> int:
        self.highs.append(bar.high)
        if len(self.highs) <= self.lookback:
            return 0                       # not warmed up: stay flat
        prior_high = max(self.highs[-self.lookback - 1 : -1])
        if bar.close > prior_high:
            return 1                       # long one contract
        return ctx.position                # otherwise hold
```

Point the CLI at it by editing `_build_strategy` in `cli.py`. `MACrossover` in
`strategies/ma_crossover.py` is a worked reference — it exists to show the shape
and to give the tests something to drive, **not** as a strategy worth trading.

## Risk controls

Every order passes through `RiskManager.clamp`, so a strategy bug cannot exceed
these:

- **`max_position`** — absolute contract cap; oversized targets are clamped.
- **`max_daily_loss`** — on breach the runner *halts*: target forced to flat, and
  it stays halted for the session even if the market recovers. Re-entering after a
  loss stop is a human decision.
- **`max_orders_per_minute`** — throttles a strategy that flip-flops.
- **`session_start` / `session_end`** — trading window, with `flatten_before_close`
  forcing flat ahead of the bell. Overnight sessions that wrap midnight work.
- **`kill_switch_file`** — `touch` that path from anywhere to halt and flatten.

`run` also flattens on exit unless you pass `--no-flatten-on-exit`.

## Before you point this at a live account

- **Access.** Credentials come from an FCM/broker that resells Rithmic (AMP,
  EdgeClear, and others), not from Rithmic directly. Production API use goes
  through a Rithmic conformance/approval step, and market data carries exchange
  agreements and fees. Confirm current terms with your broker.
- **Automated order flag.** The adapter sets `manual_or_auto=AUTO`, which is what
  Rithmic requires for orders a program places on its own. Leave it.
- **The live path is unproven here.** The engine, bars, risk, portfolio and
  simulated fills are covered by tests. `rithmic_broker.py` is written against the
  verified `async_rithmic` 1.6.x API — every method, enum and event payload shape it
  uses was checked against the installed library — but it has never been run against
  a real gateway. Shake it out on the test system first, and watch the first
  session.
- **Backtest numbers are not an edge.** `SimulatedBroker` fills on the *next* tick
  with slippage against you, which avoids the most common look-ahead bias, but it
  models no queue position, no partial fills, no rejects and no outages.
