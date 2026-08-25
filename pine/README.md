# ORB Toolkit — Pine v6

`orb_toolkit.pine` is a TradingView strategy holding two opening-range models
extracted from two open-source Python backtesters. Pick one with the **Model**
input; the other model's inputs are inert.

| | Model A | Model B |
|---|---|---|
| Source | [dws-data/nas-orb-backtester](https://github.com/dws-data/nas-orb-backtester) | [giovannibrusco/nq-intraday-breakout](https://github.com/giovannibrusco/nq-intraday-breakout) |
| Range | 09:30–09:45 ET (15m, end bar inclusive) | 09:30–11:00 ET (90m, end exclusive) |
| Trigger | 1m **close** beyond the range by N% of range height | break of the range high/low |
| Entry | limit on the retrace to VAH / POC / VAL | stop at the level, or fill at the breaking bar's close |
| Stop | ORB extreme (or VP extreme / POC) + buffer | fixed 100 index points |
| Target | 1× range height beyond the ORB extreme | fixed 200 index points |
| Held | flat by the cutoff | shorts flat at the bell, longs up to 5 sessions |
| Chart | **1-minute** (the volume profile needs it) | 5-minute |

Both were written for NQ.

## Rule-by-rule provenance

**Model A** — `strategies/orb_retrace.py`, `backtest/volume_profile.py`,
`backtest/swing_tracker.py`:

- Volume profile: 24 buckets across the ORB range, each bar's volume divided
  evenly across the buckets its high–low touches, POC = fullest bucket, value
  area grown from the POC toward the heavier neighbour until it holds 70% of
  volume, levels reported at bucket midpoints. Zero-range bars are skipped.
  VAH/POC/VAL are then clamped inside the ORB.
- Direction is claimed by the first post-ORB close outside the range; it is not
  revisited if price later closes outside the other side.
- Confirmation requires a **close** beyond the range by `threshold%` of range
  height. A wick through the level does not count.
- The entry order rests only from the bar *after* the confirmation bar, and is
  pulled at the entry cutoff.
- Entry level + stop level pairs that resolve to the same price (long VAL entry
  with a VP-extreme stop, short VAH entry with a VP-extreme stop) are rejected,
  as they are in the source.
- The optional structure filter reimplements the source's swing tracker: a
  matched recent-high/recent-low pair where whichever side breaks last sets the
  direction, the opposite level found by walking back through the
  one-directional pullback (an inside bar overriding the extreme), read live
  including the still-forming higher-timeframe bar.

**Model B** — `src/nq_breakout/backtest.py`:

- Range end is exclusive; no entry on the session's final bar; max 2 trades per
  day; shorts closed at the final bar's close; longs closed at the final bar of
  their fifth session.
- Stop-fill entries fill at the level or the bar's open when price gapped
  through it — which is what a TradingView stop order already does.
- Close-fill is offered because the source reports both and cannot resolve which
  the original 2022 rules used; it is worth roughly 15% of net PnL there.
- Stop and target are entered in index points rather than dollars, so the script
  behaves the same on NQ and MNQ. 100/200 points are the source's $2,000/$4,000
  on a full-size contract.

## Where this is not a 1:1 port

- **Spread.** The Python books a worse-than-touch fill via a `spread_pct` of
  range height. That belongs in the Properties tab here — commission and
  slippage — not in the price levels.
- **Entry-bar stops.** Model A's engine allows a stop on the entry bar.
  TradingView cannot exit on the bar an order filled, so those stops are missed
  and results are slightly optimistic against the Python.
- **CME trading day.** Model B maps bars after 16:00 to the next session. Here
  the day boundary is midnight in the chosen timezone. Entries are unaffected;
  only multi-session hold counting can drift.
- **Force-flat timing.** Positions are closed at the close of the force-flat
  bar, so leave at least one bar between it and the session end.
- **Structure filter breadth.** The source tags alignment across 15m/1h/4h/1d;
  one configurable timeframe is implemented.

Neither source repository has been reconciled trade-by-trade against live broker
fills, and neither publishes its instrument config (spread, stop buffer, session
cutoffs), so those are inputs here with neutral defaults. Not financial advice.
