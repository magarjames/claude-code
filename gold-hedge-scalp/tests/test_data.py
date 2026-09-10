import math
from datetime import datetime, timedelta, timezone

import pytest

from goldhedge.data import Bar, Series, align, generate_synthetic, load_csv, write_csv


def make_series(symbol, start, count, step_minutes=5, price=100.0):
    bars = []
    ts = start
    for i in range(count):
        close = price + i
        bars.append(Bar(ts=ts, open=close, high=close + 1, low=close - 1, close=close))
        ts += timedelta(minutes=step_minutes)
    return Series(symbol, bars)


START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def test_align_inner_joins_on_timestamps():
    a = make_series("A", START, 10)
    b = make_series("B", START + timedelta(minutes=15), 10)
    aligned = align({"A": a, "B": b}, ["A", "B"])
    # A covers 0..45min, B covers 15..60min -> overlap is 15..45min = 7 bars.
    assert len(aligned) == 7
    assert aligned.timestamps[0] == START + timedelta(minutes=15)


def test_align_raises_without_overlap():
    a = make_series("A", START, 5)
    b = make_series("B", START + timedelta(days=30), 5)
    with pytest.raises(ValueError, match="no overlapping timestamps"):
        align({"A": a, "B": b}, ["A", "B"])


def test_align_reports_missing_symbol():
    with pytest.raises(KeyError, match="B"):
        align({"A": make_series("A", START, 5)}, ["A", "B"])


def test_align_deduplicates_and_sorts():
    bars = [
        Bar(START + timedelta(minutes=5), 2, 2, 2, 2),
        Bar(START, 1, 1, 1, 1),
        Bar(START + timedelta(minutes=5), 3, 3, 3, 3),  # duplicate, later wins
    ]
    aligned = align({"A": Series("A", bars)}, ["A"])
    assert aligned.timestamps == [START, START + timedelta(minutes=5)]
    assert aligned.closes["A"] == [1, 3]


def test_log_returns_lead_with_zero_and_match_manual():
    aligned = align({"A": make_series("A", START, 4)}, ["A"])
    returns = aligned.log_returns("A")
    assert returns[0] == 0.0
    assert len(returns) == 4
    assert returns[1] == pytest.approx(math.log(101 / 100))


def test_median_bar_seconds():
    aligned = align({"A": make_series("A", START, 20, step_minutes=5)}, ["A"])
    assert aligned.median_bar_seconds() == 300.0


class TestSynthetic:
    def test_is_deterministic_for_a_seed(self):
        a = generate_synthetic(n_bars=200, seed=3)
        b = generate_synthetic(n_bars=200, seed=3)
        assert a["XAUUSD"].bars == b["XAUUSD"].bars

    def test_different_seeds_differ(self):
        a = generate_synthetic(n_bars=200, seed=3)
        b = generate_synthetic(n_bars=200, seed=4)
        assert a["XAUUSD"].bars != b["XAUUSD"].bars

    def test_emits_all_three_symbols(self):
        series = generate_synthetic(n_bars=100)
        assert set(series) == {"XAUUSD", "XAGUSD", "DXY"}

    def test_skips_weekends(self):
        series = generate_synthetic(n_bars=3000)
        assert all(bar.ts.weekday() < 5 for bar in series["XAUUSD"].bars)

    def test_ohlc_bounds_hold(self):
        for bar in generate_synthetic(n_bars=500)["XAUUSD"].bars:
            assert bar.high >= max(bar.open, bar.close)
            assert bar.low <= min(bar.open, bar.close)
            assert bar.close > 0

    def test_gold_and_silver_are_positively_correlated(self):
        import statistics

        aligned = align(generate_synthetic(n_bars=2000), ["XAUUSD", "XAGUSD"])
        gold = aligned.log_returns("XAUUSD")[1:]
        silver = aligned.log_returns("XAGUSD")[1:]
        assert statistics.correlation(gold, silver) > 0.4

    def test_dxy_is_negatively_correlated_with_gold(self):
        import statistics

        aligned = align(generate_synthetic(n_bars=2000), ["XAUUSD", "DXY"])
        gold = aligned.log_returns("XAUUSD")[1:]
        dxy = aligned.log_returns("DXY")[1:]
        assert statistics.correlation(gold, dxy) < -0.2

    def test_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            generate_synthetic(n_bars=1)
        with pytest.raises(ValueError):
            generate_synthetic(n_bars=100, reversion_half_life=0)


class TestCsv:
    def test_write_then_load_roundtrips(self, tmp_path):
        original = generate_synthetic(n_bars=50)["XAUUSD"]
        path = tmp_path / "gold.csv"
        write_csv(original, str(path))
        loaded = load_csv(str(path), "XAUUSD")
        assert len(loaded) == len(original)
        assert loaded.bars[0].ts == original.bars[0].ts
        assert loaded.bars[10].close == pytest.approx(original.bars[10].close, abs=1e-6)

    def test_accepts_alternative_column_names(self, tmp_path):
        path = tmp_path / "alt.csv"
        path.write_text("time,o,h,l,c\n2024-01-01 00:00:00,10,11,9,10.5\n")
        series = load_csv(str(path), "X")
        assert series.bars[0].close == 10.5
        assert series.bars[0].high == 11

    def test_close_only_files_backfill_ohl(self, tmp_path):
        path = tmp_path / "close.csv"
        path.write_text("timestamp,close\n2024-01-01T00:00:00Z,42\n")
        bar = load_csv(str(path), "X").bars[0]
        assert bar.open == bar.high == bar.low == bar.close == 42

    def test_epoch_seconds_and_millis(self, tmp_path):
        path = tmp_path / "epoch.csv"
        path.write_text("timestamp,close\n1704067200,10\n1704067500000,11\n")
        stamps = [bar.ts for bar in load_csv(str(path), "X").bars]
        assert stamps[0] == datetime(2024, 1, 1, tzinfo=timezone.utc)
        assert stamps[1] == datetime(2024, 1, 1, 0, 5, tzinfo=timezone.utc)

    def test_naive_timestamps_are_treated_as_utc(self, tmp_path):
        path = tmp_path / "naive.csv"
        path.write_text("timestamp,close\n2024-01-01 12:00:00,10\n")
        assert load_csv(str(path), "X").bars[0].ts.tzinfo == timezone.utc

    def test_skips_nonpositive_prices(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("timestamp,close\n2024-01-01T00:00:00Z,0\n2024-01-01T00:05:00Z,10\n")
        assert len(load_csv(str(path), "X")) == 1

    def test_missing_timestamp_column_raises(self, tmp_path):
        path = tmp_path / "no_ts.csv"
        path.write_text("open,close\n1,2\n")
        with pytest.raises(ValueError, match="no timestamp column"):
            load_csv(str(path), "X")

    def test_missing_close_column_raises(self, tmp_path):
        path = tmp_path / "no_close.csv"
        path.write_text("timestamp,open\n2024-01-01,1\n")
        with pytest.raises(ValueError, match="no close/price column"):
            load_csv(str(path), "X")
