import json

import pytest

from goldhedge.cli import _parse_value, _scale_costs, build_parser, main
from goldhedge.config import StrategyConfig


class TestValueParsing:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("2.5", 2.5), ("3", 3), ("true", True), ("false", False),
            ("none", None), ("null", None), ("XAGUSD", "XAGUSD"), ("1e-4", 1e-4),
        ],
    )
    def test_parses_scalars(self, raw, expected):
        assert _parse_value(raw) == expected

    def test_int_stays_int(self):
        assert isinstance(_parse_value("240"), int)

    def test_float_stays_float(self):
        assert isinstance(_parse_value("240.0"), float)


class TestCostScaling:
    def test_scales_every_cost_component(self):
        base = StrategyConfig()
        scaled = _scale_costs(base, 2.0)
        for name, spec in base.specs.items():
            assert scaled.specs[name].spread == pytest.approx(spec.spread * 2)
            assert scaled.specs[name].slippage_ticks == pytest.approx(spec.slippage_ticks * 2)
            assert scaled.specs[name].commission_per_lot == pytest.approx(spec.commission_per_lot * 2)

    def test_leaves_contract_size_alone(self):
        base = StrategyConfig()
        scaled = _scale_costs(base, 0.5)
        assert scaled.specs["XAUUSD"].units_per_lot == base.specs["XAUUSD"].units_per_lot

    def test_zero_scale_removes_costs(self):
        scaled = _scale_costs(StrategyConfig(), 0.0)
        assert scaled.specs["XAUUSD"].cost_per_unit_per_side() == 0.0

    def test_does_not_mutate_the_original(self):
        base = StrategyConfig()
        original = base.specs["XAUUSD"].spread
        _scale_costs(base, 5.0)
        assert base.specs["XAUUSD"].spread == original


class TestParser:
    def test_requires_a_subcommand(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_demo_defaults(self):
        args = build_parser().parse_args(["demo"])
        assert args.bars == 8000 and args.seed == 7

    def test_set_accumulates(self):
        args = build_parser().parse_args(
            ["demo", "--set", "signal.entry_z=3", "--set", "risk.risk_per_trade=0.01"]
        )
        assert args.set == ["signal.entry_z=3", "risk.risk_per_trade=0.01"]

    def test_backtest_requires_data(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["backtest"])


class TestCommands:
    def test_specs_runs(self, capsys):
        assert main(["specs"]) == 0
        out = capsys.readouterr().out
        assert "XAUUSD" in out and "RT bps" in out

    def test_demo_runs(self, capsys):
        assert main(["demo", "--bars", "3000"]) == 0
        assert "Hedged gold scalp" in capsys.readouterr().out

    def test_demo_json_is_valid(self, capsys):
        assert main(["demo", "--bars", "3000", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert "net_pnl" in payload and "cost_share_of_gross" in payload

    def test_demo_honors_overrides(self, capsys):
        assert main(["demo", "--bars", "3000", "--set", "signal.min_edge_ratio=1000", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["trades"] == 0

    def test_costs_runs(self, capsys):
        assert main(["costs", "--bars", "3000", "--scale", "0.5,1"]) == 0
        assert "sensitivity" in capsys.readouterr().out

    def test_sweep_runs(self, capsys):
        assert main(["sweep", "--bars", "3000", "--param", "signal.entry_z=2.5,3.0"]) == 0
        assert "best by net" in capsys.readouterr().out

    def test_sweep_rejects_a_bad_param_spec(self):
        with pytest.raises(SystemExit):
            main(["sweep", "--bars", "3000", "--param", "nonsense"])

    def test_sweep_guards_against_huge_grids(self):
        with pytest.raises(SystemExit, match="max-runs"):
            main([
                "sweep", "--bars", "3000",
                "--param", "signal.entry_z=1.5,2,2.5,3",
                "--param", "signal.exit_z=0,0.25,0.5,0.75",
                "--param", "signal.max_hold_bars=10,20,30,40",
                "--max-runs", "5",
            ])

    def test_invalid_config_combination_is_reported(self, capsys):
        # entry_z above the default stop_z of 4.0 is contradictory.
        assert main(["demo", "--bars", "3000", "--set", "signal.entry_z=5.0"]) == 2
        assert "stop_z must exceed" in capsys.readouterr().err

    def test_unknown_config_key_is_reported(self, capsys):
        assert main(["demo", "--bars", "3000", "--set", "signal.nonesuch=1"]) == 2
        assert "nonesuch" in capsys.readouterr().err

    def test_write_synthetic_then_backtest(self, tmp_path, capsys):
        out = str(tmp_path / "bars")
        assert main(["write-synthetic", "--bars", "4000", "--out", out]) == 0
        capsys.readouterr()
        assert main([
            "backtest",
            "--data", f"XAUUSD={out}/XAUUSD.csv",
            "--data", f"XAGUSD={out}/XAGUSD.csv",
        ]) == 0
        assert "RESULT" in capsys.readouterr().out

    def test_backtest_reports_a_missing_file(self, capsys):
        with pytest.raises(SystemExit, match="no such file"):
            main(["backtest", "--data", "XAUUSD=/nope/missing.csv"])

    def test_backtest_reports_a_missing_symbol(self, tmp_path, capsys):
        out = str(tmp_path / "bars")
        main(["write-synthetic", "--bars", "3000", "--out", out])
        capsys.readouterr()
        with pytest.raises(SystemExit, match="missing --data"):
            main(["backtest", "--data", f"XAUUSD={out}/XAUUSD.csv"])

    def test_trade_blotter_prints(self, tmp_path, capsys):
        out = str(tmp_path / "bars")
        main(["write-synthetic", "--bars", "5000", "--out", out])
        capsys.readouterr()
        main([
            "backtest", "--trades",
            "--data", f"XAUUSD={out}/XAUUSD.csv",
            "--data", f"XAGUSD={out}/XAGUSD.csv",
        ])
        assert "reason" in capsys.readouterr().out

    def test_dxy_hedge_basket_runs(self, capsys):
        assert main(["demo", "--bars", "4000", "--hedge", "XAGUSD,DXY", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert set(payload["leg_pnl"]) == {"XAUUSD", "XAGUSD", "DXY"}


class TestMinsizeCommand:
    def test_reports_a_small_account_as_unviable(self, capsys):
        assert main(["minsize", "--set", "risk.starting_equity=1000"]) == 0
        out = capsys.readouterr().out
        assert "CANNOT trade" in out
        assert "MINIMUM VIABLE EQUITY" in out

    def test_reports_a_large_account_as_viable(self, capsys):
        assert main(["minsize", "--set", "risk.starting_equity=250000"]) == 0
        assert "CAN trade" in capsys.readouterr().out

    def test_micro_lots_lower_the_minimum(self, capsys):
        def minimum(argv):
            main(argv)
            for line in capsys.readouterr().out.splitlines():
                if "MINIMUM VIABLE EQUITY" in line:
                    return float(line.split()[3].replace(",", ""))
            raise AssertionError("minimum not printed")

        standard = minimum(["minsize", "--set", "risk.starting_equity=1000"])
        micro = minimum(["minsize", "--micro", "--set", "risk.starting_equity=1000"])
        assert micro < standard

    def test_gold_price_flows_through(self, capsys):
        main(["minsize", "--gold-price", "5000"])
        assert "5,000" in capsys.readouterr().out


class TestSamplesCommand:
    def test_reports_a_distribution(self, capsys):
        assert main(["samples", "--samples", "4", "--bars", "3000"]) == 0
        out = capsys.readouterr().out
        assert "p50" in out and "winning windows" in out

    def test_honors_the_micro_flag(self, capsys):
        assert main(["samples", "--samples", "3", "--bars", "3000", "--micro"]) == 0
        assert "lot grid 0.001" in capsys.readouterr().out


class TestFinancingCommand:
    def test_reports_rates_and_breakeven(self, capsys):
        assert main(["financing"]) == 0
        out = capsys.readouterr().out
        assert "Breakeven holding period" in out
        assert "XAUUSD" in out and "XAGUSD" in out

    def test_both_basket_directions_cost_money(self, capsys):
        main(["financing"])
        out = capsys.readouterr().out
        long_line = next(l for l in out.splitlines() if "long residual" in l)
        short_line = next(l for l in out.splitlines() if "short residual" in l)
        # Whichever way the basket points, the nightly figure is a charge.
        assert "-" in long_line.split("/night")[0]
        assert "-" in short_line.split("/night")[0]

    def test_notional_scales_the_figures(self, capsys):
        main(["financing", "--notional", "1000000"])
        assert "1,000,000" in capsys.readouterr().out

    def test_specs_shows_margin_and_swap(self, capsys):
        main(["specs"])
        out = capsys.readouterr().out
        assert "margin" in out and "swap" in out
