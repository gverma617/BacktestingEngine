"""Tests for backtester.py"""
import pytest
import numpy as np
import pandas as pd
from src.backtester import Backtester

N = 100
np.random.seed(0)
PRICES    = pd.Series(100 * np.cumprod(1 + np.random.normal(0, 0.01, N)))
POSITIONS = pd.Series([0.0] * 20 + [1.0] * 60 + [0.0] * 20)
BT        = Backtester(PRICES, POSITIONS)


class TestBacktester:
    def test_empty_prices_raises(self):
        with pytest.raises(ValueError, match="empty"):
            Backtester(pd.Series([], dtype=float), pd.Series([], dtype=float))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            Backtester(PRICES, POSITIONS.iloc[:50])

    def test_run_returns_dataframe(self):
        assert isinstance(BT.run(), pd.DataFrame)

    def test_required_columns_present(self):
        df = BT.run()
        for col in ["price", "position", "daily_return", "trade",
                    "commission_cost", "strategy_return", "portfolio_value"]:
            assert col in df.columns

    def test_initial_portfolio_value(self):
        df = BT.run()
        assert df["portfolio_value"].iloc[0] == pytest.approx(10_000.0, rel=0.01)

    def test_portfolio_always_positive(self):
        df = BT.run()
        assert (df["portfolio_value"] > 0).all()

    def test_custom_capital(self):
        bt = Backtester(PRICES, POSITIONS, initial_capital=50_000.0)
        df = bt.run()
        assert df["portfolio_value"].iloc[0] == pytest.approx(50_000.0, rel=0.01)

    def test_zero_commission(self):
        bt_nc = Backtester(PRICES, POSITIONS, commission=0.0)
        df = bt_nc.run()
        assert (df["commission_cost"] == 0.0).all()

    def test_commission_applied_on_trades(self):
        df = BT.run()
        trade_days = df["trade"] > 0
        assert (df.loc[trade_days, "commission_cost"] > 0).all()

    def test_look_ahead_bias_prevented(self):
        # strategy_return uses position.shift(1) so day-0 strategy_return should be 0
        df = BT.run()
        assert df["strategy_return"].iloc[0] == pytest.approx(0.0, abs=1e-10)

    def test_trades_property_columns(self):
        t = BT.trades
        for col in ["price", "action", "portfolio_value"]:
            assert col in t.columns

    def test_trades_actions_valid(self):
        t = BT.trades
        assert set(t["action"].unique()).issubset({"BUY", "SELL"})

    def test_results_cached(self):
        bt = Backtester(PRICES, POSITIONS)
        r1 = bt.results
        r2 = bt.results
        assert r1 is r2
