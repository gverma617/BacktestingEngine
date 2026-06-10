"""Tests for performance.py"""
import pytest
import numpy as np
import pandas as pd
from src.backtester import Backtester
from src.performance import PerformanceAnalyzer

np.random.seed(7)
N         = 252
PRICES    = pd.Series(100 * np.cumprod(1 + np.random.normal(0.0005, 0.012, N)))
POSITIONS = pd.Series([1.0] * N)
POSITIONS.iloc[0] = 0.0
BT        = Backtester(PRICES, POSITIONS)
DF        = BT.run()
TRADES    = BT.trades
PA        = PerformanceAnalyzer(DF["portfolio_value"])


class TestPerformanceAnalyzer:
    def test_total_return_type(self):
        assert isinstance(PA.total_return(), float)

    def test_total_return_reasonable(self):
        assert -1.0 < PA.total_return() < 10.0

    def test_annualised_return_type(self):
        assert isinstance(PA.annualised_return(), float)

    def test_annualised_volatility_positive(self):
        assert PA.annualised_volatility() >= 0

    def test_sharpe_ratio_type(self):
        assert isinstance(PA.sharpe_ratio(), float)

    def test_sharpe_zero_vol(self):
        # Flat portfolio => zero vol => sharpe = 0
        flat = pd.Series([10_000.0] * 50)
        pa_flat = PerformanceAnalyzer(flat)
        assert pa_flat.sharpe_ratio() == 0.0

    def test_max_drawdown_non_positive(self):
        assert PA.max_drawdown() <= 0.0

    def test_max_drawdown_monotonic_rising(self):
        rising = pd.Series(range(1, 101), dtype=float)
        pa = PerformanceAnalyzer(rising)
        assert pa.max_drawdown() == pytest.approx(0.0, abs=1e-10)

    def test_var_negative(self):
        assert PA.value_at_risk() < 0

    def test_var_95_less_extreme_than_99(self):
        var95 = PA.value_at_risk(0.95)
        var99 = PA.value_at_risk(0.99)
        assert var99 <= var95

    def test_win_rate_range(self):
        wr = PA.win_rate(TRADES)
        assert 0.0 <= wr <= 1.0

    def test_win_rate_empty_trades(self):
        empty = pd.DataFrame(columns=["price", "action", "portfolio_value"])
        assert PA.win_rate(empty) == 0.0

    def test_num_trades_non_negative(self):
        assert PA.num_trades(TRADES) >= 0

    def test_all_metrics_keys(self):
        m = PA.all_metrics(TRADES)
        for key in ["Total Return", "CAGR", "Ann. Volatility",
                    "Sharpe Ratio", "VaR (95%)", "Max Drawdown",
                    "Win Rate", "Num Trades"]:
            assert key in m

    def test_all_metrics_without_trades(self):
        m = PA.all_metrics()
        assert "Win Rate" not in m
        assert "Num Trades" not in m

    def test_total_return_matches_portfolio(self):
        pv = DF["portfolio_value"]
        expected = pv.iloc[-1] / pv.iloc[0] - 1
        assert PA.total_return() == pytest.approx(expected, rel=1e-6)

    def test_risk_free_rate_affects_sharpe(self):
        pa_high = PerformanceAnalyzer(DF["portfolio_value"], risk_free_rate=0.20)
        pa_low  = PerformanceAnalyzer(DF["portfolio_value"], risk_free_rate=0.00)
        assert pa_low.sharpe_ratio() >= pa_high.sharpe_ratio()
