"""Tests for strategy.py"""
import pytest
import numpy as np
import pandas as pd
from src.strategy import SMAStrategy, RSIStrategy, MeanReversionStrategy, BuyAndHoldStrategy

N = 300
np.random.seed(42)
PRICES = pd.Series(
    100 * np.cumprod(1 + np.random.normal(0.0003, 0.012, N)),
    name="Close"
)


class TestSMAStrategy:
    def test_invalid_windows(self):
        with pytest.raises(ValueError):
            SMAStrategy(200, 50)

    def test_equal_windows_raises(self):
        with pytest.raises(ValueError):
            SMAStrategy(50, 50)

    def test_positions_binary(self):
        pos = SMAStrategy(20, 50).get_positions(PRICES)
        assert set(pos.unique()).issubset({0.0, 1.0})

    def test_positions_length(self):
        pos = SMAStrategy(20, 50).get_positions(PRICES)
        assert len(pos) == N

    def test_signals_are_diff_of_positions(self):
        strat = SMAStrategy(20, 50)
        pos = strat.get_positions(PRICES)
        sig = strat.generate_signals(PRICES)
        pd.testing.assert_series_equal(sig, pos.diff().fillna(0).rename("signal"))

    def test_position_when_short_above_long(self):
        # Monotonically rising prices => short MA always > long MA after warmup
        rising = pd.Series(range(1, 301), dtype=float)
        pos = SMAStrategy(10, 50).get_positions(rising)
        assert pos.iloc[-1] == 1.0

    def test_position_when_short_below_long(self):
        falling = pd.Series(range(300, 0, -1), dtype=float)
        pos = SMAStrategy(10, 50).get_positions(falling)
        assert pos.iloc[-1] == 0.0


class TestRSIStrategy:
    def test_positions_binary(self):
        pos = RSIStrategy().get_positions(PRICES)
        assert set(pos.unique()).issubset({0.0, 1.0})

    def test_positions_length(self):
        assert len(RSIStrategy().get_positions(PRICES)) == N

    def test_rsi_range(self):
        rsi = RSIStrategy()._compute_rsi(PRICES)
        assert rsi.min() >= 0
        assert rsi.max() <= 100

    def test_buy_on_oversold(self):
        oversold_prices = pd.Series([100] * 20 + [50] * 10 + [48, 47, 46, 45, 44] + [100] * 265, dtype=float)
        pos = RSIStrategy(window=5, oversold=40, overbought=60).get_positions(oversold_prices)
        assert pos.sum() > 0

    def test_signals_match_positions(self):
        strat = RSIStrategy()
        sig = strat.generate_signals(PRICES)
        pos = strat.get_positions(PRICES)
        pd.testing.assert_series_equal(sig, pos.diff().fillna(0).rename("signal"))


class TestMeanReversionStrategy:
    def test_positions_binary(self):
        pos = MeanReversionStrategy().get_positions(PRICES)
        assert set(pos.unique()).issubset({0.0, 1.0})

    def test_positions_length(self):
        assert len(MeanReversionStrategy().get_positions(PRICES)) == N

    def test_zscore_mean_near_zero(self):
        z = MeanReversionStrategy()._zscore(PRICES).dropna()
        assert abs(z.mean()) < 0.5

    def test_entry_on_negative_zscore(self):
        # Force a strong negative z-score, position should activate
        flat = pd.Series([100.0] * 50 + [85.0] * 10 + [100.0] * 240)
        pos = MeanReversionStrategy(window=20, z_threshold=1.0).get_positions(flat)
        assert pos.sum() > 0

    def test_signals_match_positions(self):
        strat = MeanReversionStrategy()
        sig = strat.generate_signals(PRICES)
        pos = strat.get_positions(PRICES)
        pd.testing.assert_series_equal(sig, pos.diff().fillna(0).rename("signal"))


class TestBuyAndHoldStrategy:
    def test_first_position_zero(self):
        pos = BuyAndHoldStrategy().get_positions(PRICES)
        assert pos.iloc[0] == 0.0

    def test_all_others_one(self):
        pos = BuyAndHoldStrategy().get_positions(PRICES)
        assert (pos.iloc[1:] == 1.0).all()

    def test_single_buy_signal(self):
        sig = BuyAndHoldStrategy().generate_signals(PRICES)
        assert sig.iloc[1] == 1.0
        assert (sig.iloc[2:] == 0.0).all()

    def test_length(self):
        pos = BuyAndHoldStrategy().get_positions(PRICES)
        assert len(pos) == N
