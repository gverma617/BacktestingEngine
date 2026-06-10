"""strategy.py – SMA Crossover, RSI, Mean Reversion, Buy & Hold."""
import numpy as np
import pandas as pd


class SMAStrategy:
    def __init__(self, short_window: int = 50, long_window: int = 200):
        if short_window >= long_window:
            raise ValueError("short_window must be less than long_window.")
        self.short_window = short_window
        self.long_window = long_window

    def get_positions(self, prices: pd.Series) -> pd.Series:
        short_ma = prices.rolling(self.short_window, min_periods=1).mean()
        long_ma  = prices.rolling(self.long_window,  min_periods=1).mean()
        return (short_ma > long_ma).astype(float).rename("position")

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        return self.get_positions(prices).diff().fillna(0).rename("signal")


class RSIStrategy:
    def __init__(self, window: int = 14, oversold: float = 30, overbought: float = 70):
        self.window = window
        self.oversold = oversold
        self.overbought = overbought

    def _compute_rsi(self, prices: pd.Series) -> pd.Series:
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=self.window - 1, min_periods=self.window).mean()
        avg_loss = loss.ewm(com=self.window - 1, min_periods=self.window).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return (100 - 100 / (1 + rs)).fillna(50)

    def get_positions(self, prices: pd.Series) -> pd.Series:
        rsi = self._compute_rsi(prices)
        pos = pd.Series(0.0, index=prices.index, name="position")
        in_pos = False
        for i in range(len(rsi)):
            if not in_pos and rsi.iloc[i] < self.oversold:
                in_pos = True
            elif in_pos and rsi.iloc[i] > self.overbought:
                in_pos = False
            pos.iloc[i] = 1.0 if in_pos else 0.0
        return pos

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        return self.get_positions(prices).diff().fillna(0).rename("signal")


class MeanReversionStrategy:
    def __init__(self, window: int = 20, z_threshold: float = 1.5):
        self.window = window
        self.z_threshold = z_threshold

    def _zscore(self, prices: pd.Series) -> pd.Series:
        m = prices.rolling(self.window, min_periods=2).mean()
        s = prices.rolling(self.window, min_periods=2).std().replace(0, np.nan)
        return (prices - m) / s

    def get_positions(self, prices: pd.Series) -> pd.Series:
        z = self._zscore(prices)
        pos = pd.Series(0.0, index=prices.index, name="position")
        in_pos = False
        for i in range(len(z)):
            if pd.isna(z.iloc[i]):
                continue
            if not in_pos and z.iloc[i] < -self.z_threshold:
                in_pos = True
            elif in_pos and z.iloc[i] >= 0:
                in_pos = False
            pos.iloc[i] = 1.0 if in_pos else 0.0
        return pos

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        return self.get_positions(prices).diff().fillna(0).rename("signal")


class BuyAndHoldStrategy:
    def get_positions(self, prices: pd.Series) -> pd.Series:
        pos = pd.Series(1.0, index=prices.index, name="position")
        if len(pos) > 0:
            pos.iloc[0] = 0.0
        return pos

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        sig = pd.Series(0.0, index=prices.index, name="signal")
        if len(sig) > 1:
            sig.iloc[1] = 1.0
        return sig
