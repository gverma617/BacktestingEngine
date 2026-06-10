"""performance.py – Risk & return metrics."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
_VOL_FLOOR = 1e-10


class PerformanceAnalyzer:
    def __init__(self, portfolio_values: pd.Series, risk_free_rate: float = 0.05):
        self.portfolio = portfolio_values.reset_index(drop=True)
        self.risk_free_rate = risk_free_rate
        self._returns = self.portfolio.pct_change().dropna()

    def total_return(self) -> float:
        return float(self.portfolio.iloc[-1] / self.portfolio.iloc[0] - 1)

    def annualised_return(self) -> float:
        years = len(self.portfolio) / TRADING_DAYS
        if years <= 0:
            return 0.0
        return float((1 + self.total_return()) ** (1 / years) - 1)

    def annualised_volatility(self) -> float:
        return float(self._returns.std() * np.sqrt(TRADING_DAYS))

    def sharpe_ratio(self) -> float:
        vol = self.annualised_volatility()
        if vol < _VOL_FLOOR:
            return 0.0
        return float((self.annualised_return() - self.risk_free_rate) / vol)

    def max_drawdown(self) -> float:
        dd = (self.portfolio - self.portfolio.cummax()) / self.portfolio.cummax()
        return float(dd.min())

    def value_at_risk(self, confidence: float = 0.95) -> float:
        return float(np.percentile(self._returns, (1 - confidence) * 100))

    def win_rate(self, trades_df: pd.DataFrame) -> float:
        buys  = trades_df[trades_df["action"] == "BUY"]["portfolio_value"].values
        sells = trades_df[trades_df["action"] == "SELL"]["portfolio_value"].values
        n = min(len(buys), len(sells))
        if n == 0:
            return 0.0
        return sum(1 for b, s in zip(buys[:n], sells[:n]) if s > b) / n

    def num_trades(self, trades_df: pd.DataFrame) -> int:
        return int(len(trades_df[trades_df["action"] == "BUY"]))

    def all_metrics(self, trades_df=None) -> dict:
        var_key = "VaR (95%)"
        m = {
            "Total Return":    f"{self.total_return() * 100:.2f}%",
            "CAGR":            f"{self.annualised_return() * 100:.2f}%",
            "Ann. Volatility": f"{self.annualised_volatility() * 100:.2f}%",
            "Sharpe Ratio":    f"{self.sharpe_ratio():.2f}",
            var_key:           f"{self.value_at_risk() * 100:.2f}%",
            "Max Drawdown":    f"{self.max_drawdown() * 100:.2f}%",
        }
        if trades_df is not None:
            m["Win Rate"]   = f"{self.win_rate(trades_df) * 100:.1f}%"
            m["Num Trades"] = str(self.num_trades(trades_df))
        return m
