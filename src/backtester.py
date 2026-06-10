"""backtester.py – Vectorised engine with commission modelling."""
import pandas as pd

COMMISSION = 0.001  # 0.1% per trade


class Backtester:
    def __init__(
        self,
        prices: pd.Series,
        positions: pd.Series,
        initial_capital: float = 10_000.0,
        commission: float = COMMISSION,
    ):
        if prices.empty:
            raise ValueError("prices series is empty.")
        if len(prices) != len(positions):
            raise ValueError("prices and positions must have the same length.")
        self.prices = prices.reset_index(drop=True)
        self.positions = positions.reset_index(drop=True)
        self.initial_capital = initial_capital
        self.commission = commission
        self._results = None

    def run(self) -> pd.DataFrame:
        df = pd.DataFrame({"price": self.prices, "position": self.positions})
        df["daily_return"]    = df["price"].pct_change().fillna(0)
        df["trade"]           = df["position"].diff().abs().fillna(0)
        df["commission_cost"] = df["trade"] * self.commission
        df["strategy_return"] = (
            df["position"].shift(1).fillna(0) * df["daily_return"]
            - df["commission_cost"]
        )
        df["portfolio_value"] = self.initial_capital * (
            1 + df["strategy_return"]
        ).cumprod()
        self._results = df
        return df

    @property
    def results(self) -> pd.DataFrame:
        if self._results is None:
            self.run()
        return self._results

    @property
    def trades(self) -> pd.DataFrame:
        df = self.results
        t = df[df["trade"] > 0].copy()
        t["action"] = t["position"].apply(lambda p: "BUY" if p > 0 else "SELL")
        return t[["price", "action", "portfolio_value"]]
