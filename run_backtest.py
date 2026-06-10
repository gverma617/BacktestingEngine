"""
run_backtest.py  –  CLI quick-run (no Streamlit needed).
Usage: python run_backtest.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import DataLoader
from src.strategy import SMAStrategy, BuyAndHoldStrategy
from src.backtester import Backtester
from src.performance import PerformanceAnalyzer


def main():
    ticker, start, end = "AAPL", "2020-01-01", "2024-01-01"
    print(f"Loading {ticker} from {start} to {end}…")

    loader = DataLoader(ticker, start, end)
    df     = loader.load()
    prices = df["Close"].squeeze()

    for name, strat in [
        ("SMA Crossover (50/200)", SMAStrategy(50, 200)),
        ("Buy & Hold",             BuyAndHoldStrategy()),
    ]:
        pos    = strat.get_positions(prices)
        bt     = Backtester(prices, pos)
        result = bt.run()
        pa     = PerformanceAnalyzer(result["portfolio_value"])
        print(f"\n{'='*40}")
        print(f"  {name}")
        print(f"{'='*40}")
        for k, v in pa.all_metrics(bt.trades).items():
            print(f"  {k:<20} {v}")


if __name__ == "__main__":
    main()
