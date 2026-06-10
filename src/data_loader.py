"""data_loader.py – Fetches OHLCV data from Yahoo Finance."""
import pandas as pd
import yfinance as yf


class DataLoader:
    def __init__(self, ticker: str, start: str, end: str):
        self.ticker = ticker.upper().strip()
        self.start = start
        self.end = end

    def load(self) -> pd.DataFrame:
        df = yf.download(
            self.ticker,
            start=self.start,
            end=self.end,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,   # fixed: was multi_level_column
        )
        if df.empty:
            raise ValueError(
                f"No data returned for {self.ticker} "
                f"between {self.start} and {self.end}."
            )
        df.index = pd.to_datetime(df.index)
        return df
