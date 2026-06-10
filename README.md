# Strategy Backtesting Engine

A production-grade trading strategy backtesting engine built in Python. Test 4 different strategies on any stock ticker using historical data from Yahoo Finance, with a live Streamlit dashboard for interactive exploration.

---

## What It Does

Choose a ticker (e.g. AAPL, TSLA, SPY), a date range, and a strategy — the engine simulates how that strategy would have performed historically, compares it against Buy & Hold, and shows all key metrics and charts.

---

## Project Structure

```
backtesting_engine/
├── src/
│   ├── data_loader.py      # Yahoo Finance data fetching via yfinance
│   ├── strategy.py         # SMA Crossover, RSI, Mean Reversion, Buy & Hold
│   ├── backtester.py       # Core simulation engine with commission modelling
│   └── performance.py      # Metrics: Return, Sharpe, VaR, Drawdown, Win Rate
├── tests/
│   ├── test_strategy.py    # 16 tests
│   ├── test_backtester.py  # 13 tests
│   └── test_performance.py # 19 tests
├── app.py                  # Streamlit dashboard
├── run_backtest.py         # CLI entry point
└── requirements.txt
```

---

## Running the Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`. Select a ticker, strategy, and date range in the sidebar.

---

## Running Tests

```bash
pytest tests/ -v
```

48 tests, all using synthetic data — no network calls required.

---

## Strategies

| Strategy | Logic | Best For |
|---|---|---|
| SMA Crossover | BUY when 50-day MA crosses above 200-day MA (Golden Cross) | Trending markets |
| RSI | BUY when RSI < 30 (oversold), SELL when RSI > 70 (overbought) | Range-bound markets |
| Mean Reversion | BUY when price drops >1.5 std devs below rolling mean | Volatile, mean-reverting assets |
| Buy & Hold | Buy on day 1, hold forever | Benchmark comparison |

---

## Output Metrics

| Metric | Description |
|---|---|
| Total Return | Overall % gain/loss |
| Annualised Return (CAGR) | Compounded yearly growth rate |
| Annualised Volatility | Daily std dev × √252 |
| Sharpe Ratio | (Return - Risk-Free) / Volatility |
| VaR (95%) | Worst expected 1-day loss, 95% of the time |
| Max Drawdown | Largest peak-to-trough decline |
| Win Rate | % of trades that were profitable |
| Num Trades | Total buy entries executed |

---

## Key Engineering Decisions

**Why vectorized backtesting (not event-driven)?**
Vectorized simulation runs in milliseconds using pandas operations. Event-driven is more realistic for live trading but unnecessary for strategy research.

**Why commission modelling?**
Ignoring transaction costs overstates strategy performance. Even 0.1% per trade compounds significantly over hundreds of trades.

**Why synthetic test data?**
Tests that depend on live Yahoo Finance data break on API changes or rate limits. Synthetic DataFrames give deterministic, instant, offline test results.

**Why Buy & Hold as benchmark?**
Most active strategies underperform simple Buy & Hold after costs. Showing the comparison honestly is what professional quant research demands.

---

## Tech Stack

- Python 3.10, pandas, NumPy
- yfinance (live data), Streamlit, Plotly
- pytest, pytest-cov
