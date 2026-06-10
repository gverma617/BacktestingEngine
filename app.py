"""
app.py  –  Streamlit backtesting dashboard.
Run: streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_loader import DataLoader
from src.strategy import SMAStrategy, RSIStrategy, MeanReversionStrategy, BuyAndHoldStrategy
from src.backtester import Backtester
from src.performance import PerformanceAnalyzer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Backtesting Engine", page_icon="📈", layout="wide")
st.title("📈 Strategy Backtesting Engine")
st.caption("Backtest trading strategies on any Yahoo Finance ticker.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    ticker    = st.text_input("Ticker Symbol", value="AAPL").upper().strip()
    start_dt  = st.date_input("Start Date",  value=pd.Timestamp("2020-01-01"))
    end_dt    = st.date_input("End Date",    value=pd.Timestamp("2024-01-01"))
    strategy  = st.selectbox("Strategy", ["SMA Crossover", "RSI", "Mean Reversion", "Buy & Hold"])

    st.divider()

    if strategy == "SMA Crossover":
        short_win = st.slider("Short Window", 5,  100, 50)
        long_win  = st.slider("Long Window",  50, 500, 200)
    elif strategy == "RSI":
        rsi_win   = st.slider("RSI Window",  5,  50, 14)
        oversold  = st.slider("Oversold",    10, 45, 30)
        overbought= st.slider("Overbought",  55, 90, 70)
    elif strategy == "Mean Reversion":
        mr_win    = st.slider("Window",      5,  100, 20)
        z_thresh  = st.slider("Z-Threshold", 0.5, 3.0, 1.5, step=0.1)

    st.divider()
    capital    = st.number_input("Initial Capital ($)", value=10_000, step=1000)
    commission = st.number_input("Commission (%)", value=0.1, step=0.01, format="%.2f")
    rfr        = st.number_input("Risk-Free Rate (%)", value=5.0, step=0.1, format="%.1f")

    run = st.button("▶ Run Backtest", use_container_width=True, type="primary")

# ── Load data & run ───────────────────────────────────────────────────────────
if run or "results" not in st.session_state:
    with st.spinner(f"Fetching {ticker} data…"):
        try:
            loader = DataLoader(ticker, str(start_dt), str(end_dt))
            df_raw = loader.load()
        except Exception as e:
            st.error(f"Could not load data: {e}")
            st.stop()

    prices = df_raw["Close"].squeeze()

    with st.spinner("Running backtest…"):
        if strategy == "SMA Crossover":
            strat_obj = SMAStrategy(short_win, long_win)
        elif strategy == "RSI":
            strat_obj = RSIStrategy(rsi_win, oversold, overbought)
        elif strategy == "Mean Reversion":
            strat_obj = MeanReversionStrategy(mr_win, z_thresh)
        else:
            strat_obj = BuyAndHoldStrategy()

        pos = strat_obj.get_positions(prices)
        bt  = Backtester(prices, pos, initial_capital=float(capital),
                         commission=float(commission) / 100)
        result_df = bt.run()
        trades_df = bt.trades

        bh_pos    = BuyAndHoldStrategy().get_positions(prices)
        bh_bt     = Backtester(prices, bh_pos, initial_capital=float(capital),
                               commission=float(commission) / 100)
        bh_df     = bh_bt.run()

        pa = PerformanceAnalyzer(result_df["portfolio_value"], risk_free_rate=rfr / 100)

    st.session_state["results"]   = result_df
    st.session_state["bh_df"]     = bh_df
    st.session_state["trades_df"] = trades_df
    st.session_state["pa"]        = pa
    st.session_state["prices"]    = prices
    st.session_state["strategy"]  = strategy
    st.session_state["ticker"]    = ticker

# ── Display ───────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.info("Configure the sidebar and click ▶ Run Backtest.")
    st.stop()

result_df = st.session_state["results"]
bh_df     = st.session_state["bh_df"]
trades_df = st.session_state["trades_df"]
pa        = st.session_state["pa"]
prices    = st.session_state["prices"]

# Metric cards
m = pa.all_metrics(trades_df)
cols = st.columns(4)
labels = ["Total Return", "CAGR", "Sharpe Ratio", "Max Drawdown"]
for col, lbl in zip(cols, labels):
    val = m[lbl]
    delta = None
    if lbl == "Total Return":
        bh_pa  = PerformanceAnalyzer(bh_df["portfolio_value"])
        bh_ret = f"{bh_pa.total_return()*100:.2f}%"
        delta  = f"B&H: {bh_ret}"
    col.metric(lbl, val, delta)

cols2 = st.columns(4)
for col, lbl in zip(cols2, ["Ann. Volatility", "VaR (95%)", "Win Rate", "Num Trades"]):
    col.metric(lbl, m.get(lbl, "—"))

st.divider()

# Portfolio value chart
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=result_df.index, y=result_df["portfolio_value"],
    mode="lines", name=st.session_state["strategy"],
    line=dict(color="#EF553B", width=2)
))
fig1.add_trace(go.Scatter(
    x=bh_df.index, y=bh_df["portfolio_value"],
    mode="lines", name="Buy & Hold",
    line=dict(color="#636EFA", width=2, dash="dot")
))
fig1.update_layout(
    title="Portfolio Value vs Buy & Hold",
    xaxis_title="Day", yaxis_title="Value ($)",
    template="plotly_dark", height=380,
    legend=dict(orientation="h", y=1.08)
)
st.plotly_chart(fig1, use_container_width=True)

# Price + signals chart
signals = trades_df
buys  = signals[signals["action"] == "BUY"]
sells = signals[signals["action"] == "SELL"]

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=prices.index, y=prices.values,
    mode="lines", name="Price",
    line=dict(color="#AB63FA", width=1.5)
))
if not buys.empty:
    fig2.add_trace(go.Scatter(
        x=buys.index, y=prices.iloc[buys.index].values,
        mode="markers", name="BUY",
        marker=dict(symbol="triangle-up", color="#00CC96", size=10)
    ))
if not sells.empty:
    fig2.add_trace(go.Scatter(
        x=sells.index, y=prices.iloc[sells.index].values,
        mode="markers", name="SELL",
        marker=dict(symbol="triangle-down", color="#EF553B", size=10)
    ))
fig2.update_layout(
    title=f"{st.session_state['ticker']} Price + Trade Signals",
    xaxis_title="Day", yaxis_title="Price ($)",
    template="plotly_dark", height=340,
    legend=dict(orientation="h", y=1.08)
)
st.plotly_chart(fig2, use_container_width=True)

# Drawdown chart
portfolio = result_df["portfolio_value"]
drawdown  = (portfolio - portfolio.cummax()) / portfolio.cummax() * 100
fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=drawdown.index, y=drawdown.values,
    fill="tozeroy", mode="lines", name="Drawdown",
    line=dict(color="#EF553B", width=1.5),
    fillcolor="rgba(239,85,59,0.2)"
))
fig3.update_layout(
    title="Drawdown (%)",
    xaxis_title="Day", yaxis_title="Drawdown (%)",
    template="plotly_dark", height=280
)
st.plotly_chart(fig3, use_container_width=True)

# Trade log
with st.expander("📋 Trade Log"):
    if trades_df.empty:
        st.write("No trades generated.")
    else:
        st.dataframe(trades_df, use_container_width=True)
