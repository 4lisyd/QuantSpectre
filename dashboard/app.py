"""
QuantSpectre — Interactive Dashboard
======================================
Streamlit app for parameter tuning and backtest exploration.

Usage:
    streamlit run dashboard/app.py

Adjust sliders for entry threshold, stop-loss, lookback window, etc.,
and watch the equity curve and trade log update in real time.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data.data_loader import fetch_prices, split_data
from stats_models.cointegration import johansen_test, compute_spread
from stats_models.ou_process import ou_mle
from stats_models.garch_model import fit_garch
from strategy.trading_rules import (
    compute_zscore,
    generate_signals,
    compute_strategy_returns,
)
from backtest.engine import run_backtest

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="QuantSpectre Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("QuantSpectre — Statistical Pairs Trading")
st.markdown(
    """
    **Interactive dashboard for parameter tuning and backtest exploration.**
    Adjust the controls in the sidebar to see how the strategy responds.
    """
)

# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------
st.sidebar.header("Strategy Parameters")

entry_threshold = st.sidebar.slider(
    "Entry Z-score Threshold",
    min_value=0.5,
    max_value=3.5,
    value=2.0,
    step=0.1,
    help="Enter a trade when |z-score| exceeds this value.",
)

stop_loss_threshold = st.sidebar.slider(
    "Stop-Loss Z-score Threshold",
    min_value=2.0,
    max_value=5.0,
    value=3.5,
    step=0.1,
    help="Emergency exit when |z-score| exceeds this.",
)

transaction_cost = st.sidebar.slider(
    "Transaction Cost (bps round-trip)",
    min_value=0,
    max_value=50,
    value=5,
    step=1,
    help="Transaction cost in basis points (0.05 per bp).",
)

target_vol = st.sidebar.slider(
    "Target Annual Volatility (%)",
    min_value=5,
    max_value=30,
    value=15,
    step=1,
    help="Desired annualised portfolio volatility for position sizing.",
)

use_sim = st.sidebar.checkbox(
    "Use simulated data",
    value=False,
    help="Skip Yahoo Finance download and use synthetic cointegrated data.",
)

run_button = st.sidebar.button("▶ Run Backtest", width='stretch')

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **About QuantSpectre**
    
    A cointegration-based statistical arbitrage system 
    using rigorous statistical methods:
    - Johansen cointegration test
    - OU process MLE for spread modelling
    - GARCH(1,1) for volatility scaling
    - Kalman filter for dynamic hedging
    """
)

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
if not run_button:
    st.info("👈 Adjust parameters in the sidebar and click **Run Backtest** to see results.")
    st.markdown("### Statistical Pipeline Overview")
    st.markdown(
        """
        1. **Data Ingestion** — Fetch GLD/SLV prices from Yahoo Finance (or simulated fallback)
        2. **Johansen Cointegration Test** — Confirm a stable long-run relationship
        3. **OU Process MLE** — Estimate mean-reversion speed & half-life of the spread
        4. **GARCH(1,1)** — Model time-varying volatility for position scaling
        5. **Signal Generation** — Z-score based entry/exit rules
        6. **Backtest** — Vectorised, transaction-cost-aware performance evaluation
        """
    )
    st.stop()


# ---------------------------------------------------------------------------
# Run backtest
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_data(use_sim_flag: bool):
    """Cache the data fetch."""
    return fetch_prices(
        tickers=("GLD", "SLV"),
        start_date="2019-01-01",
        end_date="2024-12-31",
        fallback_to_sim=not use_sim_flag,
    )


with st.spinner("Fetching data..."):
    data = load_data(use_sim)

log_prices = data["log_prices"]
prices = data["prices"]
returns = data["returns"]

# Split
in_sample_log, out_sample_log = split_data(log_prices, "2023-01-01")

# Johansen cointegration
with st.spinner("Running Johansen cointegration test..."):
    johansen = johansen_test(in_sample_log, det_order=0, k_ar_diff=1)
    if not johansen["is_cointegrated"]:
        st.error("❌ No cointegration detected. Try different assets or a longer sample.")
        st.stop()
    hedge_ratio = johansen["hedge_ratio_static"]

# OU MLE
with st.spinner("Fitting OU process..."):
    spread = compute_spread(in_sample_log, hedge_ratio)
    ou_result = ou_mle(spread, dt=1.0)

# GARCH
with st.spinner("Fitting GARCH(1,1)..."):
    spread_returns = spread.diff().dropna()
    garch_result = fit_garch(spread_returns)

# Signals
with st.spinner("Generating signals..."):
    full_spread = compute_spread(log_prices, hedge_ratio)
    full_zscore = compute_zscore(
        full_spread,
        mu=ou_result["mu"],
        sigma=ou_result["stationary_std"],
    )
    signals = generate_signals(
        zscore=full_zscore,
        spread=full_spread,
        entry_threshold=entry_threshold,
        exit_threshold=0.0,
        stop_loss_threshold=stop_loss_threshold,
    )

# Strategy returns
strategy_rets = compute_strategy_returns(
    signals=signals,
    log_returns=returns,
    hedge_ratio=hedge_ratio,
    transaction_cost_bps=transaction_cost,
)

# Backtest
bt_result = run_backtest(
    strategy_returns=strategy_rets,
    initial_capital=1_000_000,
)

metrics = bt_result["metrics"]
trade_log = bt_result["trade_log"]
equity = bt_result["equity"]
drawdown = bt_result["drawdown"]

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.3f}")
col2.metric("Max Drawdown", f"{metrics['max_drawdown_pct']:.1f}%", delta_color="inverse")
col3.metric("Hit Rate", f"{metrics['hit_rate_pct']:.1f}%")
col4.metric("Total Trades", str(metrics["n_trades"]))

col5, col6, col7, col8 = st.columns(4)
col5.metric("Annual Return", f"{metrics['annualised_return_pct']:.1f}%")
col6.metric("Annual Vol", f"{metrics['annualised_volatility_pct']:.1f}%")
col7.metric("Profit Factor", f"{metrics['profit_factor']:.2f}")
col8.metric("OU Half-Life", f"{ou_result['half_life']:.0f} days")

st.markdown("---")

# Equity curve
st.subheader("Equity Curve")
fig_eq = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    vertical_spacing=0.05, row_heights=[0.7, 0.3],
)
fig_eq.add_trace(
    go.Scatter(x=equity.index, y=equity.values, mode="lines",
              name="Equity", fill="tozeroy", line=dict(color="steelblue")),
    row=1, col=1,
)
fig_eq.add_trace(
    go.Scatter(x=drawdown.index, y=drawdown.values * 100,
              mode="lines", name="Drawdown", fill="tozeroy",
              line=dict(color="crimson")),
    row=2, col=1,
)
fig_eq.update_layout(height=450, hovermode="x unified", showlegend=False)
fig_eq.update_yaxes(title_text="Portfolio ($)", row=1, col=1)
fig_eq.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
st.plotly_chart(fig_eq, width='stretch')

# Spread & Z-score
st.subheader("Spread & Z-score")
fig_spread = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=("Spread", "Z-score with Signals"),
)
fig_spread.add_trace(
    go.Scatter(x=full_spread.index, y=full_spread.values,
              mode="lines", name="Spread", line=dict(color="steelblue", width=1)),
    row=1, col=1,
)
fig_spread.add_hline(y=ou_result["mu"], line_dash="dash", line_color="crimson",
                     row=1, col=1)
fig_spread.add_trace(
    go.Scatter(x=full_zscore.index, y=full_zscore.values,
              mode="lines", name="Z-score", line=dict(color="steelblue", width=0.8)),
    row=2, col=1,
)
fig_spread.add_hline(y=entry_threshold, line_dash="dash", line_color="orange", row=2, col=1)
fig_spread.add_hline(y=-entry_threshold, line_dash="dash", line_color="orange", row=2, col=1)
fig_spread.add_hline(y=stop_loss_threshold, line_dash="dot", line_color="red", row=2, col=1)
fig_spread.add_hline(y=-stop_loss_threshold, line_dash="dot", line_color="red", row=2, col=1)
fig_spread.add_hline(y=0, line_color="black", line_width=0.5, row=2, col=1)

# Trade markers
for action, color in [("enter_long", "green"), ("enter_short", "red")]:
    mask = signals["trade_action"] == action
    if mask.any():
        idx = signals.index[mask]
        fig_spread.add_trace(
            go.Scatter(x=idx, y=full_zscore.loc[idx],
                      mode="markers", name=action.replace("_", " ").title(),
                      marker=dict(color=color, size=6)),
            row=2, col=1,
        )

fig_spread.update_layout(height=500, hovermode="x unified")
st.plotly_chart(fig_spread, width='stretch')

# Trade log
st.subheader("Trade Log")
if len(trade_log) > 0:
    st.dataframe(
        trade_log.style.format({
            "trade_return_pct": "{:.2f}%",
            "cumulative_log_return": "{:.4f}",
        }),
        width='stretch',
        hide_index=True,
    )
else:
    st.write("No trades executed with these parameters.")

# OU parameter estimates
st.subheader("OU Process Estimates (MLE)")
st.markdown(
    f"""
    | Parameter | Estimate | Interpretation |
    |-----------|----------|----------------|
    | θ | {ou_result['theta']:.6f} | Mean-reversion speed |
    | μ | {ou_result['mu']:.6f} | Long-run spread mean |
    | σ | {ou_result['sigma']:.6f} | Instantaneous volatility |
    | Half-life | {ou_result['half_life']:.1f} days | Expected time for deviation to halve |
    | Stationary σ | {ou_result['stationary_std']:.6f} | Long-run spread volatility |
    """
)

# GARCH summary
garch_vol = garch_result["conditional_volatility"]
st.subheader("GARCH(1,1) Conditional Volatility")
st.markdown(
    f"""
    | Parameter | Value |
    |-----------|-------|
    | ω | {garch_result['omega']:.6e} |
    | α | {garch_result['alpha']:.4f} |
    | β | {garch_result['beta']:.4f} |
    | α + β | {garch_result['persistence']:.4f} |
    | Stationary? | {'Yes' if garch_result['is_stationary'] else 'No'} |
    """
)
fig_vol = go.Figure()
fig_vol.add_trace(
    go.Scatter(x=garch_vol.index, y=garch_vol.values * 100,
              mode="lines", name="Conditional Vol",
              fill="tozeroy", line=dict(color="steelblue"))
)
fig_vol.update_layout(
    title="GARCH Conditional Volatility (Spread Returns)",
    yaxis_title="Daily Vol (%)",
    height=300,
)
st.plotly_chart(fig_vol, width='stretch')

st.markdown("---")
st.caption("QuantSpectre — Statistical Pairs Trading System | MSc Statistics Portfolio Project")
