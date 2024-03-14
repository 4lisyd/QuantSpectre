"""Static visualisation using matplotlib and seaborn.

Generates:
  1. Price series overlay
  2. Spread and z-score
  3. Equity curve with drawdown
  4. Trade return distribution
  5. Distribution fit comparison (Normal vs Student-t)

All output saved to the results/ directory.
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

# Style
sns.set_style("whitegrid")
sns.set_palette("muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def plot_prices_and_spread(
    log_prices: pd.DataFrame,
    spread: pd.Series,
    mu: float,
    hedge_ratio: float,
    tickers: list,
    save: bool = True,
) -> plt.Figure:
    """Price overlay and spread chart."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Prices
    for col in log_prices.columns:
        ax1.plot(log_prices.index, log_prices[col], label=col, linewidth=1.2)
    ax1.set_ylabel("Log Price")
    ax1.set_title(f"Log Prices: {tickers[0]} vs {tickers[1]}")
    ax1.legend(loc="upper left")

    # Spread
    ax2.plot(spread.index, spread.values, color="steelblue", linewidth=0.8, label="Spread")
    ax2.axhline(mu, color="crimson", linestyle="--", linewidth=1.0, label=f"OU Mean (μ = {mu:.4f})")
    ax2.fill_between(
        spread.index,
        mu - 2 * spread.std(),
        mu + 2 * spread.std(),
        alpha=0.15,
        color="gray",
        label="±2σ band",
    )
    ax2.set_ylabel("Spread")
    ax2.set_title(f"Spread: {tickers[0]} − {hedge_ratio:.3f} × {tickers[1]}")
    ax2.legend(loc="upper left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "price_and_spread.png"
        fig.savefig(path)
    return fig


def plot_zscore_signals(
    zscore: pd.Series,
    signals: pd.DataFrame,
    entry_threshold: float,
    stop_loss_threshold: float,
    save: bool = True,
) -> plt.Figure:
    """Z-score with entry/exit signals overlaid."""
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(zscore.index, zscore.values, color="steelblue", linewidth=0.6, label="Z-score")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.axhline(entry_threshold, color="darkorange", linestyle="--", linewidth=0.8, label=f"±{entry_threshold} Entry")
    ax.axhline(-entry_threshold, color="darkorange", linestyle="--", linewidth=0.8)
    ax.axhline(stop_loss_threshold, color="crimson", linestyle=":", linewidth=0.8, label=f"±{stop_loss_threshold} Stop")
    ax.axhline(-stop_loss_threshold, color="crimson", linestyle=":", linewidth=0.8)

    # Mark entry/exit points
    entries_long = signals.index[signals["trade_action"] == "enter_long"]
    entries_short = signals.index[signals["trade_action"] == "enter_short"]
    exits = signals.index[(signals["trade_action"] == "exit") | (signals["trade_action"] == "stop_loss")]

    if len(entries_long) > 0:
        ax.scatter(entries_long, zscore.loc[entries_long], color="green", marker="^", s=30, label="Long Entry", zorder=5)
    if len(entries_short) > 0:
        ax.scatter(entries_short, zscore.loc[entries_short], color="red", marker="v", s=30, label="Short Entry", zorder=5)
    if len(exits) > 0:
        ax.scatter(exits, zscore.loc[exits], color="gray", marker="o", s=20, alpha=0.6, label="Exit / Stop", zorder=5)

    ax.set_ylabel("Z-score")
    ax.set_title(f"Spread Z-score & Trade Signals (Entry = ±{entry_threshold})")
    ax.legend(loc="upper left", ncol=3, fontsize="small")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "zscore_signals.png"
        fig.savefig(path)
    return fig


def plot_equity_curve(
    equity: pd.Series,
    drawdown: pd.Series,
    metrics: Dict,
    save: bool = True,
) -> plt.Figure:
    """Equity curve with drawdown overlay."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(equity.index, equity.values, color="steelblue", linewidth=1.0)
    ax1.fill_between(equity.index, equity.iloc[0], equity.values, alpha=0.15, color="steelblue")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.set_title(
        f"Equity Curve | Sharpe = {metrics['sharpe_ratio']:.2f} | "
        f"MaxDD = {metrics['max_drawdown_pct']:.1f}% | "
        f"Hit Rate = {metrics['hit_rate_pct']:.1f}%"
    )

    ax2.fill_between(drawdown.index, 0, drawdown.values * 100, color="crimson", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "equity_curve.png"
        fig.savefig(path)
    return fig


def plot_trade_distribution(
    trade_log: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Histogram of trade returns."""
    fig, ax = plt.subplots(figsize=(10, 5))

    returns_pct = trade_log["trade_return_pct"].values
    colors = ["forestgreen" if r >= 0 else "crimson" for r in returns_pct]

    ax.bar(range(len(returns_pct)), returns_pct, color=colors, alpha=0.8, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.5)

    ax.set_xlabel("Trade Number")
    ax.set_ylabel("Return (%)")
    ax.set_title(f"Trade Returns (n = {len(returns_pct)}, Hit Rate = {trade_log['win'].mean()*100:.1f}%)")
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "trade_distribution.png"
        fig.savefig(path)
    return fig


def plot_distribution_fit(
    returns: pd.Series,
    fit_results: Dict,
    save: bool = True,
) -> plt.Figure:
    """Overlay histogram of returns with fitted Normal and Student-t densities."""
    from scipy.stats import norm as norm_dist, t as t_dist

    fig, ax = plt.subplots(figsize=(10, 5))

    data = returns.dropna().values
    n_bins = max(30, int(np.sqrt(len(data))))
    ax.hist(data, bins=n_bins, density=True, alpha=0.5, color="steelblue", edgecolor="white", label="Empirical")

    x_range = np.linspace(data.min() * 1.2, data.max() * 1.2, 500)

    # Normal fit
    mu_n = fit_results["normal"]["mu"]
    sigma_n = fit_results["normal"]["sigma"]
    ax.plot(x_range, norm_dist.pdf(x_range, mu_n, sigma_n), "darkorange", linewidth=2, label=f"Normal (μ={mu_n:.4f}, σ={sigma_n:.4f})")

    # Student-t fit
    nu_t = fit_results["student_t"]["nu"]
    mu_t = fit_results["student_t"]["mu"]
    sigma_t = fit_results["student_t"]["sigma"]
    ax.plot(x_range, t_dist.pdf(x_range, df=nu_t, loc=mu_t, scale=sigma_t), "forestgreen", linewidth=2, label=f"Student-t (ν={nu_t:.1f}, μ={mu_t:.4f}, σ={sigma_t:.4f})")

    ax.set_xlabel("Daily Strategy Return")
    ax.set_ylabel("Density")
    ax.set_title("Return Distribution: Normal vs Student-t Fit")
    ax.legend(loc="upper right")
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "distribution_fit.png"
        fig.savefig(path)
    return fig


def plot_dynamic_beta(
    kalman_result: Dict,
    static_beta: float,
    save: bool = True,
) -> plt.Figure:
    """Plot the Kalman-estimated dynamic hedge ratio against the static beta."""
    fig, ax = plt.subplots(figsize=(12, 5))

    beta_smoothed = kalman_result["beta_smoothed"]
    n = len(beta_smoothed)

    ax.plot(range(n), beta_smoothed, color="steelblue", linewidth=1.2, label="Kalman Smoothed β(t)")
    ax.axhline(static_beta, color="crimson", linestyle="--", linewidth=1.0, label=f"Static β = {static_beta:.3f}")

    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Hedge Ratio (β)")
    ax.set_title("Dynamic Hedge Ratio: Kalman Filter vs Static Estimate")
    ax.legend(loc="upper left")
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / "dynamic_beta.png"
        fig.savefig(path)
    return fig


def close_all():
    """Close all matplotlib figures to free memory."""
    plt.close("all")
