"""Interactive Plotly visualisations for the web/notebook.

Generates HTML files saved to results/:
  1. Interactive spread + z-score chart
  2. Interactive equity curve with drawdown
  3. Volatility surface (if GARCH fitted)
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def interactive_spread_zscore(
    spread: pd.Series,
    zscore: pd.Series,
    mu: float,
    entry_threshold: float,
    stop_loss_threshold: float,
    signals: pd.DataFrame,
    hedge_ratio: float,
    tickers: list,
    save: bool = True,
    output_filename: str = "spread_zscore.html",
) -> go.Figure:
    """Create an interactive Plotly chart of spread and z-score with trade signals.

    Parameters
    ----------
    spread, zscore : pd.Series
        Spread and z-score series.
    mu : float
        OU long-run mean.
    entry_threshold, stop_loss_threshold : float
        Signal thresholds.
    signals : pd.DataFrame
        Trade signals with 'trade_action' column.
    hedge_ratio : float
        Hedge ratio.
    tickers : list
        Asset ticker names.
    save : bool
        Save to HTML.
    output_filename : str
        Output filename.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"Spread: {tickers[0]} − {hedge_ratio:.3f} × {tickers[1]}",
            "Z-score with Trade Signals",
        ),
    )

    # Spread trace
    fig.add_trace(
        go.Scatter(
            x=spread.index, y=spread.values,
            mode="lines", name="Spread",
            line=dict(color="steelblue", width=1.2),
        ),
        row=1, col=1,
    )
    fig.add_hline(y=mu, line_dash="dash", line_color="crimson",
                  annotation_text=f"OU Mean = {mu:.4f}", row=1, col=1)

    # Z-score trace
    fig.add_trace(
        go.Scatter(
            x=zscore.index, y=zscore.values,
            mode="lines", name="Z-score",
            line=dict(color="steelblue", width=0.8),
        ),
        row=2, col=1,
    )
    fig.add_hline(y=0, line_color="black", line_width=0.5, row=2, col=1)
    fig.add_hline(y=entry_threshold, line_dash="dash", line_color="darkorange",
                  annotation_text=f"+{entry_threshold}", row=2, col=1)
    fig.add_hline(y=-entry_threshold, line_dash="dash", line_color="darkorange", row=2, col=1)
    fig.add_hline(y=stop_loss_threshold, line_dash="dot", line_color="crimson", row=2, col=1)
    fig.add_hline(y=-stop_loss_threshold, line_dash="dot", line_color="crimson", row=2, col=1)

    # Trade signals as markers
    for action, color, symbol, label in [
        ("enter_long", "green", "triangle-up", "Long Entry"),
        ("enter_short", "red", "triangle-down", "Short Entry"),
    ]:
        mask = signals["trade_action"] == action
        if mask.any():
            idx = signals.index[mask]
            fig.add_trace(
                go.Scatter(
                    x=idx, y=zscore.loc[idx],
                    mode="markers", name=label,
                    marker=dict(color=color, symbol=symbol, size=8),
                ),
                row=2, col=1,
            )

    fig.update_layout(
        title_text=f"Pairs Trading Signals: {tickers[0]} / {tickers[1]}",
        height=700,
        hovermode="x unified",
        showlegend=True,
    )
    fig.update_xaxes(title_text="Date", row=2, col=1)

    if save:
        path = RESULTS_DIR / output_filename
        fig.write_html(path)

    return fig


def interactive_equity_curve(
    equity: pd.Series,
    drawdown: pd.Series,
    metrics: Dict,
    trade_log: Optional[pd.DataFrame] = None,
    save: bool = True,
    output_filename: str = "equity_curve_interactive.html",
) -> go.Figure:
    """Interactive equity curve with drawdown ribbon.

    Parameters
    ----------
    equity : pd.Series
        Portfolio value.
    drawdown : pd.Series
        Drawdown series (negative values).
    metrics : dict
        Performance metrics.
    trade_log : pd.DataFrame, optional
        Trade log for annotations.
    save : bool
        Save to HTML.
    output_filename : str
        Output filename.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity Curve", "Drawdown (%)"),
    )

    fig.add_trace(
        go.Scatter(
            x=equity.index, y=equity.values,
            mode="lines", name="Equity",
            fill="tozeroy",
            line=dict(color="steelblue", width=1.5),
            fillcolor="rgba(70, 130, 180, 0.15)",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=drawdown.index, y=drawdown.values * 100,
            mode="lines", name="Drawdown",
            fill="tozeroy",
            line=dict(color="crimson", width=1.0),
            fillcolor="rgba(220, 20, 60, 0.2)",
        ),
        row=2, col=1,
    )

    title = (
        f"Pairs Trading — Sharpe: {metrics['sharpe_ratio']:.2f} | "
        f"MaxDD: {metrics['max_drawdown_pct']:.1f}% | "
        f"Hit Rate: {metrics['hit_rate_pct']:.1f}% | "
        f"{metrics['n_trades']} trades"
    )
    fig.update_layout(title_text=title, height=600, hovermode="x unified")
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    if save:
        path = RESULTS_DIR / output_filename
        fig.write_html(path)

    return fig


def interactive_correlation_heatmap(
    returns: pd.DataFrame,
    save: bool = True,
    output_filename: str = "correlation_heatmap.html",
) -> go.Figure:
    """Interactive correlation heatmap of returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns for multiple assets.
    save : bool
        Save to HTML.
    output_filename : str
        Output filename.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    corr = returns.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 3),
            texttemplate="%{text}",
            textfont={"size": 12},
        )
    )
    fig.update_layout(
        title="Return Correlation Heatmap",
        width=500,
        height=450,
    )

    if save:
        path = RESULTS_DIR / output_filename
        fig.write_html(path)

    return fig
