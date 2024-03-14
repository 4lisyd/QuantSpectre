"""Vectorised backtesting engine for the pairs trading strategy.

The engine tracks:
    - Daily P&L (net of transaction costs)
    - Cumulative equity curve
    - Trade log (entry/exit dates, P&L per trade)
    - Position sizes
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def run_backtest(
    strategy_returns: pd.DataFrame,
    initial_capital: float = 1_000_000,
    benchmark_returns: Optional[pd.Series] = None,
) -> Dict:
    """Execute the backtest and compute performance statistics.

    Parameters
    ----------
    strategy_returns : pd.DataFrame
        From trading_rules.compute_strategy_returns().
        Must have 'strategy_return' column.
    initial_capital : float
        Starting capital.
    benchmark_returns : pd.Series, optional
        Benchmark return series (e.g., S&P 500, or equal-weighted portfolio).

    Returns
    -------
    dict
        Equity curve, trade log, performance metrics.
    """
    ret = strategy_returns["strategy_return"].fillna(0)

    # Equity curve
    equity = initial_capital * (1 + ret).cumprod()
    equity.name = "equity"

    # Daily P&L
    pnl = equity.diff().fillna(0)

    # Drawdown series
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    drawdown.name = "drawdown"

    # Trade log: extract trades from action column
    trade_log = _build_trade_log(
        ret=strategy_returns["strategy_return"],
        action=strategy_returns["trade_action"],
        position=strategy_returns["position"],
    )

    # Performance metrics
    metrics = _compute_metrics(
        returns=ret,
        equity=equity,
        drawdown=drawdown,
        trade_log=trade_log,
        initial_capital=initial_capital,
        benchmark_returns=benchmark_returns,
    )

    return {
        "equity": equity,
        "drawdown": drawdown,
        "daily_pnl": pnl,
        "trade_log": trade_log,
        "metrics": metrics,
    }


def _build_trade_log(
    ret: pd.Series,
    action: pd.Series,
    position: pd.Series,
) -> pd.DataFrame:
    """Extract individual trades from the position and action series.

    Returns a DataFrame with one row per completed trade,
    showing entry/exit dates, holding period, P&L, and return.
    """
    trades = []
    in_trade = False
    entry_idx = None
    entry_action = None
    cumulative_ret = 0.0

    for i in range(len(ret)):
        act = action.iloc[i]
        r = ret.iloc[i]
        dt = ret.index[i]

        if "enter" in str(act):
            if not in_trade:
                in_trade = True
                entry_idx = i
                entry_action = str(act)
                cumulative_ret = r
            else:
                # Already in a trade (edge case)
                cumulative_ret += r

        elif "exit" in str(act) or "stop_loss" in str(act):
            if in_trade:
                cumulative_ret += r
                trade_return = np.exp(cumulative_ret) - 1
                trades.append(
                    {
                        "entry_date": ret.index[entry_idx],
                        "exit_date": dt,
                        "entry_action": entry_action,
                        "exit_action": str(act),
                        "holding_days": i - entry_idx,
                        "cumulative_log_return": float(cumulative_ret),
                        "trade_return_pct": float(trade_return * 100),
                        "win": cumulative_ret > 0,
                    }
                )
                in_trade = False
                entry_idx = None
                cumulative_ret = 0.0

        elif in_trade:
            cumulative_ret += r

    # Close open trade at the end if still in position
    if in_trade:
        trade_return = np.exp(cumulative_ret) - 1
        trades.append(
            {
                "entry_date": ret.index[entry_idx],
                "exit_date": ret.index[-1],
                "entry_action": entry_action,
                "exit_action": "forced_close",
                "holding_days": len(ret) - 1 - entry_idx,
                "cumulative_log_return": float(cumulative_ret),
                "trade_return_pct": float(trade_return * 100),
                "win": cumulative_ret > 0,
            }
        )

    if not trades:
        return pd.DataFrame(
            columns=[
                "entry_date", "exit_date", "entry_action", "exit_action",
                "holding_days", "cumulative_log_return", "trade_return_pct", "win",
            ]
        )

    return pd.DataFrame(trades)


def _compute_metrics(
    returns: pd.Series,
    equity: pd.Series,
    drawdown: pd.Series,
    trade_log: pd.DataFrame,
    initial_capital: float = 1_000_000,
    benchmark_returns: Optional[pd.Series] = None,
) -> Dict:
    """Compute standard performance metrics."""
    n_days = len(returns)
    n_years = n_days / 252

    # Total return
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)

    # Annualised return
    ann_return = float((1 + total_return) ** (1 / n_years) - 1) if n_years > 0 else 0.0

    # Annualised volatility
    ann_vol = float(returns.std() * np.sqrt(252))

    # Sharpe ratio
    rf_daily = 0.0  # Assume risk-free rate of 0 for simplicity
    sharpe = float((returns.mean() - rf_daily) / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0

    # Sortino ratio (downside deviation)
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() if len(downside_returns) > 0 else 0.0
    sortino = float((returns.mean() - rf_daily) / downside_std * np.sqrt(252)) if downside_std > 0 else 0.0

    # Calmar ratio
    max_dd = float(drawdown.min())
    calmar = float(ann_return / abs(max_dd)) if max_dd != 0 else 0.0

    # Hit rate
    n_trades = len(trade_log)
    if n_trades > 0:
        n_wins = trade_log["win"].sum()
        hit_rate = float(n_wins / n_trades)
        avg_win = float(trade_log[trade_log["win"]]["trade_return_pct"].mean()) if n_wins > 0 else 0.0
        avg_loss = float(trade_log[~trade_log["win"]]["trade_return_pct"].mean()) if n_trades > n_wins else 0.0
    else:
        hit_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0

    # Profit factor
    if n_trades > 0:
        total_gain = float(trade_log[trade_log["win"]]["trade_return_pct"].sum()) if n_wins > 0 else 0.0
        total_loss = float(abs(trade_log[~trade_log["win"]]["trade_return_pct"].sum())) if n_trades > n_wins else 0.0
        profit_factor = float(total_gain / total_loss) if total_loss > 0 else float("inf")
    else:
        profit_factor = 0.0

    # Maximum consecutive wins / losses
    if n_trades > 0:
        wins = trade_log["win"].values
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_streak = 0
        for w in wins:
            if w:
                if current_streak > 0:
                    current_streak += 1
                else:
                    max_consecutive_losses = max(max_consecutive_losses, abs(current_streak))
                    current_streak = 1
            else:
                if current_streak < 0:
                    current_streak -= 1
                else:
                    max_consecutive_wins = max(max_consecutive_wins, current_streak)
                    current_streak = -1
        if current_streak > 0:
            max_consecutive_wins = max(max_consecutive_wins, current_streak)
        else:
            max_consecutive_losses = max(max_consecutive_losses, abs(current_streak))
    else:
        max_consecutive_wins = 0
        max_consecutive_losses = 0

    # Benchmark-relative metrics
    tracking_error = None
    information_ratio = None
    if benchmark_returns is not None:
        aligned_bench = benchmark_returns.reindex(returns.index).fillna(0)
        excess = returns - aligned_bench
        tracking_error = float(excess.std() * np.sqrt(252))
        information_ratio = float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0

    return {
        "initial_capital": initial_capital,
        "final_equity": float(equity.iloc[-1]),
        "total_return_pct": float(total_return * 100),
        "annualised_return_pct": float(ann_return * 100),
        "annualised_volatility_pct": float(ann_vol * 100),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown_pct": float(max_dd * 100),
        "n_trades": n_trades,
        "hit_rate_pct": float(hit_rate * 100),
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "profit_factor": profit_factor,
        "max_consecutive_wins": max_consecutive_wins,
        "max_consecutive_losses": max_consecutive_losses,
        "tracking_error_pct": float(tracking_error * 100) if tracking_error is not None else None,
        "information_ratio": information_ratio,
        "n_days": n_days,
        "n_years": round(n_years, 2),
        "start_date": str(equity.index[0].date()),
        "end_date": str(equity.index[-1].date()),
    }
