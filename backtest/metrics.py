"""Performance metrics for strategy evaluation.

Exports a formatted summary of backtest results.
"""

from typing import Dict


def format_metrics(metrics: Dict) -> str:
    """Produce a nicely formatted string of performance metrics.

    Parameters
    ----------
    metrics : dict
        Output from backtest.engine._compute_metrics().

    Returns
    -------
    str
        Formatted summary.
    """
    lines = [
        "=" * 60,
        "PERFORMANCE METRICS",
        "=" * 60,
        f"  Period:              {metrics['start_date']} to {metrics['end_date']}",
        f"  Trading days:        {metrics['n_days']} ({metrics['n_years']} years)",
        f"  Total trades:        {metrics['n_trades']}",
        "",
        "  Returns",
        f"    Total return:      {metrics['total_return_pct']:8.2f}%",
        f"    Annualised return: {metrics['annualised_return_pct']:8.2f}%",
        f"    Annualised vol:    {metrics['annualised_volatility_pct']:8.2f}%",
        "",
        "  Risk-Adjusted",
        f"    Sharpe ratio:      {metrics['sharpe_ratio']:8.3f}",
        f"    Sortino ratio:     {metrics['sortino_ratio']:8.3f}",
        f"    Calmar ratio:      {metrics['calmar_ratio']:8.3f}",
        f"    Max drawdown:      {metrics['max_drawdown_pct']:8.2f}%",
        "",
        "  Trade Statistics",
        f"    Hit rate:          {metrics['hit_rate_pct']:8.1f}%",
        f"    Avg win:           {metrics['avg_win_pct']:8.2f}%",
        f"    Avg loss:          {metrics['avg_loss_pct']:8.2f}%",
        f"    Profit factor:     {metrics['profit_factor']:8.2f}",
        f"    Max consec wins:   {metrics['max_consecutive_wins']:8d}",
        f"    Max consec losses: {metrics['max_consecutive_losses']:8d}",
    ]

    if metrics.get("tracking_error_pct") is not None:
        lines += [
            "",
            "  Benchmark-Relative",
            f"    Tracking error:   {metrics['tracking_error_pct']:8.2f}%",
            f"    Information ratio:{metrics['information_ratio']:8.3f}",
        ]

    lines += ["", "=" * 60]
    return "\n".join(lines)
