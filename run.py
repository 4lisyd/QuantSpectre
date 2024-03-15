#!/usr/bin/env python3
"""
QuantSpectre — Statistical Pairs Trading System
================================================
End-to-end pipeline for cointegration-based pairs trading on GLD/SLV.

Pipeline:
  1. Fetch data (yfinance or simulated fallback)
  2. Stationarity diagnostics (ADF, KPSS)
  3. Johansen cointegration test
  4. OU process MLE on the spread
  5. Kalman filter for dynamic hedge ratio
  6. GARCH volatility model
  7. Return distribution fitting + VaR/CVaR
  8. Signal generation & position sizing
  9. Backtest execution
 10. Performance metrics
 11. Visualisation (static + interactive)
 12. Statistical validation

Usage:
    python run.py           # Full pipeline
    python run.py --sim     # Use simulated data only
    python run.py --skip-kalman  # Skip Kalman filter (faster)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from data.data_loader import fetch_prices, split_data
from stats_models.stationarity import adf_test, kpss_test, joint_stationarity_test
from stats_models.cointegration import (
    johansen_test,
    compute_spread,
    compute_hedge_ratio_ols,
)
from stats_models.ou_process import ou_mle
from stats_models.kalman_filter import kalman_filter, kalman_spread
from stats_models.garch_model import fit_garch
from stats_models.distributions import (
    fit_distributions,
    var_cvar_normal,
    var_cvar_t,
    empirical_var,
    empirical_cvar,
)
from stats_models.diagnostics import run_all_diagnostics
from strategy.trading_rules import (
    compute_zscore,
    generate_signals,
    compute_strategy_returns,
)
from backtest.engine import run_backtest
from backtest.metrics import format_metrics
from visualization import charts, interactive

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TICKERS = ("GLD", "SLV")
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
SPLIT_DATE = "2023-01-01"
INITIAL_CAPITAL = 1_000_000.0
ENTRY_THRESHOLD = 2.0
STOP_LOSS_THRESHOLD = 3.5
TRANSACTION_COST_BPS = 5

SEPARATOR = "\n" + "=" * 70 + "\n"


def run_pipeline(use_sim: bool = False, skip_kalman: bool = False) -> None:
    """Execute the full statistical trading pipeline."""

    # ===================================================================
    # 1. DATA FETCH
    # ===================================================================
    print(SEPARATOR + " STEP 1: DATA INGESTION " + SEPARATOR)
    try:
        data = fetch_prices(
            tickers=TICKERS,
            start_date=START_DATE,
            end_date=END_DATE,
            fallback_to_sim=use_sim,
            use_live=not use_sim,
        )
    except Exception as e:
        print(f"Fetch failed: {e}")
        sys.exit(1)

    log_prices = data["log_prices"]
    prices = data["prices"]
    returns = data["returns"]
    t1, t2 = data["tickers"]

    in_sample_log, out_sample_log = split_data(log_prices, SPLIT_DATE)
    in_sample_prices, _ = split_data(prices, SPLIT_DATE)

    print(f"  Source: {data['source']}")
    print(f"  Tickers: {t1} / {t2}")
    print(f"  Date range: {data['date_range'][0]} to {data['date_range'][1]}")
    print(f"  Observations: {data['n_observations']}")
    print(f"  In-sample: {len(in_sample_log)} rows (to {SPLIT_DATE})")
    print(f"  Out-of-sample: {len(out_sample_log)} rows")

    # Save trade log CSV template
    trade_log_path = RESULTS_DIR / "trade_log.csv"

    # ===================================================================
    # 2. STATIONARITY TESTS
    # ===================================================================
    print(SEPARATOR + " STEP 2: STATIONARITY DIAGNOSTICS " + SEPARATOR)
    for col in [t1, t2]:
        print(joint_stationarity_test(log_prices[col], name=col))
        print()

    # ===================================================================
    # 3. JOHANSEN COINTEGRATION
    # ===================================================================
    print(SEPARATOR + " STEP 3: JOHANSEN COINTEGRATION TEST " + SEPARATOR)
    johansen = johansen_test(in_sample_log, det_order=0, k_ar_diff=1, alpha=0.05)
    print(johansen["interpretation"])

    if not johansen["is_cointegrated"]:
        print("\n⚠ No cointegration detected. Exiting.\n"
              "  Try different assets or a longer sample period.")
        sys.exit(0)

    hedge_ratio_static = float(johansen["hedge_ratio_static"])
    print(f"\n  Static hedge ratio (Johansen): β = {hedge_ratio_static:.4f}")

    # Also OLS hedge ratio for comparison
    beta_ols, ols_diag = compute_hedge_ratio_ols(
        in_sample_log[t1], in_sample_log[t2]
    )
    print(f"  OLS hedge ratio:           β = {beta_ols:.4f}")
    print(f"  OLS R² = {ols_diag['r_squared']:.4f}")

    # ===================================================================
    # 4. OU PROCESS MLE
    # ===================================================================
    print(SEPARATOR + " STEP 4: OU PROCESS MAXIMUM LIKELIHOOD " + SEPARATOR)
    spread = compute_spread(in_sample_log, hedge_ratio_static)
    ou_result = ou_mle(spread, dt=1.0, verbose=False)

    print(f"  OU Parameter Estimates (MLE):")
    print(f"    θ (mean reversion speed): {ou_result['theta']:.6f}")
    print(f"    μ (long-run mean):        {ou_result['mu']:.6f}")
    print(f"    σ (volatility):           {ou_result['sigma']:.6f}")
    print(f"    Half-life:                {ou_result['half_life']:.1f} trading days")
    print(f"    Stationary std:           {ou_result['stationary_std']:.6f}")
    print(f"    Log-likelihood:           {ou_result['log_likelihood']:.2f}")
    print(f"    Converged:                {ou_result['converged']}")
    if not np.isnan(ou_result.get("se_half_life", np.nan)):
        print(f"    SE(half-life):            {ou_result['se_half_life']:.1f} days")

    ou_mu = ou_result["mu"]
    ou_stat_std = ou_result["stationary_std"]

    # ===================================================================
    # 5. KALMAN FILTER (OPTIONAL)
    # ===================================================================
    print(SEPARATOR + " STEP 5: KALMAN FILTER — DYNAMIC HEDGE RATIO " + SEPARATOR)
    if not skip_kalman:
        kf_result = kalman_filter(
            in_sample_log[t1], in_sample_log[t2], Q=1e-4
        )
        kalman_beta = kf_result["beta_smoothed"]
        kalman_mean_beta = float(np.mean(kalman_beta))

        print(f"  Mean Kalman hedge ratio: {kalman_mean_beta:.4f}")
        print(f"  Static hedge ratio:      {hedge_ratio_static:.4f}")
        print(f"  Kalman β range:          [{kalman_beta.min():.4f}, {kalman_beta.max():.4f}]")
        print(f"  Kalman log-likelihood:   {kf_result['log_likelihood']:.2f}")

        # Plot dynamic beta
        charts.plot_dynamic_beta(kf_result, hedge_ratio_static)
    else:
        print("  Skipped (--skip-kalman flag).")
        kalman_beta = None

    # ===================================================================
    # 6. GARCH VOLATILITY
    # ===================================================================
    print(SEPARATOR + " STEP 6: GARCH(1,1) VOLATILITY MODEL " + SEPARATOR)
    spread_returns = spread.diff().dropna()
    garch_result = fit_garch(spread_returns, p=1, q=1, dist="normal")
    print(garch_result["summary"])

    garch_vol = garch_result["conditional_volatility"]
    garch_long_vol = float(garch_vol.mean())

    # ===================================================================
    # 7. RETURN DISTRIBUTION FITTING
    # ===================================================================
    print(SEPARATOR + " STEP 7: RETURN DISTRIBUTION FITTING & RISK METRICS " + SEPARATOR)
    dist_fit = fit_distributions(spread_returns)
    print(dist_fit["comparison_summary"])

    # VaR / CVaR under both distributions
    var_n = var_cvar_normal(dist_fit["normal"]["mu"], dist_fit["normal"]["sigma"])
    var_t = var_cvar_t(
        dist_fit["student_t"]["nu"],
        dist_fit["student_t"]["mu"],
        dist_fit["student_t"]["sigma"],
    )
    var_emp = empirical_var(spread_returns)
    cvar_emp = empirical_cvar(spread_returns)

    print(f"\n  Risk Metrics (95% confidence):")
    print(f"    Historical VaR:       {var_emp*100:.3f}%")
    print(f"    Historical CVaR:      {cvar_emp*100:.3f}%")
    print(f"    Normal VaR:           {var_n['var_daily']*100:.3f}%")
    print(f"    Normal CVaR:          {var_n['cvar_daily']*100:.3f}%")
    print(f"    Student-t VaR:        {var_t['var_daily']*100:.3f}%")
    print(f"    Student-t CVaR:       {var_t['cvar_daily']*100:.3f}%")

    # ===================================================================
    # 8. SIGNAL GENERATION
    # ===================================================================
    print(SEPARATOR + " STEP 8: SIGNAL GENERATION " + SEPARATOR)

    # Use full-sample data for trading (out-of-sample only, or a rolling window)
    # Here we use the in-sample hedge ratio applied to out-of-sample data
    full_spread = compute_spread(log_prices, hedge_ratio_static)
    full_zscore = compute_zscore(
        full_spread, mu=ou_mu, sigma=ou_stat_std
    )

    signals = generate_signals(
        zscore=full_zscore,
        spread=full_spread,
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=0.0,
        stop_loss_threshold=STOP_LOSS_THRESHOLD,
    )

    n_entries = (signals["trade_action"].str.contains("enter")).sum()
    n_exits = ((signals["trade_action"] == "exit") | (signals["trade_action"] == "stop_loss")).sum()
    print(f"  Entry threshold: ±{ENTRY_THRESHOLD}σ, Stop-loss: ±{STOP_LOSS_THRESHOLD}σ")
    print(f"  Total signals: {len(signals)}")
    print(f"  Entries: {n_entries}, Exits: {n_exits}")

    # ===================================================================
    # 9. BACKTEST
    # ===================================================================
    print(SEPARATOR + " STEP 9: BACKTEST " + SEPARATOR)

    strategy_rets = compute_strategy_returns(
        signals=signals,
        log_returns=returns,
        hedge_ratio=hedge_ratio_static,
        transaction_cost_bps=TRANSACTION_COST_BPS,
    )

    bt_result = run_backtest(
        strategy_returns=strategy_rets,
        initial_capital=INITIAL_CAPITAL,
    )

    metrics = bt_result["metrics"]
    print(format_metrics(metrics))

    # Save trade log
    trade_log = bt_result["trade_log"]
    trade_log.to_csv(trade_log_path, index=False)
    print(f"\n  Trade log saved to {trade_log_path}")

    # ===================================================================
    # 10. VISUALISATION
    # ===================================================================
    print(SEPARATOR + " STEP 10: VISUALISATION " + SEPARATOR)

    print("  Generating static charts ...")
    charts.plot_prices_and_spread(
        log_prices, full_spread, ou_mu, hedge_ratio_static, list(data["tickers"])
    )
    charts.plot_zscore_signals(
        full_zscore, signals, ENTRY_THRESHOLD, STOP_LOSS_THRESHOLD
    )
    charts.plot_equity_curve(bt_result["equity"], bt_result["drawdown"], metrics)
    if len(trade_log) > 0:
        charts.plot_trade_distribution(trade_log)
    charts.plot_distribution_fit(spread_returns, dist_fit)

    print("  Generating interactive Plotly charts ...")
    interactive.interactive_spread_zscore(
        spread=full_spread,
        zscore=full_zscore,
        mu=ou_mu,
        entry_threshold=ENTRY_THRESHOLD,
        stop_loss_threshold=STOP_LOSS_THRESHOLD,
        signals=signals,
        hedge_ratio=hedge_ratio_static,
        tickers=list(data["tickers"]),
    )
    interactive.interactive_equity_curve(
        equity=bt_result["equity"],
        drawdown=bt_result["drawdown"],
        metrics=metrics,
    )

    # ===================================================================
    # 11. STATISTICAL VALIDATION
    # ===================================================================
    print(SEPARATOR + " STEP 11: STATISTICAL VALIDATION " + SEPARATOR)

    strat_returns = strategy_rets["strategy_return"].dropna()

    # Residual diagnostics on strategy returns
    print(run_all_diagnostics(strat_returns, name="strategy returns"))
    print()

    # Bootstrap Sharpe ratio test
    from stats_validation import bootstrap_sharpe_test
    boot_result = bootstrap_sharpe_test(strat_returns, n_bootstrap=2000, block_size=10)
    print(boot_result["report"])
    print()

    # ===================================================================
    # DONE
    # ===================================================================
    print(SEPARATOR + " PIPELINE COMPLETE " + SEPARATOR)
    print(f"  All results saved to {RESULTS_DIR.resolve()}/")
    print(f"  - equity_curve.png")
    print(f"  - price_and_spread.png")
    print(f"  - zscore_signals.png")
    print(f"  - trade_distribution.png")
    print(f"  - distribution_fit.png")
    print(f"  - spread_zscore.html")
    print(f"  - equity_curve_interactive.html")
    print(f"  - trade_log.csv")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="QuantSpectre — Statistical Pairs Trading Pipeline"
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Use live Yahoo Finance data. Default: simulated data only."
    )
    parser.add_argument(
        "--skip-kalman", action="store_true",
        help="Skip the Kalman filter step (faster runtime)."
    )
    args = parser.parse_args()

    print("\n" + "█" * 70)
    print("  QuantSpectre — Statistical Pairs Trading System")
    print("  GLD / SLV Cointegration-Based Strategy")
    print("█" * 70 + "\n")

    run_pipeline(use_sim=not args.live, skip_kalman=args.skip_kalman)


if __name__ == "__main__":
    main()
