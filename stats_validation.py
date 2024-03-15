#!/usr/bin/env python3
"""
Statistical Validation Suite for Strategy Returns
====================================================
Standalone module that performs rigorous statistical tests on a strategy's
return series. This can be run independently:
    python stats_validation.py

Tests performed:
  1. Bootstrap Sharpe Ratio Test
     H0: The true Sharpe Ratio is zero (strategy has no risk-adjusted edge).
     Method: Circular block bootstrap to preserve serial dependence.
     Returns empirical p-value and confidence interval.

  2. Bootstrap Mean Return Test
     H0: Mean daily return = 0.
     Method: Block bootstrap of daily returns.

  3. Extreme-Value Analysis
     Fits a Generalised Pareto Distribution (GPD) to exceedances
     above a high threshold (Peaks-Over-Threshold method).

  4. Runs Test for Randomness
     H0: The sequence of positive/negative returns is random.
     Tests whether winning/losing days are independent.

  5. Summary Statistics
     Skewness, kurtosis, and the Jarque-Bera normality test.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, norm


def _block_bootstrap_sample(
    returns: np.ndarray, n_samples: int, block_size: int, seed: Optional[int] = None
) -> np.ndarray:
    """Generate block-bootstrap resamples of a return series.

    The circular block bootstrap wraps around the end to avoid
    boundary bias (Politis & Romano, 1992).

    Parameters
    ----------
    returns : ndarray
        Original return series.
    n_samples : int
        Number of bootstrap iterations.
    block_size : int
        Number of consecutive observations per block.
    seed : int, optional
        Random seed.

    Returns
    -------
    ndarray
        Bootstrap samples, shape (n_samples, len(returns)).
    """
    rng = np.random.default_rng(seed)
    n = len(returns)
    # Circular extension
    extended = np.concatenate([returns, returns[: block_size - 1]])
    n_blocks = int(np.ceil(n / block_size))

    bootstrap_samples = np.zeros((n_samples, n))
    for i in range(n_samples):
        # Sample block start indices
        block_starts = rng.integers(0, n, size=n_blocks)
        sample = []
        for start in block_starts:
            sample.extend(extended[start : start + block_size])
        bootstrap_samples[i] = np.array(sample[:n])

    return bootstrap_samples


def bootstrap_sharpe_test(
    returns: pd.Series,
    n_bootstrap: int = 2000,
    block_size: int = 10,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict:
    """Bootstrap Sharpe ratio significance test.

    H0: The true Sharpe Ratio = 0 (the strategy has no risk-adjusted edge).
    H1: The true Sharpe Ratio ≠ 0.

    Uses circular block bootstrap to preserve time-series dependence.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    n_bootstrap : int
        Number of bootstrap iterations.
    block_size : int
        Block size for the moving block bootstrap.
    alpha : float
        Significance level for confidence intervals.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Observed Sharpe, bootstrapped distribution, p-value, CI, and report.
    """
    r = returns.dropna().values.astype(np.float64)
    n = len(r)
    sqrt252 = np.sqrt(252)

    # Observed Sharpe ratio (annualised)
    obs_mean = np.mean(r)
    obs_std = np.std(r, ddof=1)
    obs_sharpe = obs_mean / obs_std * sqrt252 if obs_std > 0 else 0.0

    # Block bootstrap
    boot_samples = _block_bootstrap_sample(r, n_bootstrap, block_size, seed)

    boot_means = np.mean(boot_samples, axis=1) * sqrt252
    boot_stds = np.std(boot_samples, axis=1, ddof=1) * sqrt252
    boot_sharpes = np.where(boot_stds > 0, boot_means / boot_stds, 0.0)

    # Center the bootstrap distribution under H0 (SR = 0)
    boot_sharpes_centered = boot_sharpes - np.mean(boot_sharpes)

    # Two-sided p-value: proportion of centered |SR| >= |obs_SR|
    p_value = float(np.mean(np.abs(boot_sharpes_centered) >= np.abs(obs_sharpe)))

    # Bootstrap confidence interval (percentile method)
    ci_lower = float(np.percentile(boot_sharpes, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_sharpes, 100 * (1 - alpha / 2)))

    # Bootstrap standard error
    boot_se = float(np.std(boot_sharpes, ddof=1))

    reject = p_value < alpha
    if reject:
        conclusion = (
            f"p-value = {p_value:.4f} < α = {alpha}. Reject H0.\n"
            f"  Evidence that the strategy's Sharpe ratio is significantly different from zero."
        )
    else:
        conclusion = (
            f"p-value = {p_value:.4f} ≥ α = {alpha}. Fail to reject H0.\n"
            f"  Cannot conclude the strategy's Sharpe ratio differs from zero at the {100*(1-alpha)}% level."
        )

    report = (
        f"\n{'─' * 60}\n"
        f"Bootstrap Sharpe Ratio Test\n"
        f"{'─' * 60}\n"
        f"  H0: True Sharpe Ratio = 0\n"
        f"  Observed annualised Sharpe: {obs_sharpe:.4f}\n"
        f"  Bootstrap SE:               {boot_se:.4f}\n"
        f"  Bootstrap {100*(1-alpha):.0f}% CI:    [{ci_lower:.4f}, {ci_upper:.4f}]\n"
        f"  p-value (two-sided):        {p_value:.4f}\n"
        f"\n  → {conclusion}\n"
        f"{'─' * 60}"
    )

    return {
        "observed_sharpe": obs_sharpe,
        "observed_mean_return": float(obs_mean),
        "observed_volatility": float(obs_std),
        "bootstrap_sharpes": boot_sharpes,
        "bootstrap_mean": float(np.mean(boot_sharpes)),
        "bootstrap_se": boot_se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "reject_h0": reject,
        "report": report,
    }


def bootstrap_mean_test(
    returns: pd.Series,
    n_bootstrap: int = 2000,
    block_size: int = 10,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict:
    """Bootstrap test for zero mean daily return.

    H0: Mean daily return = 0.
    H1: Mean daily return ≠ 0.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    n_bootstrap : int
        Number of bootstrap iterations.
    block_size : int
        Block size.
    alpha : float
        Significance level.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Test results.
    """
    r = returns.dropna().values.astype(np.float64)
    obs_mean = np.mean(r)

    boot_samples = _block_bootstrap_sample(r, n_bootstrap, block_size, seed)
    boot_means = np.mean(boot_samples, axis=1)
    boot_means_centered = boot_means - np.mean(boot_means)

    p_value = float(np.mean(np.abs(boot_means_centered) >= np.abs(obs_mean)))
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    annual_mean = obs_mean * 252

    return {
        "observed_daily_mean": float(obs_mean),
        "annualised_mean_pct": float(annual_mean * 100),
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "reject_h0": p_value < alpha,
    }


def extreme_value_analysis(
    returns: pd.Series,
    threshold_quantile: float = 0.95,
) -> Dict:
    """Peaks-Over-Threshold extreme value analysis.

    Fits a Generalised Pareto Distribution (GPD) to returns exceeding
    a high quantile threshold.

    Parameters
    ----------
    returns : pd.Series
        Strategy returns (can be negated to model losses).
    threshold_quantile : float
        Quantile for threshold selection (e.g., 0.95 for top 5%).

    Returns
    -------
    dict
        GPD parameters and extreme VaR estimates.
    """
    r = returns.dropna().values
    threshold = float(np.quantile(r, threshold_quantile))
    exceedances = r[r > threshold] - threshold

    if len(exceedances) < 10:
        return {"error": "Too few exceedances for reliable GPD fit."}

    # GPD negative log-likelihood
    def _gpd_nll(params, data):
        xi, log_sigma = params
        sigma = np.exp(log_sigma)
        if sigma <= 0:
            return 1e15
        if abs(xi) < 1e-8:
            # Exponential limit
            return len(data) * np.log(sigma) + np.sum(data) / sigma
        if xi < 0 and np.any(data > -sigma / xi):
            return 1e15
        return len(data) * np.log(sigma) + (1 + 1 / xi) * np.sum(np.log(1 + xi * data / sigma))

    from scipy.optimize import minimize

    xi0 = 0.0
    sigma0 = np.std(exceedances)
    result = minimize(
        _gpd_nll, x0=[xi0, np.log(sigma0)],
        args=(exceedances,),
        method="L-BFGS-B",
        bounds=[(-0.5, 1.0), (None, None)],
    )
    xi_hat, log_sigma_hat = result.x
    sigma_hat = np.exp(log_sigma_hat)

    # Extreme VaR
    n_total = len(r)
    n_exceed = len(exceedances)
    zeta_u = n_exceed / n_total  # Probability of exceeding threshold

    # VaR at level q > threshold_quantile
    q_levels = [0.99, 0.995, 0.999]
    var_estimates = {}
    for q in q_levels:
        if abs(xi_hat) < 1e-6:
            var_q = threshold + sigma_hat * np.log(zeta_u / (1 - q))
        else:
            var_q = threshold + (sigma_hat / xi_hat) * ((zeta_u / (1 - q)) ** xi_hat - 1)
        var_estimates[f"VaR_{int((1-q)*100)}pct"] = float(var_q)

    return {
        "threshold": float(threshold),
        "n_exceedances": n_exceed,
        "xi": float(xi_hat),
        "sigma": float(sigma_hat),
        "tail_index": float(1 / xi_hat) if xi_hat > 0 else float("inf"),
        "extreme_var": var_estimates,
        "converged": result.success,
    }


def runs_test(returns: pd.Series) -> Dict:
    """Wald-Wolfowitz runs test for randomness of positive/negative returns.

    H0: The sequence of positive and negative returns is random.
    H1: The sequence is not random (clustering or mean reversion).

    Parameters
    ----------
    returns : pd.Series
        Strategy returns.

    Returns
    -------
    dict
        Number of runs, expected runs, z-statistic, p-value.
    """
    r = returns.dropna().values
    signs = (r > 0).astype(int)
    # Remove zeros
    signs = signs[r != 0]

    n = len(signs)
    if n < 20:
        return {"error": "Sample too small for runs test."}

    n_pos = np.sum(signs)
    n_neg = n - n_pos

    if n_pos == 0 or n_neg == 0:
        return {"error": "All returns have same sign; test not applicable."}

    # Count runs
    runs = 1
    for i in range(1, n):
        if signs[i] != signs[i - 1]:
            runs += 1

    # Expected runs and variance under H0
    exp_runs = 1 + 2 * n_pos * n_neg / n
    var_runs = (2 * n_pos * n_neg * (2 * n_pos * n_neg - n)) / (n**2 * (n - 1))

    if var_runs <= 0:
        return {"error": "Variance of runs is zero or negative."}

    z_stat = (runs - exp_runs) / np.sqrt(var_runs)
    from scipy.stats import norm as norm_dist
    p_value = 2 * (1 - norm_dist.cdf(abs(z_stat)))

    return {
        "n_observations": n,
        "n_positive": int(n_pos),
        "n_negative": int(n_neg),
        "n_runs": int(runs),
        "expected_runs": float(exp_runs),
        "z_statistic": float(z_stat),
        "p_value": float(p_value),
        "is_random": p_value >= 0.05,
    }


def full_validation_report(
    returns: pd.Series, save_path: Optional[str] = None
) -> str:
    """Run the full statistical validation suite and produce a report.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.
    save_path : str, optional
        If provided, save the report to this file.

    Returns
    -------
    str
        Formatted validation report.
    """
    clean = returns.dropna()

    # Basic stats
    mean_ret = clean.mean()
    std_ret = clean.std(ddof=1)
    annual_ret = mean_ret * 252
    annual_vol = std_ret * np.sqrt(252)
    sharpe = annual_ret / annual_vol if annual_vol > 0 else 0
    skew = float(clean.skew())
    kurt = float(clean.kurtosis())

    jb_stat, jb_pval = jarque_bera(clean.values)

    # Bootstrap Sharpe test
    boot_sr = bootstrap_sharpe_test(clean, n_bootstrap=2000, block_size=10)

    # Mean test
    mean_test = bootstrap_mean_test(clean, n_bootstrap=2000, block_size=10)

    # Extreme value
    eva = extreme_value_analysis(-clean)  # Fit to losses (negated returns)

    # Runs test
    runs = runs_test(clean)

    lines = [
        "╔" + "═" * 68 + "╗",
        "║" + "  STATISTICAL VALIDATION OF STRATEGY RETURNS".center(68) + "║",
        "╚" + "═" * 68 + "╝",
        "",
        "─" * 70,
        "DESCRIPTIVE STATISTICS",
        "─" * 70,
        f"  Observations:      {len(clean)}",
        f"  Mean (daily):      {mean_ret*100:.4f}%",
        f"  Std (daily):       {std_ret*100:.4f}%",
        f"  Annualised return: {annual_ret*100:.2f}%",
        f"  Annualised vol:    {annual_vol*100:.2f}%",
        f"  Sharpe ratio:      {sharpe:.4f}",
        f"  Skewness:          {skew:.4f}",
        f"  Excess Kurtosis:   {kurt:.4f}",
        "",
        f"  Jarque-Bera test for normality:",
        f"    H0: Returns are normally distributed",
        f"    JB = {jb_stat:.2f}, p = {jb_pval:.4f}",
        f"    {'Reject' if jb_pval < 0.05 else 'Fail to reject'} H0 at α = 0.05",
        "",
        boot_sr["report"],
        "",
        "─" * 70,
        "BOOTSTRAP MEAN RETURN TEST",
        "─" * 70,
        f"  H0: Mean daily return = 0",
        f"  Observed annualised mean: {annual_ret*100:.2f}%",
        f"  p-value: {mean_test['p_value']:.4f}",
        f"  95% CI: [{mean_test['ci_lower']*252*100:.2f}%, {mean_test['ci_upper']*252*100:.2f}%]",
        f"  {'Reject' if mean_test['reject_h0'] else 'Fail to reject'} H0 at α = 0.05",
        "",
    ]

    # Extreme value
    if "error" not in eva:
        lines += [
            "─" * 70,
            "EXTREME VALUE ANALYSIS (Peaks-Over-Threshold)",
            "─" * 70,
            f"  Threshold (95% quantile): {eva['threshold']*100:.3f}%",
            f"  Exceedances:              {eva['n_exceedances']}",
            f"  GPD ξ (shape):            {eva['xi']:.4f}",
            f"  GPD σ (scale):            {eva['sigma']:.6f}",
        ]
        for level, val in eva["extreme_var"].items():
            lines.append(f"  {level}:             {val*100:.3f}%")
    else:
        lines += [
            "─" * 70,
            "EXTREME VALUE ANALYSIS (Peaks-Over-Threshold)",
            "─" * 70,
            f"  ⚠ {eva['error']}",
        ]

    # Runs test
    if "error" not in runs:
        lines += [
            "",
            "─" * 70,
            "WALD-WOLFOWITZ RUNS TEST",
            "─" * 70,
            f"  H0: Sequence of (+) and (-) returns is random",
            f"  Runs: {runs['n_runs']} (expected ≈ {runs['expected_runs']:.1f})",
            f"  Z = {runs['z_statistic']:.2f}, p = {runs['p_value']:.4f}",
            f"  {'Sequence appears random' if runs['is_random'] else 'Possible dependence detected'}",
        ]

    lines += [
        "",
        "─" * 70,
        "OVERALL ASSESSMENT",
        "─" * 70,
    ]

    # Overall verdict
    concerns = []
    if sharpe <= 0.5:
        concerns.append("Sharpe ratio is modest (≤ 0.5)")
    if jb_pval < 0.05:
        concerns.append("Returns are non-normal — tails may be fat")
    if boot_sr["p_value"] >= 0.05:
        concerns.append("Cannot reject H0 that true Sharpe = 0")
    if not runs.get("is_random", True):
        concerns.append("Return sequence shows non-random clustering")

    if not concerns:
        lines.append("  No significant statistical concerns detected.")
    else:
        for c in concerns:
            lines.append(f"  ⚠ {c}")

    lines += [
        "",
        "═" * 70,
        "",
    ]

    report = "\n".join(lines)

    if save_path:
        with open(save_path, "w") as f:
            f.write(report)

    return report


# ---------------------------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example: generate synthetic returns for demonstration
    rng = np.random.default_rng(42)
    demo_returns = pd.Series(
        rng.normal(0.0003, 0.005, 500),
        index=pd.date_range("2020-01-01", periods=500, freq="B"),
        name="strategy_return",
    )
    print(full_validation_report(demo_returns))
