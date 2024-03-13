"""Residual diagnostic tests for time series model validation.

Tests implemented:
  1. Ljung-Box test for autocorrelation
     H0: Residuals are independently distributed (no autocorrelation up to lag m).
     H1: Residuals exhibit autocorrelation.

  2. Jarque-Bera test for normality
     H0: Residuals are normally distributed.
     H1: Residuals are non-normal.

  3. Engle's ARCH LM test for conditional heteroskedasticity
     H0: No ARCH effects (homoskedastic residuals).
     H1: ARCH effects present (conditional heteroskedasticity).

  4. Durbin-Watson test for first-order autocorrelation.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def ljung_box_test(
    residuals: pd.Series, lags: Optional[List[int]] = None, alpha: float = 0.05
) -> Dict:
    """Ljung-Box portmanteau test for autocorrelation.

    H0: The data are independently distributed (no autocorrelation).
    H1: The data are not independently distributed (autocorrelation present).

    Parameters
    ----------
    residuals : pd.Series
        Time series of residuals.
    lags : list of int, optional
        Lags to test. Default: [1, 5, 10, 20].
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Test statistics, p-values, and interpretation for each lag.
    """
    if lags is None:
        lags = [1, 5, 10, 20]
        # Filter lags longer than available data
        n = len(residuals.dropna())
        lags = [L for L in lags if L < n / 2]

    clean = residuals.dropna()
    result = acorr_ljungbox(clean, lags=lags, return_df=True)

    interpretations = []
    all_pass = True
    for L in lags:
        pval = result.loc[L, "lb_pvalue"]
        stat = result.loc[L, "lb_stat"]
        if pval < alpha:
            interpretations.append(
                f"Lag {L}: LB = {stat:.2f}, p = {pval:.4f} → REJECT H0 (autocorrelation detected)"
            )
            all_pass = False
        else:
            interpretations.append(
                f"Lag {L}: LB = {stat:.2f}, p = {pval:.4f} → fail to reject H0"
            )

    verdict = (
        "No significant autocorrelation (all lags pass)."
        if all_pass
        else "Autocorrelation detected in at least one lag — model may be misspecified."
    )

    return {
        "test": "Ljung-Box",
        "h0": "Independently distributed (no autocorrelation)",
        "lags": lags,
        "statistics": result["lb_stat"].to_dict(),
        "p_values": result["lb_pvalue"].to_dict(),
        "all_pass": all_pass,
        "interpretations": interpretations,
        "verdict": verdict,
    }


def jarque_bera_test(
    residuals: pd.Series, alpha: float = 0.05
) -> Dict:
    """Jarque-Bera test for normality of residuals.

    H0: Residuals are normally distributed (skewness = 0, excess kurtosis = 0).
    H1: Residuals are not normally distributed.

    Parameters
    ----------
    residuals : pd.Series
        Residual series.
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Test statistic, p-value, and interpretation.
    """
    clean = residuals.dropna().values
    stat, pval = jarque_bera(clean)
    skew = float(pd.Series(clean).skew())
    kurt = float(pd.Series(clean).kurtosis())

    reject = pval < alpha

    if reject:
        interpretation = (
            f"JB = {stat:.2f}, p = {pval:.4f}. Reject H0 at α = {alpha}.\n"
            f"  Skewness = {skew:.3f}, Excess Kurtosis = {kurt:.3f}.\n"
            f"  Residuals are NOT normally distributed."
        )
    else:
        interpretation = (
            f"JB = {stat:.2f}, p = {pval:.4f}. Fail to reject H0 at α = {alpha}.\n"
            f"  Skewness = {skew:.3f}, Excess Kurtosis = {kurt:.3f}.\n"
            f"  Residuals appear consistent with a normal distribution."
        )

    return {
        "test": "Jarque-Bera",
        "h0": "Normally distributed",
        "statistic": float(stat),
        "p_value": float(pval),
        "skewness": skew,
        "excess_kurtosis": kurt,
        "reject_h0": reject,
        "interpretation": interpretation,
    }


def arch_lm_test(
    residuals: pd.Series, nlags: int = 10, alpha: float = 0.05
) -> Dict:
    """Engle's Lagrange Multiplier test for ARCH effects.

    H0: No ARCH effects (the squared residuals are serially uncorrelated).
    H1: ARCH effects present (conditional heteroskedasticity).

    Parameters
    ----------
    residuals : pd.Series
        Residual series.
    nlags : int
        Number of lags to test.
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Test statistic, p-value, and interpretation.
    """
    clean = residuals.dropna()
    # het_arch expects squared residuals
    stat, pval, f_stat, f_pval = het_arch(clean**2, nlags=nlags)

    reject = pval < alpha

    if reject:
        interpretation = (
            f"ARCH-LM({nlags}): LM = {stat:.2f}, p = {pval:.4f}.\n"
            f"  Reject H0 at α = {alpha}. ARCH effects detected → GARCH modelling warranted."
        )
    else:
        interpretation = (
            f"ARCH-LM({nlags}): LM = {stat:.2f}, p = {pval:.4f}.\n"
            f"  Fail to reject H0 at α = {alpha}. No significant ARCH effects."
        )

    return {
        "test": "ARCH-LM (Engle)",
        "h0": "No ARCH effects (homoskedastic)",
        "lags": nlags,
        "lm_statistic": float(stat),
        "p_value": float(pval),
        "f_statistic": float(f_stat),
        "f_p_value": float(f_pval),
        "reject_h0": reject,
        "interpretation": interpretation,
    }


def run_all_diagnostics(
    residuals: pd.Series, name: str = "residuals", alpha: float = 0.05
) -> str:
    """Run Ljung-Box, Jarque-Bera, and ARCH-LM and print a report.

    Parameters
    ----------
    residuals : pd.Series
        Residual series to diagnose.
    name : str
        Label for the report.
    alpha : float
        Significance level.

    Returns
    -------
    str
        Formatted diagnostic report.
    """
    lb = ljung_box_test(residuals, alpha=alpha)
    jb = jarque_bera_test(residuals, alpha=alpha)
    arch_result = arch_lm_test(residuals, alpha=alpha)

    lines = [
        "=" * 70,
        f"DIAGNOSTIC REPORT — {name}",
        "=" * 70,
        "",
        f"[1] {lb['test']}: H0 = {lb['h0']}",
        *[f"     {i}" for i in lb["interpretations"]],
        f"     → {lb['verdict']}",
        "",
        f"[2] {jb['test']}: H0 = {jb['h0']}",
        f"     {jb['interpretation']}",
        "",
        f"[3] {arch_result['test']}: H0 = {arch_result['h0']}",
        f"     {arch_result['interpretation']}",
        "",
        "=" * 70,
    ]
    return "\n".join(lines)
