"""Stationarity testing: Augmented Dickey-Fuller (ADF) and KPSS tests.

ADF Test
--------
H0: The time series has a unit root (is non-stationary).
H1: The time series is stationary.
A small p-value (< 0.05) leads to rejection of H0, concluding stationarity.

KPSS Test
---------
H0: The time series is trend-stationary.
H1: The time series has a unit root.
A small p-value (< 0.05) leads to rejection of H0, concluding a unit root is present.

Using both tests together provides stronger evidence:
- ADF rejects H0 + KPSS fails to reject H0 → series is stationary.
- ADF fails to reject H0 + KPSS rejects H0 → series has a unit root.
- Both reject or both fail to reject → inconclusive.
"""

import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def adf_test(
    series: pd.Series,
    regression: str = "c",
    max_lag: int = None,
    autolag: str = "AIC",
    alpha: float = 0.05,
) -> Dict:
    """Run the Augmented Dickey-Fuller test for a unit root.

    Parameters
    ----------
    series : pd.Series
        The time series to test.
    regression : str
        'c' for constant only, 'ct' for constant and trend, 'n' for none.
    max_lag : int, optional
        Maximum number of lags to include.
    autolag : str
        Method for automatic lag selection ('AIC', 'BIC', 't-stat').
    alpha : float
        Significance level for inference.

    Returns
    -------
    dict
        Test statistic, p-value, critical values, and a plain-language conclusion.
    """
    result = adfuller(series.dropna(), regression=regression, maxlag=max_lag, autolag=autolag)
    stat, pvalue, used_lag, nobs, crit_values, icbest = result

    reject = pvalue < alpha

    if reject:
        conclusion = (
            f"ADF statistic = {stat:.4f}, p-value = {pvalue:.4f}. "
            f"Reject H0 at α = {alpha}. The series appears stationary.\n"
            f"  (H0: unit root present. Small p-value → evidence against a unit root.)"
        )
    else:
        conclusion = (
            f"ADF statistic = {stat:.4f}, p-value = {pvalue:.4f}. "
            f"Fail to reject H0 at α = {alpha}. The series may be non-stationary.\n"
            f"  (H0: unit root present. Large p-value → insufficient evidence to reject.)"
        )

    return {
        "test": "Augmented Dickey-Fuller",
        "h0": "Unit root (non-stationary)",
        "statistic": stat,
        "pvalue": pvalue,
        "lags_used": used_lag,
        "nobs": nobs,
        "critical_values": crit_values,
        "reject_h0": reject,
        "conclusion": conclusion,
    }


def kpss_test(
    series: pd.Series,
    regression: str = "c",
    nlags: str = "auto",
    alpha: float = 0.05,
) -> Dict:
    """Run the KPSS test for stationarity.

    Parameters
    ----------
    series : pd.Series
        The time series to test.
    regression : str
        'c' for level-stationary, 'ct' for trend-stationary.
    nlags : str or int
        Number of lags; 'auto' uses Schwert criterion.
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Test statistic, p-value, critical values, and conclusion.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=".*InterpolationWarning.*")
        warnings.filterwarnings("ignore", category=UserWarning, message=".*test statistic is outside.*")
        result = kpss(series.dropna(), regression=regression, nlags=nlags)
    stat, pvalue, used_lag, crit_values = result

    reject = pvalue < alpha

    if reject:
        conclusion = (
            f"KPSS statistic = {stat:.4f}, p-value = {pvalue:.4f}. "
            f"Reject H0 at α = {alpha}. The series is likely non-stationary.\n"
            f"  (H0: series is stationary around a {'trend' if 't' in regression else 'constant'}.)"
        )
    else:
        conclusion = (
            f"KPSS statistic = {stat:.4f}, p-value = {pvalue:.4f}. "
            f"Fail to reject H0 at α = {alpha}. The series appears stationary.\n"
            f"  (H0: series is stationary around a {'trend' if 't' in regression else 'constant'}.)"
        )

    return {
        "test": "KPSS",
        "h0": f"Stationary around {'trend' if 't' in regression else 'constant'}",
        "statistic": stat,
        "pvalue": pvalue,
        "lags_used": used_lag,
        "critical_values": crit_values,
        "reject_h0": reject,
        "conclusion": conclusion,
    }


def joint_stationarity_test(
    series: pd.Series, name: str = "series", alpha: float = 0.05
) -> str:
    """Run both ADF and KPSS and produce a joint conclusion.

    Parameters
    ----------
    series : pd.Series
        The time series to test.
    name : str
        Label for display.
    alpha : float
        Significance level.

    Returns
    -------
    str
        Formatted joint conclusion.
    """
    adf = adf_test(series, alpha=alpha)
    kp = kpss_test(series, alpha=alpha)

    adf_rejects = adf["reject_h0"]
    kpss_rejects = kp["reject_h0"]

    if adf_rejects and not kpss_rejects:
        verdict = f"{name}: STRONG EVIDENCE OF STATIONARITY (ADF rejects unit root, KPSS retains stationarity)."
    elif not adf_rejects and kpss_rejects:
        verdict = f"{name}: STRONG EVIDENCE OF NON-STATIONARITY (ADF retains unit root, KPSS rejects stationarity)."
    elif adf_rejects and kpss_rejects:
        verdict = f"{name}: INCONCLUSIVE — both tests reject (possible trend-stationary, or low power)."
    else:
        verdict = f"{name}: INCONCLUSIVE — both tests fail to reject (possible near-unit-root or short sample)."

    lines = [
        "=" * 70,
        f"JOINT STATIONARITY DIAGNOSIS — {name}",
        "=" * 70,
        adf["conclusion"],
        kp["conclusion"],
        "-" * 70,
        f"VERDICT: {verdict}",
        "=" * 70,
    ]
    return "\n".join(lines)
