"""Pair selection via correlation screening and cointegration ranking.

For a universe of candidate pairs, this module screens:
1. High correlation (Pearson, Spearman).
2. Cointegration (Engle-Granger or Johansen).
3. Mean-reversion strength (OU half-life).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from statsmodels.tsa.stattools import adfuller


def correlation_screen(
    df: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """Compute pairwise correlations between all columns.

    Parameters
    ----------
    df : pd.DataFrame
        Log price series, each column an asset.
    method : str
        'pearson' or 'spearman'.

    Returns
    -------
    pd.DataFrame
        Correlation matrix.
    """
    if method == "pearson":
        return df.corr(method="pearson")
    elif method == "spearman":
        return df.corr(method="spearman")
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")


def pair_metrics(
    df: pd.DataFrame,
    asset_1: str,
    asset_2: str,
) -> Dict:
    """Compute summary statistics for a given pair.

    Parameters
    ----------
    df : pd.DataFrame
        Log price DataFrame.
    asset_1 : str
        Column name of first asset.
    asset_2 : str
        Column name of second asset.

    Returns
    -------
    dict
        Correlation (Pearson, Spearman), OLS beta, spread ADF statistic.
    """
    y = df[asset_1]
    x = df[asset_2]

    pearson_corr, pearson_p = pearsonr(y, x)
    spearman_corr, spearman_p = spearmanr(y, x)

    # OLS hedge ratio
    X_design = np.column_stack([np.ones(len(x)), x.values])
    beta = np.linalg.lstsq(X_design, y.values, rcond=None)[0]
    spread = y - beta[1] * x - beta[0]

    # ADF on spread
    adf_result = adfuller(spread.dropna(), regression="c", autolag="AIC")
    adf_stat, adf_pval = adf_result[0], adf_result[1]

    # OU half-life from AR(1)
    X_arr = spread.dropna().values
    ar1_coef = np.corrcoef(X_arr[:-1], X_arr[1:])[0, 1]
    if ar1_coef > 0 and ar1_coef < 1:
        half_life = np.log(0.5) / np.log(ar1_coef)
        half_life = max(half_life, 0)
    else:
        half_life = np.inf

    return {
        "pair": f"{asset_1}/{asset_2}",
        "pearson_r": float(pearson_corr),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_corr),
        "spearman_p": float(spearman_p),
        "ols_alpha": float(beta[0]),
        "ols_beta": float(beta[1]),
        "spread_adf_stat": float(adf_stat),
        "spread_adf_pvalue": float(adf_pval),
        "spread_is_stationary": adf_pval < 0.05,
        "ar1_half_life": float(half_life),
    }
