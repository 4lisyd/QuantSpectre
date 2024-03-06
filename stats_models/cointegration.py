"""Johansen cointegration test for multivariate time series.

Johansen's Trace Test
---------------------
H0: There are at most r cointegrating relationships (r = 0, 1, ..., k-1).
H1: There are more than r cointegrating relationships.
We test sequentially: if we reject r = 0, we test r = 1, etc., until we fail to reject.

Johansen's Maximum Eigenvalue Test
----------------------------------
H0: There are exactly r cointegrating vectors.
H1: There are exactly r + 1 cointegrating vectors.

The test is based on a Vector Error Correction Model (VECM):
    ΔX_t = Π X_{t-1} + Σ Γ_i ΔX_{t-i} + ε_t

where Π = α β' and β contains the cointegrating vectors.
The rank of Π equals the number of cointegrating relationships.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def johansen_test(
    df: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
    alpha: float = 0.05,
) -> Dict:
    """Run the Johansen cointegration test on a set of price series.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe where each column is a price series (e.g., log prices).
        Should contain N series to test, ordered as [dependent, independent].
    det_order : int
        -1: no deterministic term
         0: constant term (no trend in cointegrating relation)
         1: constant + linear trend
    k_ar_diff : int
        Number of lagged differences in the VECM.
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Trace and max-eigenvalue statistics, critical values, eigenvector (hedge ratio),
        and a plain-language interpretation.
    """
    n_vars = df.shape[1]

    result = coint_johansen(df.values, det_order, k_ar_diff)

    trace_stat = result.lr1
    trace_crit = result.cvt
    maxeig_stat = result.lr2
    maxeig_crit = result.cvm
    eigenvectors = result.evec  # columns are cointegrating vectors

    # Determine cointegration rank using trace test (sequential)
    # H0: r ≤ r0 vs H1: r > r0. Stop at the first non-rejection.
    rank_trace = 0
    for r in range(n_vars):
        if trace_stat[r] > trace_crit[r, 1]:  # 5% critical value
            rank_trace = r + 1
        else:
            break  # Sequential: stop at first non-rejection

    # Determine cointegration rank using max eigenvalue test (sequential)
    rank_maxeig = 0
    for r in range(n_vars):
        if maxeig_stat[r] > maxeig_crit[r, 1]:
            rank_maxeig = r + 1
        else:
            break

    # Use the more conservative (smaller) rank
    rank = min(rank_trace, rank_maxeig)

    # Extract the first cointegrating vector (normalised on the first variable)
    evec = eigenvectors[:, 0]
    evec_normalised = evec / evec[0]
    hedge_ratio = -evec_normalised[1]

    # Build interpretation
    is_cointegrated = rank >= 1
    if is_cointegrated:
        interpretation = (
            f"Johansen test: AT LEAST 1 cointegrating relationship detected "
            f"(trace rank = {rank_trace}, max-eig rank = {rank_maxeig}).\n"
            f"  Trace statistic r=0: {trace_stat[0]:.2f} > 5% critical {trace_crit[0,1]:.2f}\n"
            f"  Normalised eigenvector: [1.000, {evec_normalised[1]:.4f}].\n"
            f"  Implied hedge ratio (β): long 1 unit of asset 1, short {hedge_ratio:.4f} units of asset 2."
        )
    else:
        interpretation = (
            f"Johansen test: NO cointegration detected at α = {alpha}.\n"
            f"  Trace r=0: {trace_stat[0]:.2f} ≤ 5% critical {trace_crit[0,1]:.2f}."
        )

    return {
        "n_variables": n_vars,
        "det_order": det_order,
        "k_ar_diff": k_ar_diff,
        "trace_statistics": trace_stat.tolist(),
        "trace_critical_values": trace_crit.tolist(),
        "maxeig_statistics": maxeig_stat.tolist(),
        "maxeig_critical_values": maxeig_crit.tolist(),
        "eigenvectors": eigenvectors.tolist(),
        "eigenvector_normalised": evec_normalised.tolist(),
        "hedge_ratio_static": hedge_ratio,
        "cointegration_rank_trace": rank_trace,
        "cointegration_rank_maxeig": rank_maxeig,
        "cointegration_rank": rank,
        "is_cointegrated": is_cointegrated,
        "interpretation": interpretation,
    }


def compute_spread(
    df: pd.DataFrame, hedge_ratio: float, log_prices: bool = True
) -> pd.Series:
    """Compute the spread between two cointegrated series.

    Parameters
    ----------
    df : pd.DataFrame
        Price series with two columns.
    hedge_ratio : float
        Number of units of asset 2 to short per unit of asset 1.
    log_prices : bool
        Whether the input data are log prices.

    Returns
    -------
    pd.Series
        The spread series: S_t = P_{1t} - β P_{2t}.
    """
    spread = df.iloc[:, 0] - hedge_ratio * df.iloc[:, 1]
    spread.name = "spread"
    return spread


def compute_hedge_ratio_ols(y: pd.Series, x: pd.Series) -> Tuple[float, Dict]:
    """Estimate the static hedge ratio via OLS regression: y = α + β x + ε.

    Parameters
    ----------
    y : pd.Series
        Dependent variable (log price of asset 1).
    x : pd.Series
        Independent variable (log price of asset 2).

    Returns
    -------
    tuple
        (hedge_ratio, diagnostics) where diagnostics contains R², std error, t-stat.
    """
    import statsmodels.api as sm

    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()

    beta = model.params.iloc[1]
    r2 = model.rsquared
    se = model.bse.iloc[1]
    tstat = model.tvalues.iloc[1]
    pval = model.pvalues.iloc[1]

    return beta, {
        "r_squared": r2,
        "std_error": se,
        "t_statistic": tstat,
        "p_value": pval,
        "summary": model.summary().as_text(),
    }
