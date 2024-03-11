"""GARCH(1,1) volatility model for spread returns.

GARCH(1,1) specification (Bollerslev, 1986):
    r_t = μ + ε_t,  ε_t = σ_t · z_t,  z_t ~ N(0, 1)
    σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}

where:
    ω > 0     — baseline variance
    α ≥ 0     — ARCH parameter (short-run shock persistence)
    β ≥ 0     — GARCH parameter (long-run persistence)
    α + β < 1 — covariance stationarity

We use the `arch` library (arch_model) for estimation via MLE.
The fitted conditional volatility is used for position scaling and
dynamic threshold adjustment.
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model


def fit_garch(
    returns: pd.Series,
    p: int = 1,
    q: int = 1,
    mean: str = "constant",
    dist: str = "normal",
    rescale: bool = True,
) -> Dict:
    """Fit a GARCH(p, q) model to a return series.

    Parameters
    ----------
    returns : pd.Series
        Zero-mean (or demeaned) return series.
    p : int
        GARCH order (β lags).
    q : int
        ARCH order (α lags).
    mean : str
        Mean model: 'constant', 'zero', or 'AR'.
    dist : str
        Distribution for innovations: 'normal', 't', 'skewt', 'ged'.
    rescale : bool
        Rescale returns for numerical stability.

    Returns
    -------
    dict
        Fitted parameters, conditional volatility, diagnostic summary.
    """
    clean = returns.dropna()

    # The arch library expects percentage returns for numerical stability
    scale = 100.0 if rescale else 1.0
    scaled = clean * scale

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from arch.univariate.base import DataScaleWarning as _DSW
        warnings.filterwarnings("ignore", category=_DSW)
        model = arch_model(scaled, mean=mean, vol="GARCH", p=p, q=q, dist=dist)
        result = model.fit(disp="off")

    params = result.params.to_dict()

    # Extract GARCH parameters (accounting for rescaling)
    omega_raw = params.get("omega", 0) / scale**2
    alpha = params.get("alpha[1]", 0)
    beta = params.get("beta[1]", 0)
    mu_raw = params.get("mu", 0) / scale

    # Conditional volatility (rescaled back)
    cond_vol = result.conditional_volatility.values / scale

    # Stationarity check
    persistence = alpha + beta
    is_stationary = persistence < 1.0

    summary = (
        f"GARCH({p},{q}) with {dist} innovations:\n"
        f"  ω  = {omega_raw:.6e}  (baseline variance)\n"
        f"  α  = {alpha:.4f}       (ARCH, short-run)\n"
        f"  β  = {beta:.4f}        (GARCH, persistence)\n"
        f"  α+β = {persistence:.4f}  {'< 1 → stationary' if is_stationary else '≥ 1 → non-stationary / IGARCH'}\n"
        f"  μ  = {mu_raw:.6f}     (mean return)\n"
        f"  Log-likelihood = {result.loglikelihood:.2f}"
    )

    return {
        "omega": omega_raw,
        "alpha": alpha,
        "beta": beta,
        "persistence": alpha + beta,
        "mu": mu_raw,
        "is_stationary": is_stationary,
        "conditional_volatility": pd.Series(cond_vol, index=clean.index),
        "residuals": pd.Series(result.resid.values / scale, index=clean.index),
        "std_residuals": pd.Series(result.std_resid.values, index=clean.index),
        "log_likelihood": float(result.loglikelihood),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "summary": summary,
    }


def garch_long_run_vol(omega: float, alpha: float, beta: float) -> float:
    """Compute the unconditional (long-run) volatility implied by GARCH(1,1).

    E[σ²_t] = ω / (1 - α - β)   if α + β < 1.

    Parameters
    ----------
    omega : float
        Constant term.
    alpha : float
        ARCH parameter.
    beta : float
        GARCH parameter.

    Returns
    -------
    float
        Annualised long-run volatility (assuming daily data).
    """
    persistence = alpha + beta
    if persistence >= 1:
        return np.inf
    daily_var = omega / (1 - persistence)
    annual_vol = np.sqrt(daily_var * 252)
    return annual_vol
