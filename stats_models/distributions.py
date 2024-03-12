"""Return distribution modelling and risk metrics (VaR, CVaR).

We fit the following distributions to strategy returns via MLE:
  1. Normal: N(μ, σ²)
  2. Student-t (scaled): t_ν(μ, σ)
  3. Skewed-t (skewt) via the arch library if available

Risk Metrics
------------
Value at Risk (VaR_α):
    The α-quantile of the return distribution. Under normality:
        VaR_α = μ + σ · Φ⁻¹(α)

Conditional Value at Risk (CVaR_α / Expected Shortfall):
    The expected loss given that the loss exceeds VaR_α.
    Under normality:
        CVaR_α = μ + σ · φ(Φ⁻¹(α)) / (1 - α)

    Under Student-t with ν degrees of freedom:
        CVaR_α = μ + σ · [t_ν(t⁻¹_ν(α)) / (1 - α)] · [(ν + (t⁻¹_ν(α))²) / (ν - 1)]
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, t as t_dist


def _normal_nll(params: np.ndarray, data: np.ndarray) -> float:
    """Negative log-likelihood for Normal(μ, σ)."""
    mu, log_sigma = params
    sigma = np.exp(log_sigma)
    if sigma <= 1e-12:
        return 1e15
    return -np.sum(norm.logpdf(data, loc=mu, scale=sigma))


def _t_nll(params: np.ndarray, data: np.ndarray) -> float:
    """Negative log-likelihood for scaled Student-t(ν, μ, σ)."""
    nu, mu, log_sigma = params
    sigma = np.exp(log_sigma)
    if nu <= 2.01 or sigma <= 1e-12:
        return 1e15
    return -np.sum(t_dist.logpdf(data, df=nu, loc=mu, scale=sigma))


def fit_distributions(returns: pd.Series) -> Dict:
    """Fit Normal and Student-t distributions to a return series via MLE.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns.

    Returns
    -------
    dict
        Fitted parameters, log-likelihoods, AIC, BIC for model comparison.
    """
    data = returns.dropna().values.astype(np.float64)
    n = len(data)

    # Normal MLE
    mu_n_init = np.mean(data)
    sigma_n_init = np.std(data)
    res_norm = minimize(
        _normal_nll,
        x0=np.array([mu_n_init, np.log(sigma_n_init)]),
        args=(data,),
        method="L-BFGS-B",
    )
    mu_n, log_sigma_n = res_norm.x
    sigma_n = np.exp(log_sigma_n)
    ll_n = -res_norm.fun
    aic_n = 4 - 2 * ll_n
    bic_n = 2 * np.log(n) - 2 * ll_n

    # Student-t MLE
    # Initial guess: nu ~ 5, same mu/sigma from normal
    mu_t_init = mu_n
    sigma_t_init = sigma_n * np.sqrt(3.0 / 5.0)  # approximate re-scaling
    nu_init = 5.0
    res_t = minimize(
        _t_nll,
        x0=np.array([nu_init, mu_t_init, np.log(sigma_t_init)]),
        args=(data,),
        method="L-BFGS-B",
        bounds=[(2.01, 50), (None, None), (np.log(1e-6), None)],
    )
    nu_t, mu_t, log_sigma_t = res_t.x
    sigma_t = np.exp(log_sigma_t)
    ll_t = -res_t.fun
    aic_t = 6 - 2 * ll_t
    bic_t = 3 * np.log(n) - 2 * ll_t

    # Model selection via AIC (primary)
    aic_preferred = "Student-t" if aic_t < aic_n else "Normal"

    # Likelihood ratio test: H0: Normal vs H1: Student-t
    # Note: Student-t nests Normal as ν → ∞, so the LR is valid.
    lr_stat = 2 * (ll_t - ll_n)
    if lr_stat > 0:
        lr_pval = chi2_cdf_approx(lr_stat, df=1)
    else:
        lr_pval = 1.0  # No evidence against the null

    reject_lr = lr_pval < 0.05
    comparison = (
        f"Normal LL = {ll_n:.2f}, AIC = {aic_n:.2f}\n"
        f"Student-t LL = {ll_t:.2f}, AIC = {aic_t:.2f}\n"
        f"LR test statistic = {lr_stat:.2f}, p-value = {lr_pval:.4f}\n"
        f"H0: Normal is adequate. {'Reject' if reject_lr else 'Fail to reject'} H0 at α = 0.05.\n"
        f"AIC-preferred model: {aic_preferred}"
    )

    return {
        "normal": {
            "mu": float(mu_n),
            "sigma": float(sigma_n),
            "log_likelihood": float(ll_n),
            "aic": float(aic_n),
            "bic": float(bic_n),
        },
        "student_t": {
            "nu": float(nu_t),
            "mu": float(mu_t),
            "sigma": float(sigma_t),
            "log_likelihood": float(ll_t),
            "aic": float(aic_t),
            "bic": float(bic_t),
        },
        "lr_test": {
            "statistic": float(lr_stat),
            "p_value": float(lr_pval),
        },
        "preferred_model": aic_preferred,
        "comparison_summary": comparison,
        "sample_size": n,
    }


def chi2_cdf_approx(x: float, df: int) -> float:
    """Survival function (1 - CDF) of chi-squared distribution.

    Returns P(X > x) for X ~ χ²(df).
    Used for likelihood ratio test p-values: p = P(χ²_df > LR_stat).
    """
    from scipy.stats import chi2

    return chi2.sf(x, df)


def var_cvar_normal(
    mu: float, sigma: float, alpha: float = 0.05
) -> Dict:
    """Compute VaR and CVaR under the Normal distribution.

    Parameters
    ----------
    mu : float
        Mean daily return.
    sigma : float
        Daily volatility.
    alpha : float
        Tail probability (e.g., 0.05 for 95% VaR).

    Returns
    -------
    dict
        VaR and CVaR values (daily and annualised).
    """
    z_alpha = norm.ppf(alpha)
    var_daily = mu + sigma * z_alpha
    cvar_daily = mu + sigma * norm.pdf(z_alpha) / (1 - alpha)

    return {
        "alpha": alpha,
        "distribution": "Normal",
        "var_daily": float(var_daily),
        "var_annual": float(var_daily * np.sqrt(252)),
        "cvar_daily": float(cvar_daily),
        "cvar_annual": float(cvar_daily * np.sqrt(252)),
    }


def var_cvar_t(
    nu: float, mu: float, sigma: float, alpha: float = 0.05
) -> Dict:
    """Compute VaR and CVaR under the scaled Student-t distribution.

    Parameters
    ----------
    nu : float
        Degrees of freedom.
    mu : float
        Location parameter.
    sigma : float
        Scale parameter.
    alpha : float
        Tail probability.

    Returns
    -------
    dict
        VaR and CVaR values.
    """
    q_alpha = t_dist.ppf(alpha, df=nu)
    var_daily = mu + sigma * q_alpha

    # CVaR for Student-t
    # E[t | t < q] = - (ν + q²)/(ν - 1) · t.pdf(q) / t.cdf(q) · σ
    # Actually: CVaR_α = μ + σ · [t_ν(t^{-1}_ν(α)) / (1-α)] · [(ν + q²) / (ν-1)]
    if nu > 1:
        pdf_val = t_dist.pdf(q_alpha, df=nu)
        adjustment = (nu + q_alpha**2) / (nu - 1)
        cvar_daily = mu + sigma * (pdf_val / (1 - alpha)) * adjustment
    else:
        cvar_daily = np.nan

    return {
        "alpha": alpha,
        "distribution": f"Student-t (ν = {nu:.2f})",
        "nu": float(nu),
        "var_daily": float(var_daily),
        "var_annual": float(var_daily * np.sqrt(252)),
        "cvar_daily": float(cvar_daily),
        "cvar_annual": float(cvar_daily * np.sqrt(252)),
    }


def empirical_var(
    returns: pd.Series, alpha: float = 0.05
) -> float:
    """Non-parametric (historical) VaR at level α.

    Parameters
    ----------
    returns : pd.Series
        Daily returns.
    alpha : float
        Tail probability.

    Returns
    -------
    float
        Historical VaR (α-quantile of returns).
    """
    return float(returns.dropna().quantile(alpha))


def empirical_cvar(
    returns: pd.Series, alpha: float = 0.05
) -> float:
    """Non-parametric CVaR (expected shortfall) at level α.

    Parameters
    ----------
    returns : pd.Series
        Daily returns.
    alpha : float
        Tail probability.

    Returns
    -------
    float
        Historical CVaR (mean of returns below VaR_α).
    """
    clean = returns.dropna()
    var_threshold = clean.quantile(alpha)
    tail = clean[clean <= var_threshold]
    return float(tail.mean()) if len(tail) > 0 else float(var_threshold)
