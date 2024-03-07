"""Maximum Likelihood Estimation for the Ornstein-Uhlenbeck process.

The OU process is defined by the SDE:
    dX_t = θ (μ - X_t) dt + σ dW_t

where:
    θ > 0  — speed of mean reversion
    μ      — long-run mean
    σ > 0  — instantaneous volatility
    W_t    — standard Brownian motion

Exact discrete-time transition density for step size Δ:
    X_{t+Δ} | X_t ~ N( μ + (X_t - μ) e^{-θΔ} ,  (σ² / (2θ)) (1 - e^{-2θΔ}) )

The MLE minimises the negative log-likelihood:
    ℓ(θ, μ, σ) = Σ_{t=0}^{n-1} [ ½ log(2π V) + (X_{t+1} - M_t)² / (2V) ]

where:
    M_t = μ + (X_t - μ) e^{-θΔ}
    V   = (σ² / (2θ)) (1 - e^{-2θΔ})

Half-life of mean reversion:
    t_{½} = ln(2) / θ

Interpretation: after t_{½} time units, the expected distance
to the mean is halved.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _ou_nll(
    params: np.ndarray, X: np.ndarray, dt: float
) -> float:
    """Negative log-likelihood for the OU process.

    Parameters
    ----------
    params : ndarray
        [theta, mu, sigma] — note theta and sigma are log-transformed
        inside the optimiser for positivity constraints.
    X : ndarray
        Observed process values.
    dt : float
        Time step between observations.
    """
    theta, mu, sigma = params
    if theta <= 1e-12 or sigma <= 1e-12:
        return 1e15

    n = len(X) - 1
    exp_neg = np.exp(-theta * dt)
    cond_mean = mu + (X[:-1] - mu) * exp_neg
    cond_var = (sigma**2 / (2 * theta)) * (1 - exp_neg**2)

    if cond_var <= 1e-15:
        return 1e15

    residuals = X[1:] - cond_mean
    nll = 0.5 * n * np.log(2 * np.pi * cond_var) + 0.5 * np.sum(residuals**2 / cond_var)
    return nll


def ou_mle(
    spread: pd.Series,
    dt: float = 1.0,
    method: str = "L-BFGS-B",
    verbose: bool = False,
) -> Dict:
    """Estimate OU process parameters via maximum likelihood.

    Parameters
    ----------
    spread : pd.Series
        The mean-reverting spread series.
    dt : float
        Time step (1.0 for daily data).
    method : str
        Optimisation method passed to scipy.optimize.minimize.
    verbose : bool
        Print optimisation details.

    Returns
    -------
    dict
        Estimated parameters, half-life, standard errors, log-likelihood,
        and fitted values.
    """
    X = spread.dropna().values.astype(np.float64)

    # Initial guesses
    mu0 = np.mean(X)
    # Estimate theta from AR(1) autocorrelation
    diffs = np.diff(X)
    ar1_corr = np.corrcoef(X[:-1], X[1:])[0, 1] if len(X) > 2 else 0.5
    ar1_corr = max(min(ar1_corr, 0.999), 0.01)
    theta0 = -np.log(ar1_corr) / dt
    theta0 = max(theta0, 1e-6)
    sigma0 = np.std(diffs)

    bounds = [
        (1e-8, None),   # theta > 0
        (None, None),    # mu unconstrained
        (1e-8, None),    # sigma > 0
    ]

    result = minimize(
        _ou_nll,
        x0=np.array([theta0, mu0, sigma0]),
        args=(X, dt),
        method=method,
        bounds=bounds,
        options={"maxiter": 5000},
    )

    theta_hat, mu_hat, sigma_hat = result.x
    half_life_val = np.log(2) / theta_hat if theta_hat > 0 else np.inf

    # Compute standard errors from the Hessian (observed Fisher information)
    # Numerical approximation via finite differences
    eps = 1e-6
    hessian = np.zeros((3, 3))
    f0 = result.fun
    x0_vec = np.array([theta_hat, mu_hat, sigma_hat])
    for i in range(3):
        for j in range(3):
            ei = np.zeros(3)
            ej = np.zeros(3)
            ei[i] = eps
            ej[j] = eps
            fpp = _ou_nll(x0_vec + ei + ej, X, dt)
            fpm = _ou_nll(x0_vec + ei - ej, X, dt)
            fmp = _ou_nll(x0_vec - ei + ej, X, dt)
            fmm = _ou_nll(x0_vec - ei - ej, X, dt)
            hessian[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)

    try:
        cov_matrix = np.linalg.inv(hessian)
        std_errors = np.sqrt(np.maximum(np.diag(cov_matrix), 0))
        param_names = ["theta", "mu", "sigma"]
        se_dict = {name: float(se) for name, se in zip(param_names, std_errors)}
        se_half_life = float(std_errors[0] * half_life_val / theta_hat) if theta_hat > 0 else np.inf
    except np.linalg.LinAlgError:
        se_dict = {"theta": np.nan, "mu": np.nan, "sigma": np.nan}
        se_half_life = np.nan

    # Fitted values: conditional expectations
    exp_neg = np.exp(-theta_hat * dt)
    fitted = np.full_like(X, np.nan)
    fitted[0] = X[0]
    for t in range(1, len(X)):
        fitted[t] = mu_hat + (X[t - 1] - mu_hat) * exp_neg

    # Model-implied stationary standard deviation
    stat_std = sigma_hat / np.sqrt(2 * theta_hat) if theta_hat > 0 else np.inf

    return {
        "theta": float(theta_hat),
        "mu": float(mu_hat),
        "sigma": float(sigma_hat),
        "half_life": float(half_life_val),
        "stationary_std": float(stat_std),
        "std_errors": se_dict,
        "se_half_life": float(se_half_life),
        "log_likelihood": float(-result.fun),
        "converged": bool(result.success),
        "n_iterations": int(result.nit),
        "optimiser_message": str(result.message),
        "fitted_values": fitted,
        "sample_size": len(X),
    }


def ou_forecast(
    current: float, mu: float, theta: float, horizon: int, dt: float = 1.0
) -> np.ndarray:
    """Forecast the OU process forward from a current value.

    E[X_{t+h} | X_t] = μ + (X_t - μ) e^{-θ h dt}
    Var[X_{t+h} | X_t] = (σ²/(2θ)) (1 - e^{-2θ h dt})

    Parameters
    ----------
    current : float
        Current value of the process.
    mu : float
        Long-run mean.
    theta : float
        Mean reversion speed.
    horizon : int
        Number of steps to forecast.
    dt : float
        Time step.

    Returns
    -------
    ndarray
        Forecast means of length horizon.
    """
    steps = np.arange(1, horizon + 1)
    forecast = mu + (current - mu) * np.exp(-theta * steps * dt)
    return forecast
