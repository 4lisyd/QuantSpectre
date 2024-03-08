"""Kalman filter for dynamic hedge ratio estimation.

The state-space model for dynamic linear regression:

State equation (hidden state: hedge ratio β_t):
    β_t = β_{t-1} + η_t,   η_t ~ N(0, Q)

Observation equation:
    Y_t = β_t · X_t + ε_t,  ε_t ~ N(0, R)

where:
    Y_t  — log price of asset 1 (e.g., GLD)
    X_t  — log price of asset 2 (e.g., SLV)
    β_t  — dynamic hedge ratio (state variable)
    Q    — state noise variance (controls how quickly β evolves)
    R    — observation noise variance

The Kalman filter recursively computes:
    1. Prediction step:  β̂_{t|t-1}, P_{t|t-1}
    2. Kalman gain:      K_t = P_{t|t-1} X_t / (X_t² P_{t|t-1} + R)
    3. Update step:      β̂_{t|t} = β̂_{t|t-1} + K_t (Y_t - X_t β̂_{t|t-1})
                         P_{t|t} = (1 - K_t X_t) P_{t|t-1}

The smoothed estimate (RTS smoother) is also computed for
a retrospective view of β_t.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _initial_ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    """Compute OLS slope as initial beta estimate."""
    X_design = np.column_stack([np.ones(len(x)), x])
    beta_ols = np.linalg.lstsq(X_design, y, rcond=None)[0]
    return float(beta_ols[1])


def kalman_filter(
    y: pd.Series,
    x: pd.Series,
    Q: float = 1e-5,
    R: Optional[float] = None,
    initial_beta: Optional[float] = None,
    initial_P: float = 1.0,
) -> Dict:
    """Run a Kalman filter to estimate a dynamic hedge ratio.

    Parameters
    ----------
    y : pd.Series
        Log price of the dependent asset.
    x : pd.Series
        Log price of the independent asset.
    Q : float
        State noise variance. Smaller values → smoother beta.
    R : float, optional
        Observation noise variance. If None, estimated from OLS residuals.
    initial_beta : float, optional
        Initial hedge ratio guess. If None, uses OLS.
    initial_P : float
        Initial state covariance.

    Returns
    -------
    dict
        Filtered and smoothed beta estimates, prediction errors,
        Kalman gains, and log-likelihood.
    """
    y_arr = y.values.astype(np.float64)
    x_arr = x.values.astype(np.float64)
    n = len(y_arr)

    if initial_beta is None:
        initial_beta = _initial_ols_beta(y_arr, x_arr)

    if R is None:
        residuals = y_arr - initial_beta * x_arr
        R = float(np.var(residuals))
        R = max(R, 1e-10)

    # Allocate arrays
    beta_pred = np.zeros(n)
    beta_upd = np.zeros(n)
    P_pred = np.zeros(n)
    P_upd = np.zeros(n)
    K = np.zeros(n)
    innovation = np.zeros(n)
    innovation_var = np.zeros(n)

    # Initialisation
    beta_upd[0] = initial_beta
    P_upd[0] = initial_P
    beta_pred[0] = initial_beta
    P_pred[0] = initial_P

    # Forward filter
    for t in range(1, n):
        # Predict
        beta_pred[t] = beta_upd[t - 1]
        P_pred[t] = P_upd[t - 1] + Q

        # Innovation (prediction error)
        innov = y_arr[t] - beta_pred[t] * x_arr[t]
        innovation[t] = innov

        # Innovation variance
        S = x_arr[t] ** 2 * P_pred[t] + R
        innovation_var[t] = S

        # Kalman gain
        K[t] = P_pred[t] * x_arr[t] / S

        # Update
        beta_upd[t] = beta_pred[t] + K[t] * innov
        P_upd[t] = (1.0 - K[t] * x_arr[t]) * P_pred[t]

    # RTS smoother (backward pass)
    beta_smooth = np.copy(beta_upd)
    P_smooth = np.copy(P_upd)
    for t in range(n - 2, -1, -1):
        L = P_upd[t] / P_pred[t + 1] if P_pred[t + 1] > 0 else 0
        beta_smooth[t] = beta_upd[t] + L * (beta_smooth[t + 1] - beta_pred[t + 1])
        P_smooth[t] = P_upd[t] + L**2 * (P_smooth[t + 1] - P_pred[t + 1])

    # Log-likelihood
    log_lik = 0.0
    for t in range(1, n):
        S = innovation_var[t]
        if S > 0:
            log_lik += -0.5 * np.log(2 * np.pi * S) - 0.5 * innovation[t] ** 2 / S

    return {
        "beta_filtered": beta_upd,
        "beta_smoothed": beta_smooth,
        "beta_predicted": beta_pred,
        "P_filtered": P_upd,
        "P_smoothed": P_smooth,
        "P_predicted": P_pred,
        "kalman_gain": K,
        "innovation": innovation,
        "innovation_variance": innovation_var,
        "log_likelihood": float(log_lik),
        "Q": Q,
        "R": R,
    }


def kalman_spread(
    y: pd.Series, x: pd.Series, beta: np.ndarray
) -> pd.Series:
    """Compute the dynamic spread using the Kalman-filtered hedge ratio.

    S_t = Y_t - β̂_t · X_t

    Parameters
    ----------
    y : pd.Series
        Log price of asset 1.
    x : pd.Series
        Log price of asset 2.
    beta : ndarray
        Kalman-filtered (or smoothed) hedge ratio.

    Returns
    -------
    pd.Series
        Dynamic spread series.
    """
    spread = y.values - beta * x.values
    return pd.Series(spread, index=y.index, name="spread_kalman")


def optimise_kalman_hyperparams(
    y: pd.Series, x: pd.Series, q_candidates=None
) -> Dict:
    """Grid search over Q to find the best Kalman filter by log-likelihood.

    Parameters
    ----------
    y : pd.Series
        Log price of asset 1.
    x : pd.Series
        Log price of asset 2.
    q_candidates : list, optional
        Candidate Q values. If None, uses a geometric grid.

    Returns
    -------
    dict
        Best Q, best R, best log-likelihood, and comparison table.
    """
    if q_candidates is None:
        q_candidates = np.logspace(-8, -1, 20)

    best_q = None
    best_ll = -np.inf
    results = []

    for q in q_candidates:
        kf = kalman_filter(y, x, Q=q)
        ll = kf["log_likelihood"]
        results.append({"Q": q, "R": kf["R"], "log_likelihood": ll})
        if ll > best_ll:
            best_ll = ll
            best_q = q
            best_R = kf["R"]

    return {
        "best_Q": float(best_q),
        "best_R": float(best_R),
        "best_log_likelihood": float(best_ll),
        "grid_results": results,
    }
