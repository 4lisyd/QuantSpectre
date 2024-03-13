"""Trading signal generation and position management.

The spread is defined as:
    S_t = P_{1t} - β · P_{2t}

where β is the hedge ratio (from Johansen cointegration or OLS).

The z-score of the spread relative to the OU model is:
    z_t = (S_t - μ̂) / σ̂_stat

where μ̂ is the OU long-run mean and σ̂_stat = σ̂_OU / √(2θ̂)
is the stationary standard deviation.

Trading Rules
-------------
Entry:
    z_t < -entry_threshold  →  Long the spread (long asset 1, short β units of asset 2)
    z_t > +entry_threshold  →  Short the spread (short asset 1, long β units of asset 2)

Exit:
    z_t crosses 0 (from either direction) → close position
    OR |z_t| > stop_loss_threshold → emergency exit

Position Sizing:
    Fixed fractional: position = capital / (asset1_price * spread_vol * leverage_multiplier)
    Volatility target: scale position to target portfolio vol.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd


def compute_zscore(
    spread: pd.Series,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
    rolling_window: Optional[int] = None,
) -> pd.Series:
    """Compute the z-score of a spread series.

    If mu and sigma are provided (from OU MLE), use those values.
    If rolling_window is provided, compute a rolling z-score.

    Parameters
    ----------
    spread : pd.Series
        The spread series.
    mu : float, optional
        Long-run mean (e.g., from OU MLE).
    sigma : float, optional
        Reference standard deviation (e.g., stationary std from OU).
    rolling_window : int, optional
        Window for rolling mean/std estimation.

    Returns
    -------
    pd.Series
        Z-score series.
    """
    s = spread.dropna()

    if mu is not None and sigma is not None:
        mean_use = mu
        std_use = sigma
    elif rolling_window is not None:
        mean_use = s.rolling(rolling_window, min_periods=rolling_window // 2).mean()
        std_use = s.rolling(rolling_window, min_periods=rolling_window // 2).std()
        # Pad earlier values with expanding estimates
        expanding_mean = s.expanding().mean().where(std_use.isna())
        expanding_std = s.expanding().std().where(std_use.isna())
        mean_use = mean_use.fillna(expanding_mean)
        std_use = std_use.fillna(expanding_std)
    else:
        mean_use = s.mean()
        std_use = s.std()

    zscore = (s - mean_use) / std_use
    zscore.name = "zscore"
    return zscore


def generate_signals(
    zscore: pd.Series,
    spread: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.0,
    stop_loss_threshold: float = 3.5,
) -> pd.DataFrame:
    """Generate trading signals from the spread z-score.

    Signal conventions:
        +1  = Long the spread (expect mean reversion upward)
        -1  = Short the spread (expect mean reversion downward)
         0  = Flat (no position)

    Parameters
    ----------
    zscore : pd.Series
        Z-score of the spread.
    spread : pd.Series
        The spread itself (for stop-loss reference).
    entry_threshold : float
        Absolute z-score to trigger entry.
    exit_threshold : float
        Absolute z-score to trigger exit (reversion to mean).
    stop_loss_threshold : float
        Absolute z-score for emergency stop-loss.

    Returns
    -------
    pd.DataFrame
        Columns: ['signal', 'position', 'trade_action'].
        trade_action: 'enter_long', 'enter_short', 'exit', 'stop_loss', 'hold'
    """
    n = len(zscore)
    signal = pd.Series(0.0, index=zscore.index, name="signal")
    position = pd.Series(0.0, index=zscore.index, name="position")
    trade_action = pd.Series("hold", index=zscore.index, name="trade_action")

    current_position = 0
    entry_z = 0.0  # Z-score at which the current trade was entered

    for t in range(1, n):
        z = zscore.iloc[t]
        z_prev = zscore.iloc[t - 1]

        if current_position == 0:
            # No position — check for entry
            if z < -entry_threshold:
                current_position = 1
                entry_z = z
                trade_action.iloc[t] = "enter_long"
            elif z > entry_threshold:
                current_position = -1
                entry_z = z
                trade_action.iloc[t] = "enter_short"

        elif current_position == 1:
            # Long spread — check exit / stop-loss
            if abs(z) > stop_loss_threshold:
                current_position = 0
                trade_action.iloc[t] = "stop_loss"
            elif z >= exit_threshold:
                current_position = 0
                trade_action.iloc[t] = "exit"

        elif current_position == -1:
            # Short spread — check exit / stop-loss
            if abs(z) > stop_loss_threshold:
                current_position = 0
                trade_action.iloc[t] = "stop_loss"
            elif z <= exit_threshold:
                current_position = 0
                trade_action.iloc[t] = "exit"

        position.iloc[t] = current_position

    # Carry forward positions (hold after entry)
    for t in range(1, n):
        if position.iloc[t] == 0 and position.iloc[t - 1] != 0:
            # Already handled above
            pass
        elif position.iloc[t] == 0 and position.iloc[t - 1] == 0:
            pass

    # Fill any gaps
    position = position.ffill().fillna(0)
    signal.iloc[:] = position.values

    return pd.DataFrame(
        {"signal": signal, "position": position, "trade_action": trade_action},
        index=zscore.index,
    )


def compute_position_size(
    capital: float,
    price_1: pd.Series,
    price_2: pd.Series,
    hedge_ratio: float,
    spread_vol: float,
    target_vol: float = 0.15,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    """Compute position sizes with volatility-targeted sizing.

    Position size is scaled so that the portfolio daily vol ≈ target_vol / √252.

    The dollar-neutral portfolio value is:
        V = n_shares_1 * P_1 - n_shares_2 * P_2
        where n_shares_2 = β * n_shares_1

    Portfolio daily return: r_t ≈ n_shares_1 * (dP_1 - β dP_2) / capital
    The spread daily return has vol spread_vol.

    So: n_shares_1 = (capital * target_vol_daily) / (spread_vol * P_1)

    Parameters
    ----------
    capital : float
        Initial capital.
    price_1, price_2 : pd.Series
        Price series of the two assets.
    hedge_ratio : float
        Hedge ratio (units of asset 2 per unit of asset 1).
    spread_vol : float
        Daily volatility of the spread.
    target_vol : float
        Annualised target portfolio volatility (e.g., 0.15 = 15%).
    max_leverage : float
        Maximum leverage multiple.

    Returns
    -------
    pd.DataFrame
        Columns: ['shares_1', 'shares_2', 'notional_1', 'notional_2', 'leverage']
    """
    target_vol_daily = target_vol / np.sqrt(252)

    # Number of shares per unit of capital
    shares_1 = (capital * target_vol_daily) / (spread_vol * price_1)
    shares_2 = hedge_ratio * shares_1

    notional_1 = shares_1 * price_1
    notional_2 = shares_2 * price_2

    gross_notional = abs(notional_1) + abs(notional_2)
    leverage = gross_notional / capital

    # Cap leverage
    cap_mask = leverage > max_leverage
    if cap_mask.any():
        scale = max_leverage / leverage[cap_mask]
        shares_1[cap_mask] *= scale
        shares_2[cap_mask] *= scale
        notional_1 = shares_1 * price_1
        notional_2 = shares_2 * price_2
        gross_notional = abs(notional_1) + abs(notional_2)
        leverage = gross_notional / capital

    return pd.DataFrame(
        {
            "shares_1": shares_1,
            "shares_2": shares_2,
            "notional_1": notional_1,
            "notional_2": notional_2,
            "gross_notional": gross_notional,
            "leverage": leverage,
        },
        index=price_1.index,
    )


def compute_strategy_returns(
    signals: pd.DataFrame,
    log_returns: pd.DataFrame,
    hedge_ratio: float,
    transaction_cost_bps: float = 5,
) -> pd.DataFrame:
    """Compute strategy returns from signals and asset log returns.

    The strategy is dollar-neutral:
        r_strat = position * (r_asset1 - β * r_asset2)

    Transaction costs are subtracted when the position changes.

    Parameters
    ----------
    signals : pd.DataFrame
        From generate_signals(), must have 'signal' and 'position' columns.
    log_returns : pd.DataFrame
        Log returns of the two assets (columns aligned with the pair).
    hedge_ratio : float
        Hedge ratio.
    transaction_cost_bps : float
        Round-trip transaction cost in basis points (e.g., 5 bps).

    Returns
    -------
    pd.DataFrame
        Columns: ['spread_return', 'position', 'strategy_return', 'cumulative_return',
                   'trade_action', 'transaction_cost']
    """
    r1 = log_returns.iloc[:, 0]
    r2 = log_returns.iloc[:, 1]

    spread_return = r1 - hedge_ratio * r2
    position = signals["position"].shift(1).fillna(0)

    # Gross strategy return
    strategy_return = position * spread_return

    # Transaction costs on position changes
    pos_change = position.diff().abs().fillna(0)
    tc_bps = transaction_cost_bps / 10000.0  # Convert to decimal
    transaction_cost = pos_change * tc_bps

    strategy_return_net = strategy_return - transaction_cost

    cumulative_return = (1 + strategy_return_net).cumprod() - 1

    result = pd.DataFrame(
        {
            "spread_return": spread_return,
            "position": position,
            "strategy_return": strategy_return_net,
            "cumulative_return": cumulative_return,
            "trade_action": signals["trade_action"],
            "transaction_cost": transaction_cost,
        },
        index=log_returns.index,
    )
    return result
