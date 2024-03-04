"""Data ingestion: fetch real ETF prices via yfinance, with simulated fallback.

Primary pair: GLD (SPDR Gold Trust) vs SLV (iShares Silver Trust).
Data period: 2019-01-01 to 2024-12-31.

Simulated fallback generates a cointegrated pair:
    X_t = random walk (non-stationary)
    Y_t = β X_t + ε_t   where ε_t ~ OU process (stationary)
Thus Y_t and X_t are cointegrated by construction.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _simulate_cointegrated_pair(
    n: int = 1500,
    beta: float = 0.5,
    theta: float = 0.05,
    mu: float = 0.0,
    sigma_ou: float = 0.04,
    sigma_rw: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic cointegrated pair.

    Asset 1 (X) follows a random walk.
    The spread ε_t follows an OU process.
    Asset 2 (Y) = β X_t + ε_t, guaranteeing Y and X are cointegrated.

    Parameters
    ----------
    n : int
        Number of observations (~6 years of daily data).
    beta : float
        Cointegrating coefficient.
    theta : float
        OU mean-reversion speed. Half-life = ln(2)/θ.
    mu : float
        OU long-run mean.
    sigma_ou : float
        OU volatility. Controls spread variability and trade frequency.
    sigma_rw : float
        Daily volatility of the random walk.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ['GLD', 'SLV'] with a business-day date index.
    """
    rng = np.random.default_rng(seed)

    # Random walk for asset X (SLV proxy)
    x_returns = rng.normal(0.0002, sigma_rw, n)  # slight drift
    x = np.log(50.0) + np.cumsum(x_returns)  # log-price of asset X
    x_price = np.exp(x)  # price of asset X

    # OU process for spread
    spread = np.zeros(n)
    dt = 1.0
    for t in range(1, n):
        d_ou = theta * (mu - spread[t - 1]) * dt + sigma_ou * rng.normal()
        spread[t] = spread[t - 1] + d_ou

    # Construct Y price: Y = β X + ε (in price space for cointegration)
    y_price = beta * x_price + spread

    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"GLD": y_price, "SLV": x_price},
        index=dates,
    )


def fetch_prices(
    tickers: Tuple[str, str] = ("GLD", "SLV"),
    start_date: str = "2019-01-01",
    end_date: str = "2024-12-31",
    fallback_to_sim: bool = True,
    use_live: bool = False,
    use_log_prices: bool = True,
) -> Dict:
    """Fetch adjusted closing prices, or use simulated cointegrated data.

    Parameters
    ----------
    tickers : tuple of str
        Two ETF tickers to download.
    start_date : str
        Start date (YYYY-MM-DD).
    end_date : str
        End date (YYYY-MM-DD).
    fallback_to_sim : bool
        If True and yfinance fails, use simulated data.
    use_live : bool
        If True, attempt to download real data from Yahoo Finance.
        If False, use simulated data directly.
    use_log_prices : bool
        Convert prices to natural logs.

    Returns
    -------
    dict
        Contains 'prices' (raw), 'log_prices', 'returns', and metadata.
    """
    prices = None
    source = None

    if use_live:
        # Attempt real data download
        try:
            import yfinance as yf

            df = yf.download(
                list(tickers),
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=True,
            )

            if isinstance(df.columns, pd.MultiIndex):
                df = df["Close"]

            df = df.rename(
                columns={t: tickers[i] for i, t in enumerate(df.columns) if t in tickers}
            )

            prices = df[[t for t in tickers if t in df.columns]].dropna()

            if len(prices) < 500:
                raise ValueError(f"Insufficient data: only {len(prices)} rows")

            source = "yfinance"
        except Exception:
            if fallback_to_sim:
                prices = _simulate_cointegrated_pair()
                source = "simulated (yfinance fallback)"
            else:
                raise RuntimeError("yfinance failed and fallback disabled.")
    else:
        # Use simulated data directly (deterministic, known cointegration)
        prices = _simulate_cointegrated_pair()
        source = "simulated (deterministic)"

    if use_log_prices:
        log_prices = np.log(prices)
    else:
        log_prices = prices.copy()

    returns = log_prices.diff().dropna()

    return {
        "prices": prices,
        "log_prices": log_prices,
        "returns": returns,
        "tickers": list(prices.columns),
        "source": source,
        "n_observations": len(prices),
        "date_range": (str(prices.index[0].date()), str(prices.index[-1].date())),
    }


def split_data(
    df: pd.DataFrame, split_date: str = "2023-01-01"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into in-sample and out-of-sample periods.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with a DatetimeIndex.
    split_date : str
        Date to split on (observations before this are in-sample).

    Returns
    -------
    tuple
        (in_sample_df, out_of_sample_df)
    """
    in_sample = df[df.index < split_date]
    out_of_sample = df[df.index >= split_date]
    return in_sample, out_of_sample
