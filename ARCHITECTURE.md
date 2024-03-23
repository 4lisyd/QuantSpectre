# Architecture & Design

## Table of Contents

1. [System Overview](#system-overview)
2. [Layer 1: Data Ingestion](#layer-1-data-ingestion-data)
3. [Layer 2: Statistical Models](#layer-2-statistical-models-stats_models)
4. [Layer 3: Strategy](#layer-3-strategy-strategy)
5. [Layer 4: Backtest](#layer-4-backtest-backtest)
6. [Layer 5: Validation](#layer-5-validation-stats_validationpy)
7. [Layer 6: Visualisation](#layer-6-visualisation-visualization)
8. [Layer 7: Dashboard](#layer-7-dashboard-dashboard)
9. [Data Flow](#data-flow-single-run)
10. [Key Design Principles](#key-design-principles)

---

## System Overview

QuantSpectre is a multi-layered statistical trading system. The architecture follows a **pipeline pattern**: each stage transforms data and feeds forward into the next, with statistical validation applied at every step.

```mermaid
flowchart LR
    subgraph Data["DATA"]
        A[("data_loader.py<br/>yfinance +<br/>simulated fallback")]
    end

    subgraph Models["STATS MODELS (7 modules)"]
        B1[stationarity.py<br/>ADF / KPSS]
        B2[cointegration.py<br/>Johansen]
        B3[ou_process.py<br/>MLE]
        B4[kalman_filter.py<br/>Kalman]
        B5[garch_model.py<br/>GARCH 1,1]
        B6[distributions.py<br/>VaR / CVaR]
        B7[diagnostics.py<br/>LB / JB / ARCH]
    end

    subgraph Strategy["STRATEGY"]
        C1[pair_selector.py]
        C2[trading_rules.py<br/>z-score / signals / sizing]
    end

    subgraph Backtest["BACKTEST"]
        D1[engine.py<br/>vectorised P&amp;L]
        D2[metrics.py<br/>Sharpe / DD / hit rate]
    end

    subgraph Output["OUTPUT"]
        E1[validation<br/>bootstrap + EVT]
        E2[visualization<br/>PNG + HTML]
        E3[dashboard<br/>Streamlit]
    end

    A --> B1 --> B2 --> B3 --> C2
    B4 & B5 & B6 & B7 --> C2
    C2 --> D1 --> D2
    D2 --> E1
    D1 --> E2
    D2 --> E3
```

The **bold arrows** represent the primary data flow. Dashed paths are the Kalman filter, GARCH, distribution fitting, and diagnostics — these enrich the signal generation but the pipeline can run without them.

---

## Layer 1: Data Ingestion (`data/`)

Responsibility: Fetch, validate, and prepare price data.

**`data_loader.py`**
- Fetches daily adjusted close prices from Yahoo Finance via `yfinance`.
- Primary tickers: `GLD` (gold) and `SLV` (silver).
- Period: 2019-01-01 to 2024-12-31, split into in-sample (pre-2023) and out-of-sample.
- **Simulated fallback**: Generates a synthetic cointegrated pair via a discretized OU process and random walk. This guarantees the system runs offline with known ground-truth cointegration.
- Returns a dictionary with `prices`, `log_prices`, `returns`, and metadata.

### Why simulated data?
If `yfinance` is unavailable or the network is down, the system generates a pair where cointegration holds by construction. The stats models are still exercised fully, and the simulated data has known parameters that the MLE can be benchmarked against.

---

## Layer 2: Statistical Models (`stats_models/`)

This is the intellectual core of the project. Each module encapsulates one statistical method with clear null hypotheses and plain-language interpretation.

| Module | Method | Key H0 |
|--------|--------|--------|
| `stationarity.py` | ADF test | Unit root (non-stationary) |
| | KPSS test | Trend-stationary |
| `cointegration.py` | Johansen trace & max-eig | At most r cointegrating vectors |
| `ou_process.py` | MLE for OU parameters | (estimation, not hypothesis testing) |
| `kalman_filter.py` | Linear Kalman filter + RTS smoother | (state estimation) |
| `garch_model.py` | GARCH(1,1) via `arch` library | (volatility modelling) |
| `distributions.py` | MLE for Normal & Student-t | LR test: Normal adequate? |
| `diagnostics.py` | Ljung-Box | No autocorrelation |
| | Jarque-Bera | Normally distributed |
| | ARCH-LM | No ARCH effects |

**Interface conventions**: Every stats model function accepts a `pd.Series` or `pd.DataFrame` and returns a `dict` containing the test statistic, p-value, and a `str` field with a plain-language `interpretation` or `conclusion`. This uniform interface makes the modules interchangeable — each one can be called in isolation and its output can be inspected without knowledge of the internal implementation.

### Design decisions

- **OU MLE**: Uses exact discrete-time likelihood (not the AR(1)→OU approximation). Hessian-based standard errors are computed via finite differences.
- **Kalman filter**: Linear state-space with random-walk state for the hedge ratio. Q and R parameters control smoothness; Q is grid-optimised.
- **GARCH**: Delegates to the well-tested `arch` library. Rescaling of returns by 100x avoids numerical issues.
- **Distributions**: Maximum likelihood with L-BFGS-B for constrained optimisation. Model selection via AIC, BIC, and likelihood ratio test.

---

## Layer 3: Strategy (`strategy/`)

Bridges statistical estimates to tradable signals.

**`pair_selector.py`**
- Correlation screening (Pearson, Spearman).
- OLS hedge ratio, spread ADF, AR(1) half-life.
- Used when scanning a universe of pairs (extensible).

**`trading_rules.py`**
- **Z-score**: `z_t = (S_t - μ) / σ_stat` where μ and σ come from the OU MLE (not a rolling window — the OU model provides the structurally correct normalisation).
- **Signal logic**: 
  - `z < -entry` → long spread (reversion up).
  - `z > +entry` → short spread (reversion down).
  - `z` crosses 0 → exit.
  - `|z| > stop_loss` → emergency exit.
- **Position sizing**: Volatility-targeted: `n_shares = capital · σ_target_daily / (σ_spread · P₁)`. Leverage is capped.
- **Transaction costs**: Subtracted on position changes at the configured bps rate.
- **Return computation**: Dollar-neutral spread return = `position · (r₁ - β · r₂)`.

---

## Layer 4: Backtest (`backtest/`)

**`engine.py`**
- Vectorised P&L from daily returns.
- Trade log: extracts entry/exit pairs from signals, records holding period, log return, win/loss flag.
- Equity curve, drawdown series.

**`metrics.py`**
- Sharpe, Sortino, Calmar ratios.
- Total return, annualised return and volatility.
- Hit rate, average win/loss, profit factor.
- Maximum consecutive wins/losses.
- Tracking error and information ratio (if benchmark provided).

---

## Layer 5: Validation (`stats_validation.py`)

Runs *after* the backtest to assess whether the strategy's returns are statistically meaningful.

| Test | Purpose |
|------|---------|
| Bootstrap Sharpe test | H0: SR = 0. Accounts for serial dependence via block bootstrap. |
| Bootstrap mean return test | H0: mean = 0. |
| Extreme Value Theory | GPD fit to tail exceedances for extreme VaR. |
| Runs test | H0: signs of returns are random (no clustering). |
| Jarque-Bera | H0: normality of returns. |

---

## Layer 6: Visualisation (`visualization/`)

Dual output: static publication-quality charts (matplotlib/seaborn, PNG) and interactive exploration charts (Plotly, HTML).

| Output | Module | Format |
|--------|--------|--------|
| Prices + spread | `charts.plot_prices_and_spread()` | PNG |
| Z-score + signals | `charts.plot_zscore_signals()` | PNG |
| Equity curve + DD | `charts.plot_equity_curve()` | PNG |
| Trade distribution | `charts.plot_trade_distribution()` | PNG |
| Distribution fits | `charts.plot_distribution_fit()` | PNG |
| Dynamic beta | `charts.plot_dynamic_beta()` | PNG |
| Interactive spread | `interactive.interactive_spread_zscore()` | HTML |
| Interactive equity | `interactive.interactive_equity_curve()` | HTML |

---

## Layer 7: Dashboard (`dashboard/`)

**Streamlit app** (`app.py`) is a self-contained reimplementation of the pipeline (it does not wrap `run.py`). It:
- Runs an independent data fetch → Johansen → OU MLE → GARCH → signals → backtest loop.
- Uses `@st.cache_data(ttl=300)` to cache the `yfinance` download for 5 minutes.
- Provides sidebar sliders for entry threshold, stop-loss, transaction costs, and target volatility.
- Renders real-time Plotly charts of the equity curve, spread, z-score, GARCH conditional volatility, and trade log as a formatted dataframe.
- Excludes the Kalman filter, distribution fitting, and bootstrap validation steps (these are in `run.py`) — the dashboard is focused on the interactive trading experience.

---

## Data Flow (single run)

```mermaid
flowchart TD
    A[fetch_prices] --> B[log_prices + returns]
    B --> C[johansen_test → hedge_ratio]
    C --> D[compute_spread + ou_mle → μ, σ, half-life]
    D --> E[kalman_filter → dynamic β]
    D --> F[fit_garch → conditional vol]
    D --> G[fit_distributions → VaR/CVaR]
    E & F & G --> H[compute_zscore + generate_signals]
    H --> I[compute_strategy_returns]
    I --> J[run_backtest → equity, metrics, trades]
    J --> K[stats_validation → bootstrap + diagnostics]
    J --> L[visualization → PNG + HTML]
```

---

## Key Design Principles

1. **Separation of estimation and trading**: Statistical models are estimated on in-sample data. The hedge ratio from cointegration is applied out-of-sample. No look-ahead bias.

2. **Every test is explained**: Each statistical test prints its null hypothesis and p-value interpretation. No black boxes.

3. **Reproducibility**: Random seeds are set. Simulated data is deterministic given the seed. Results are fully reproducible.

4. **Graceful degradation**: If real data fails, simulated data takes over. The pipeline never crashes — it always produces output.

5. **Modularity**: Each statistical method lives in its own file. Tests and models are importable independently. The system can be used as a library (`from stats_models.cointegration import johansen_test`).

6. **Pedagogical clarity**: Code comments explain *why*, not *what*. Statistical derivations are in [`MATHS.md`](./MATHS.md) and [`README.md`](./README.md). The code is the implementation, the docs are the theory.
