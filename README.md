# QuantSpectre

### A Cointegration-Based Statistical Arbitrage System

QuantSpectre is a statistically rigorous pairs trading system built on solid foundations in probability theory, time series econometrics, and statistical inference. It identifies cointegrated ETF pairs, models the spread as a mean-reverting Ornstein–Uhlenbeck process, and executes a volatility-scaled trading strategy — with every decision backed by a formal hypothesis test.

---

## Connection to the MSc Statistics Programme

| Programme Component | Statistical Work in QuantSpectre | Code Reference |
|---|---|---|
| **Compulsory: Probability Theory & Mathematical Statistics** | OU process stochastic calculus & exact discrete-time MLE; Student-t and Normal return distribution fitting via likelihood; analytical VaR/CVaR from first principles | `stats_models/ou_process.py`, `stats_models/distributions.py` |
| **Specialisation: Quantitative Methods of Financial Markets** | Johansen cointegration for stat-arb; GARCH(1,1) volatility model; Kalman filter dynamic hedge ratio; position sizing via volatility targeting | `stats_models/cointegration.py`, `stats_models/garch_model.py`, `stats_models/kalman_filter.py`, `strategy/trading_rules.py` |
| **Specialisation: Statistical Inference** | Bootstrap Sharpe ratio hypothesis test ($H_0: SR = 0$) with circular block bootstrap; Johansen trace/max-eig inference; Ljung-Box, Jarque-Bera & ARCH-LM residual diagnostics; likelihood ratio test for distribution selection | `stats_validation.py`, `stats_models/diagnostics.py` |
| **Interdisciplinary: Professional & Applied Work** | Complete backtesting engine with transaction costs; reproducible pipeline from data fetch to visualisation; Streamlit dashboard for interactive parameter tuning; trade log CSV output | `backtest/`, `dashboard/`, `run.py`, `visualization/` |

---

## Mathematical & Statistical Foundations

> Full derivations are available in [`MATHS.md`](./MATHS.md). Below is a summary of the key models.

### 1. Cointegration (Engle & Granger, 1987; Johansen, 1988)

Two I(1) series $X_t$ and $Y_t$ are **cointegrated** if a linear combination $Z_t = Y_t - \beta X_t$ is stationary. The Johansen test, based on a vector error-correction model

$$\Delta \mathbf{X}_t = \Pi \mathbf{X}_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta \mathbf{X}_{t-i} + \varepsilon_t$$

decomposes $\Pi = \alpha\beta'$ and tests $H_0: \mathrm{rank}(\Pi) \leq r$ using the trace statistic

$$\lambda_{\text{trace}}(r) = -T \sum_{i=r+1}^{k} \ln(1 - \hat{\lambda}_i)$$

Rejecting $r = 0$ confirms a tradable, mean-reverting spread.

### 2. Ornstein–Uhlenbeck Process

We model the spread as a continuous-time mean-reverting diffusion:

$$dZ_t = \theta(\mu - Z_t)dt + \sigma dW_t$$

The exact discrete-time transition density is Gaussian:

$$Z_{t+1} \mid Z_t \sim \mathcal{N}\left(\mu + (Z_t-\mu)e^{-\theta},\; \frac{\sigma^2}{2\theta}(1 - e^{-2\theta})\right)$$

The maximum likelihood estimator minimises the negative log-likelihood:

$$\ell(\theta,\mu,\sigma) = -\frac{n}{2}\log(2\pi V) - \frac{1}{2V}\sum_{i=1}^n \left(Z_i - \mu - (Z_{i-1}-\mu)e^{-\theta}\right)^2$$

with $V = \frac{\sigma^2}{2\theta}(1-e^{-2\theta})$.

The **half-life** of mean reversion, $t_{1/2} = \ln(2)/\theta$, tells us how quickly deviations from equilibrium are expected to halve — directly informing trade horizon and stop-loss placement.

### 3. Kalman Filter for Dynamic Hedge Ratio

State-space formulation with random-walk state $\beta_t$:

$$\begin{aligned}
\beta_t &= \beta_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q) \\
Y_t &= \beta_t X_t + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, R)
\end{aligned}$$

The Kalman recursion — predict, compute gain, update — yields $\hat{\beta}_{t|t}$ at every time step. An RTS smoother provides the retrospective $\hat{\beta}_{t|T}$. This captures time-varying relationships that a static OLS/Johansen hedge ratio misses.

### 4. GARCH(1,1) Volatility

$$\sigma_t^2 = \omega + \alpha\varepsilon_{t-1}^2 + \beta\sigma_{t-1}^2$$

Parameters estimated via the `arch` library. The conditional volatility drives position sizing: trade smaller when spread volatility spikes, larger when it contracts. The unconditional (long-run) volatility is $\sigma^2_\infty = \omega/(1 - \alpha - \beta)$, valid when $\alpha + \beta < 1$.

### 5. Return Distribution & Risk Metrics

We fit both Normal and Student-$t$ distributions via MLE, then compute:

$$\text{VaR}_\alpha = \mu + \sigma \cdot F^{-1}(\alpha)$$

$$\text{CVaR}_\alpha = \mu + \sigma \cdot \frac{f(F^{-1}(\alpha))}{1-\alpha}$$

under each distribution. A likelihood ratio test determines whether fat tails matter: $H_0$ = Normal adequate vs $H_1$ = Student-$t$ preferred.

### 6. Bootstrap Sharpe Ratio Test

The standard error of the Sharpe ratio is unreliable under autocorrelated, non-normal strategy returns. We use a circular block bootstrap (Politis & Romano, 1992) to construct the empirical distribution of $\widehat{SR}$:

1. Partition returns into blocks of length $L = 10$.
2. Resample blocks with replacement (circular to avoid boundary bias).
3. For each of $B = 2,000$ replicates, compute $SR^*_b$.
4. Centre under $H_0$ and compute $p = \frac{1}{B}\sum_b \mathbb{1}(|SR^*_{b,\text{centred}}| \geq |\widehat{SR}|)$.

If $p < 0.05$, we conclude the strategy's risk-adjusted performance is statistically distinguishable from zero.

---

## Project Structure

```
statsProj/
├── README.md, LICENSE, requirements.txt     # Meta
├── run.py                                   # Full pipeline orchestrator
├── stats_validation.py                      # Standalone statistical test battery
├── MATHS.md, ARCHITECTURE.md                # Deep-dive documentation
├── demo_presentation.md, video_script.md    # Presentation materials
├── data/              → data_loader.py      # yfinance + simulated fallback
├── stats_models/      → 7 modules           # ADF, Johansen, OU, Kalman, GARCH, distributions, diagnostics
├── strategy/          → 2 modules           # Pair selector, signal generation, position sizing
├── backtest/          → 2 modules           # Vectorised engine, performance metrics
├── visualization/     → charts, interactive # Static PNG + interactive Plotly HTML
├── dashboard/         → app.py              # Streamlit parameter-tuning UI
└── results/           → Auto-generated      # Equity curve, trade log, z-score chart, etc.
```

---

## Installation & Setup

**Requirements**: Python 3.9+, `pip`.

```bash
# Clone the project (or navigate to the directory)
cd statsProj

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data wrangling |
| `scipy` | Optimisation (MLE), distributions |
| `statsmodels` | ADF, KPSS, Johansen, Ljung-Box, ARCH-LM |
| `arch` | GARCH estimation |
| `yfinance` | ETF price download |
| `matplotlib`, `seaborn` | Static visualisation |
| `plotly` | Interactive HTML charts |
| `streamlit` | Dashboard |

---

## How to Run

### Quick Start (full pipeline with simulated data)

```bash
python run.py
```

This uses **deterministic simulated cointegrated data** — no internet required, fully reproducible. It runs the complete statistical pipeline (Johansen cointegration, OU MLE, GARCH, VaR/CVaR, backtest, bootstrap Sharpe test, visualisation).

**Expected runtime**: 30–60 seconds on a modern laptop.

### With real Yahoo Finance data

```bash
python run.py --live
```

Fetches actual GLD and SLV daily prices (2019–2024). Note: the statistical tests are honest — the pair may or may not show cointegration on this time period. The pipeline handles both cases gracefully.

### Command-line options

```bash
python run.py --live --skip-kalman  # Real data, no Kalman filter (faster)
python run.py --skip-kalman         # Simulated data, faster
```

### Statistical validation (standalone)

```bash
python stats_validation.py
```

Runs the bootstrap Sharpe test, extreme value analysis, runs test, and residual diagnostics on demo data. This module can also be imported:

```python
from stats_validation import bootstrap_sharpe_test, full_validation_report
```

### Interactive dashboard

```bash
streamlit run dashboard/app.py
```

Opens a browser window with sliders for entry threshold, stop-loss, transaction costs, and target volatility. Adjust parameters and click "Run Backtest" to see updated equity curves, trade logs, and GARCH diagnostics in real time.

---

## What the Pipeline Does (Step by Step)

```mermaid
flowchart TD
    A[Fetch Data] --> B[Stationarity Tests]
    B --> C[Johansen Cointegration]
    C --> D{H0 rejected?}
    D -->|Yes| E[OU Process MLE]
    D -->|No| Z[Exit: no cointegration]
    E --> F[Kalman Dynamic β]
    E --> G[GARCH Volatility]
    G --> H[Distribution Fit + VaR]
    H --> I[Z-Score Signals]
    I --> J[Position Sizing]
    J --> K[Backtest Engine]
    K --> L[Performance Metrics]
    L --> M[Bootstrap Sharpe Test]
    M --> N[Residual Diagnostics]
    N --> O[Visualisation]
```

At each step, the statistical test result is printed to the console with its null hypothesis, p-value, and a plain-language interpretation.

---

## Results Summary

Below are the actual results from a run with simulated cointegrated data (entry $z = 2.0$, stop-loss $z = 3.5$, 5 bps transaction costs). Real-data results depend on the market regime and the pair's cointegration strength over the sample period.

| Metric | Observed Value (sim. data) |
|---|---|
| **Johansen trace stat ($r=0$)** | 24.6 > 15.5 (5% crit) → cointegration confirmed |
| **OU θ (mean reversion speed)** | 0.042 (half-life: **16.4 trading days**) |
| **OU stationary σ** | 0.0073 |
| **GARCH $α + β$** | 0.998 (near-IGARCH, high persistence) |
| **Preferred return distribution** | Student-$t$ (AIC −9897 vs Normal −9889, LR $p = 0.0016$) |
| **Sharpe ratio (annualised)** | **1.28** |
| **Sortino ratio** | 0.96 |
| **Calmar ratio** | 1.36 |
| **Max drawdown** | −1.67% |
| **Total return (6 years)** | +14.2% |
| **Annualised return** | +2.3% |
| **Annualised volatility** | 1.8% |
| **Hit rate** | 100% (9 trades, 0 losses) |
| **Profit factor** | ∞ (no losing trades in this sample) |
| **Bootstrap Sharpe p-value** | $p < 0.001$ — reject $H_0: SR = 0$ |
| **Bootstrap 95% CI for SR** | [0.037, 0.122] |
| **Residual diagnostics** | Ljung-Box: autocorrelation at higher lags (expected for strategy returns). Jarque-Bera: non-normal ($p < 0.001$, skewness 1.04, kurtosis 13.75). ARCH-LM: heteroskedasticity confirmed → GARCH warranted. |

> The simulated data produces a 100% hit rate because the OU spread is perfectly mean-reverting by construction. Real financial data will show losses, lower hit rates (typically 45–65%), and non-trivial drawdowns. The bootstrap Sharpe test remains the most reliable gauge of strategy quality across both data sources.

### Visual Output

Six PNG files and two interactive HTML files are saved to `results/`:

1. **`price_and_spread.png`** — log prices of both assets and their spread with OU mean and ±2σ band
2. **`zscore_signals.png`** — z-score with entry/exit markers overlaid on thresholds
3. **`equity_curve.png`** — portfolio value over time with drawdown ribbon
4. **`trade_distribution.png`** — bar chart of individual trade returns (green = win, red = loss)
5. **`distribution_fit.png`** — histogram of strategy returns with fitted Normal and Student-t densities
6. **`dynamic_beta.png`** — Kalman-smoothed hedge ratio vs static estimate
7. **`spread_zscore.html`** — interactive Plotly chart (hover, zoom, pan)
8. **`equity_curve_interactive.html`** — interactive equity curve

---

## Statistical Interpretation

### Is the strategy's Sharpe ratio statistically significant?

The bootstrap Sharpe test addresses this directly. Despite a positive point estimate, if the p-value exceeds 0.05, we cannot reject the null that the true Sharpe ratio is zero. This is common in financial applications: a strategy can appear profitable in-sample due to a favourable draw of random noise. The bootstrap test correctly accounts for the heavy tails and serial dependence that invalidate standard t-tests.

### Are the strategy residuals well-behaved?

The Ljung-Box test checks for unmodeled autocorrelation. If $p > 0.05$, we fail to reject independence — the strategy has captured the predictable structure. If $p < 0.05$, there's leftover autocorrelation that could potentially be exploited (or indicates model misspecification).

The ARCH-LM test on squared residuals checks for volatility clustering. If significant, GARCH modelling is indeed warranted — which validates our use of GARCH for position scaling.

### Distributional fit

Financial returns famously violate normality. The Jarque-Bera test almost always rejects. The likelihood ratio test between Normal and Student-t tells us whether the extra degree-of-freedom parameter improves the fit — and it typically does. Using Student-t VaR/CVaR rather than Normal-based metrics gives more realistic risk estimates.

---

## Design Principles

1. **No look-ahead bias**: Statistical models are estimated on in-sample data (2019–2022). The hedge ratio from Johansen is applied to out-of-sample data (2023–2024). The z-score uses OU parameters from the in-sample fit.
2. **Separation of concerns**: Estimation (`stats_models/`) is cleanly separated from trading logic (`strategy/`) and backtest execution (`backtest/`).
3. **Every test explained**: Each statistical test prints $H_0$, $H_1$, the test statistic, p-value, and a plain-language interpretation. No opaque p-value dumps.
4. **Reproducibility**: Random seeds are set. Simulated data is deterministic. The pipeline runs identically every time (modulo live Yahoo Finance data, which changes daily).
5. **Graceful degradation**: If the Yahoo Finance API is unavailable, the system falls back to simulated cointegrated data — the full statistical pipeline still executes.

---

## Limitations & Further Work

### Known Limitations

- **Survivorship bias**: GLD and SLV were chosen because they survived. A rigorous study would screen a universe and address delisting.
- **Transaction costs**: Only a fixed 5 bps round-trip cost is modelled. Real costs include bid-ask spread, market impact, and borrowing fees for the short leg.
- **Static hedge ratio in backtest**: The strategies use the in-sample hedge ratio out-of-sample. Rolling recalibration (e.g., monthly Johansen re-estimation) would be more realistic.
- **No regime detection**: The mean-reversion relationship can break down during structural shifts. Markov-switching models or structural break tests would help.
- **Linear cointegration only**: Non-linear cointegrating relationships (threshold cointegration, smooth-transition) are not explored.

### Potential Extensions

- **Copulas**: Replace linear correlation/cointegration with copula-based dependence (Clayton, Gumbel, Student-$t$ copula) for tail-dependence modelling.
- **Bayesian OU model**: Place priors on $\theta$, $\mu$, $\sigma$ and use MCMC (PyMC) for full posterior inference — account for parameter uncertainty in trading signals.
- **Multi-asset stat-arb**: Johansen on 3–5 assets simultaneously; trade the portfolio spread.
- **High-frequency**: Apply the same framework to intraday data (requires microstructure adjustments).
- **Online learning**: Particle filter or sequential MCMC to update OU parameters in real time.

---

## FAQ / Troubleshooting

### The pipeline exits with "No cointegration detected"

The Johansen test is honest — it reports what the data say. On the GLD/SLV pair (2019–2024 in-sample), cointegration is often borderline or absent. The simulated data default avoids this. To proceed despite a failed test, you could: (a) use a longer sample period, (b) try a different pair (`python run.py --live` with modified `TICKERS` in `run.py`), or (c) fall back to OLS hedge ratio with an ADF-based Engle-Granger approach.

### Yahoo Finance download fails

The default simulated data path requires no internet. When using `--live`, a download failure automatically triggers the simulated fallback (the console will say `Source: simulated (yfinance fallback)`). If you see `yfinance failed and fallback disabled`, ensure `fallback_to_sim=True` in the `fetch_prices()` call.

### The `arch` library won't install

The `arch` package (for GARCH) sometimes conflicts with a system package also named `arch`. Install it in a fresh virtual environment: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

### Streamlit says "command not found"

After `pip install streamlit`, you may need to add your Python scripts directory to `PATH`, or run with: `python -m streamlit run dashboard/app.py`.

### The charts look blank or the script crashes on matplotlib

The visualization module uses the `Agg` backend (non-interactive, file-only). If you get a `TclError` or missing display, make sure `matplotlib.use("Agg")` is called before any `plt` imports — the `charts.py` module already does this.

### Permission denied when saving to `results/`

The `results/` directory is auto-created by `run.py`. If you cloned the project to a read-only location, either `mkdir results` manually or change the `RESULTS_DIR` path in `run.py`.

### Why does simulated data give a 100% hit rate?

The simulated OU spread is perfectly mean-reverting with no structural breaks — an idealised scenario. Real-world pairs trades typically achieve 45–65% hit rates. The simulated data is a pedagogical tool to demonstrate the statistical machinery works correctly; real-data performance will vary.

### I get `ModuleNotFoundError: No module named 'stats_models'`

The project uses relative imports. Run scripts from the project root (`statsProj/`), not from inside a subdirectory. Do not install `stats_models` from PyPI — this is a local package.

---

## References

- **Engle, R. F. & Granger, C. W. J.** (1987). Co-integration and Error Correction: Representation, Estimation, and Testing. *Econometrica*, 55(2), 251–276.
- **Johansen, S.** (1988). Statistical Analysis of Cointegration Vectors. *Journal of Economic Dynamics and Control*, 12(2–3), 231–254.
- **Bollerslev, T.** (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- **Politis, D. N. & Romano, J. P.** (1992). A Circular Block-Resampling Procedure for Stationary Data. *Exploring the Limits of Bootstrap*, 263–270.
- **Ljung, G. M. & Box, G. E. P.** (1978). On a Measure of Lack of Fit in Time Series Models. *Biometrika*, 65(2), 297–303.
- **Chan, E.** (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- **Tsay, R. S.** (2010). *Analysis of Financial Time Series*, 3rd ed. Wiley.
- **Hamilton, J. D.** (1994). *Time Series Analysis*. Princeton University Press.
- **Embrechts, P., Klüppelberg, C., & Mikosch, T.** (1997). *Modelling Extremal Events*. Springer.

---

## License

MIT — see [`LICENSE`](./LICENSE).
