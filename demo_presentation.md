# QuantSpectre: 5-Minute Presentation

> **Speaker Timing**: ~5 minutes total. Each slide has a recommended duration [in brackets].
> **Visual Assets**: All PNG/HTML outputs referenced below are auto-generated in `results/`.
> **Speaker Notes**: Preceded by `> ` — these are hints for verbal delivery, not on-screen text.

---

## Slide 1: Title [20 sec]

> **QuantSpectre: A Statistically Rigorous Pairs Trading System**
>
> Cointegration-Based Statistical Arbitrage with OU Process Modelling, Kalman Filtering, and GARCH Volatility
>
> MSc Statistics Portfolio Project

> *Speaker*: Introduce yourself. "This project demonstrates how formal statistical inference — not black-box machine learning — can drive an algorithmic trading strategy. Every decision is backed by a hypothesis test with a clear null and alternative."

---

## Slide 2: The Statistical Foundations [55 sec]

- **Cointegration** (Johansen, 1988): Two non-stationary price series share a stationary linear combination. The spread $Z_t = Y_t - \beta X_t$ is mean-reverting — this is the tradable signal.
- **OU Process MLE**: Model the spread as $dZ_t = \theta(\mu - Z_t)dt + \sigma dW_t$. MLE yields $\theta$ (speed of reversion), $\mu$ (equilibrium), $\sigma$ (volatility). Half-life $t_{1/2} = \ln(2)/\theta$ tells us expected trade duration. We use the **exact** discrete-time likelihood — not an Euler approximation.
- **Kalman Filter**: State-space model with random-walk $\beta_t$. Recursive prediction-update cycle provides a time-varying hedge ratio.
- **GARCH(1,1)**: $\sigma_t^2 = \omega + \alpha\varepsilon_{t-1}^2 + \beta\sigma_{t-1}^2$ captures volatility clustering; used for dynamic position sizing.
- **Return Distribution**: MLE fits both Normal and Student-t. Likelihood ratio test checks if fat tails matter. VaR/CVaR computed analytically from fitted densities.
- **Bootstrap Inference**: Circular block bootstrap to test $H_0: SR = 0$, preserving the autocorrelation structure of returns.

> *Speaker*: Walk through rapidly. Emphasise that each statistical method has a clear purpose: Johansen confirms the pair is cointegrated, the OU process quantifies the mean-reversion behaviour, and the bootstrap answers "is this performance real or just luck?"

---

## Slide 3: The Pipeline [30 sec]

```
Data → Stationarity Tests → Johansen Cointegration → OU MLE
  ↓
Kalman Beta → GARCH Vol → Distribution Fit → VaR/CVaR
  ↓
Z-Score Signals → Position Sizing → Backtest Engine
  ↓
Performance Metrics → Statistical Validation → Visualisation
```

- **Asset pair**: GLD (gold ETF) / SLV (silver ETF) — or simulated cointegrated pair
- **Period**: 2019–2024 (1,500+ trading days)
- **In-sample / out-of-sample split**: Pre-2023 for estimation, post-2023 for validation
- **Fallback**: Simulated cointegrated data ensures the system runs offline

> *Speaker*: "Eleven steps, each with a printed statistical interpretation. The key design choice: all model parameters are estimated on in-sample data only. The out-of-sample period is untouched until the backtest — no look-ahead bias."

---

## Slide 4: The Trading Logic [30 sec]

1. **Spread**: $S_t = \log(P_{\text{GLD},t}) - \beta \log(P_{\text{SLV},t})$
2. **Z-score**: $z_t = (S_t - \hat{\mu}_{\text{OU}}) / \hat{\sigma}_{\text{stat}}$ — normalised by OU stationary standard deviation
3. **Entry**: $|z_t| > 2.0$ (two-standard-deviation deviation from equilibrium)
4. **Exit**: $z_t$ crosses zero (reversion confirmed)
5. **Stop-loss**: $|z_t| > 3.5$ (emergency exit)
6. **Position sizing**: Volatility-targeted with GARCH conditional vol, leverage-capped at 2×
7. **Transaction costs**: 5 bps round-trip subtracted on position changes

> *Speaker*: "The z-score uses the OU model's parameters — not a rolling window. This is structurally correct because the OU stationary standard deviation is the right normalisation for a mean-reverting process."

---

## Slide 5: Results [45 sec]

*(Data: simulated cointegrated pair, entry $z = 2.0$, 5 bps costs, 6 years)*

| Metric | Value |
|---|---|
| Sharpe Ratio (annualised) | **1.28** |
| Max Drawdown | **−1.67%** |
| Hit Rate | **100%** (9 trades) |
| Profit Factor | ∞ (no losing trades in simulated data) |
| OU Half-Life | 16.4 trading days |
| Bootstrap Sharpe p-value | $p < 0.001$ (reject $H_0: SR = 0$) |
| Bootstrap 95% CI for SR | [0.037, 0.122] |
| Residual Diagnostics | Ljung-Box: significant at higher lags (expected). Jarque-Bera: non-normal ($p < 0.001$). ARCH-LM: heteroskedasticity confirmed ($p < 0.001$) |
| Preferred Distribution | Student-$t$ (AIC −9897 vs Normal −9889, LR $p = 0.0016$) |

> The simulated data gives a 100% hit rate because the OU spread is perfectly mean-reverting by construction. On real market data, expect 45–65% hit rates and non-trivial drawdowns. The bootstrap Sharpe test remains the most reliable gauge of strategy quality.

> *Speaker*: "Note that 100% hit rate is from idealised simulated data — I'm not claiming this performance in live markets. The bootstrap Sharpe test is what matters statistically: it says the strategy's returns are significantly distinguishable from noise, with $p < 0.001$."

---

## Slide 6: Mapping to MSc Programme [25 sec]

| MSc Component | What We Do | Code Reference |
|---|---|---|
| **Probability & Math Stats** | OU process stochastic calculus, MLE derivation, Student-t fitting, VaR from first principles | `stats_models/ou_process.py`, `stats_models/distributions.py` |
| **Quantitative Finance** | Pairs trading, cointegration, GARCH, dynamic hedging | `stats_models/cointegration.py`, `stats_models/garch_model.py`, `stats_models/kalman_filter.py` |
| **Statistical Inference** | Johansen sequential test, bootstrap Sharpe ($H_0: SR = 0$), residual diagnostics, LR tests for model selection | `stats_validation.py`, `stats_models/diagnostics.py` |
| **Professional Application** | Full backtesting framework, trade log, interactive dashboard, reproducible pipeline | `backtest/`, `dashboard/`, `run.py` |

> *Speaker*: "This table connects every piece of code directly to the programme requirements. It's not just 'using statistics' — it's demonstrating mastery of specific statistical methods covered in the curriculum."

---

## Slide 7: Code Quality [20 sec]

- **~4,100 lines** Python across **18 modules**, 5 documentation files
- Every function has type hints and docstrings describing inputs, outputs, and the statistical method used
- **Modular**: 7 independent statistical modules, clean separation from trading and visualisation
- **Fully reproducible**: Deterministic random seed, simulated fallback, no external data dependency
- **Validated**: `stats_validation.py` runs independently — bootstrap Sharpe test, EVT, runs test
- **Dashboard**: Streamlit app with real-time parameter sliders

> *Speaker*: "The code is designed to be read and understood, not just executed. Every statistical test prints its null hypothesis and plain-language interpretation."

---

## Slide 8: Limitations & Further Work [20 sec]

- **Survivorship bias**: GLD and SLV survived; what about delisted ETFs?
- **Transaction costs simplified**: No market impact, no short-borrow fees
- **No regime detection**: Markov-switching models could improve during structural breaks
- **Linear cointegration only**: Copulas for non-linear dependence beyond linear cointegration
- **Extensions**: Bayesian OU estimation via MCMC, particle filter for online learning, multi-asset stat-arb

> *Speaker*: "Every limitation is a natural next research step. The project is a foundation, not an end-point."

---

## Slide 9: Thank You [15 sec]

> Questions?
>
> **`run.py`** — one command to reproduce everything
>
> **`results/`** — auto-generated equity curves, trade logs, and interactive charts

> *Speaker*: "The entire pipeline runs in under 60 seconds. If you clone the repo and run `python run.py`, you'll reproduce every number on these slides. I'm happy to walk through any part of the code or the statistical methods in more detail."
