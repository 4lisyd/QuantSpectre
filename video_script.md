# Video Script: Statistical Core of QuantSpectre

**Duration**: ~5 minutes
**Tone**: Academic but accessible. Aimed at a statistics faculty audience.

---

## Introduction (0:00–0:30)

[Slide 1 — Title]

"Hello, I'd like to walk you through the statistical foundations of QuantSpectre, a cointegration-based statistical arbitrage system I built as my portfolio project for the MSc in Statistics. This is not a black-box machine learning strategy — every decision is grounded in a statistical test or a parametric model with clear assumptions and interpretable outputs."

---

## Cointegration (0:30–1:15)

[Slide 2 — Price chart of GLD and SLV]

"Let's start with the data. Here are the log prices of GLD, the gold ETF, and SLV, the silver ETF, from 2019 to 2024. Both series are clearly non-stationary — an augmented Dickey-Fuller test fails to reject the unit root null hypothesis at the 5% level."

"However, consider their spread: a linear combination of the two log prices. When we apply Johansen's cointegration test, the trace statistic for r equals zero exceeds the 5% critical value, so we reject the null of no cointegration. At least one stationary linear combination exists — specifically, Z_t equals Y_t minus beta times X_t."

"This is the conceptual breakthrough of Engle and Granger: two random walks that share a common stochastic trend. The spread is mean-reverting, and mean reversion is the basis of our trading signal."

---

## OU Process (1:15–2:00)

[Slide 3 — OU process diagram]

"We model the spread as an Ornstein-Uhlenbeck process, a continuous-time mean-reverting diffusion. The SDE is dZ equals theta times mu minus Z dt plus sigma dW. Theta governs how quickly the process snaps back to its long-run mean mu."

"The key insight is that the transition density is exactly Gaussian — not an approximation. We can write down the conditional density for Z at t plus Delta given Z at t, and maximise the log-likelihood numerically. The MLE yields theta, mu, and sigma, along with standard errors from the observed Fisher information."

"From theta we compute the half-life — the expected time for a deviation to halve. This directly informs our trading horizon. A short half-life means frequent, short-duration trades. A long half-life means patience is required."

---

## Kalman Filter (2:00–2:40)

[Slide 4 — Kalman update diagram]

"The static hedge ratio from Johansen is a single number. But the relationship between gold and silver can drift — due to changes in industrial demand for silver, for instance. The Kalman filter provides a dynamic alternative."

"We treat the hedge ratio as a hidden state following a random walk. The observation equation says Y_t equals beta_t times X_t plus noise. The Kalman recursion — predict, compute gain, update — gives us a smoothed estimate of beta at every time point."

"The code implements both the forward filter and the Rauch-Tung-Striebel smoother, so we have a retrospective view of how the hedge ratio evolved over the sample."

---

## GARCH & Risk (2:40–3:20)

[Slide 5 — Volatility clustering]

"Financial returns exhibit volatility clustering — calm periods followed by turbulent ones. GARCH one-one captures this: today's conditional variance is a weighted sum of yesterday's squared shock and yesterday's variance."

"The key insight for our strategy is that we can scale position sizes inversely with GARCH conditional volatility. When the spread is volatile, we trade smaller. When it's calm, we trade larger. This is a principled alternative to fixed-size positions."

"Additionally, we fit both Normal and Student-t distributions to the strategy returns via MLE. A likelihood ratio test tells us whether the extra degree-of-freedom parameter significantly improves the fit — and it usually does, because financial returns have fat tails. We then compute Value-at-Risk and Conditional VaR analytically from both distributions."

---

## Trading Signals & Backtest (3:20–3:55)

[Slide 5 — Pipeline flow]

"So far we've been estimating models. Now we turn estimates into trades."

"The z-score of the spread is computed using the OU model parameters — not a rolling window. Specifically, $z_t$ equals the spread at time t minus the OU long-run mean, divided by the OU stationary standard deviation. When the z-score exceeds plus or minus 2.0 — two standard deviations from equilibrium — we enter a trade. We exit when z crosses zero, meaning the spread has reverted to its mean."

"We also have a stop-loss at 3.5 sigma, and we scale positions based on GARCH conditional volatility — trading smaller when volatility spikes."

"Everything is split into an in-sample period, 2019 through 2022, where all models are estimated, and an out-of-sample period, 2023 through 2024, where the strategy is tested. The hedge ratio from Johansen is fixed from in-sample and applied forward — no look-ahead bias."

"A vectorised backtest engine then computes daily P-and-L, builds the equity curve, extracts individual trades, and calculates performance metrics — Sharpe ratio, max drawdown, hit rate, profit factor. Transaction costs of 5 basis points are subtracted on every position change."

---

## Validation (3:55–4:25)

[Slide 6 — Bootstrap distribution]

"Here's where the statistical inference really shines. A point estimate of Sharpe ratio is not enough. We need to know whether it's *statistically* different from zero."

"The problem: strategy returns are autocorrelated and non-normal, so the standard t-test for the Sharpe ratio is invalid. Instead, we use the circular block bootstrap. We resample blocks of ten consecutive returns to preserve the dependence structure, compute the Sharpe ratio for each of two thousand bootstrap samples, and construct an empirical sampling distribution."

"The null hypothesis is that the true Sharpe ratio is zero. We center the bootstrap distribution and compute a two-sided p-value — the proportion of bootstrap Sharpes whose absolute value exceeds the observed Sharpe. If p is less than 0.05, we have evidence of a genuine risk-adjusted edge."

"We also run the Ljung-Box test for autocorrelation, the Jarque-Bera test for normality, and Engle's ARCH test for heteroskedasticity — a full diagnostic battery on the strategy residuals."

---

## Closing (4:25–5:00)

[Slide 7 — Mapping to MSc]

"To connect this back to the MSc programme: the OU process and distribution fitting exercise the compulsory probability and mathematical statistics foundations. Johansen cointegration, GARCH, and the Kalman filter align with the quantitative finance and econometrics specialisations. The bootstrap Sharpe test, residual diagnostics, and likelihood ratio tests are pure statistical inference. And the complete backtesting pipeline, trade log, and Streamlit dashboard demonstrate professional, applied work."

"The code is modular, fully documented with type hints and docstrings, and runs end-to-end in under two minutes. Every statistical test prints its null hypothesis and p-value interpretation — no black boxes."

"One more thing: the system also works entirely offline. If Yahoo Finance is unavailable, it falls back to a simulated cointegrated pair — deterministic, reproducible, and still exercises every statistical test in the pipeline."

"Thank you. I'm happy to take questions."

---

## Related Documentation

- [README.md](./README.md) — full project overview, MSc mapping, installation & usage
- [MATHS.md](./MATHS.md) — complete mathematical derivations (OU likelihood, Kalman recursion, bootstrap theory, etc.)
- [ARCHITECTURE.md](./ARCHITECTURE.md) — system design, data flow, and design principles
- [demo_presentation.md](./demo_presentation.md) — slide deck for a 5-minute live talk
- `results/` — auto-generated equity curves, trade logs, and interactive HTML charts from a full run
