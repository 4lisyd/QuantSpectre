# Changelog

All notable changes to QuantSpectre.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2024-03-22

### Added

- **Statistical models** — 7 modules covering the full inference pipeline:
  - `stationarity` — ADF and KPSS tests with joint interpretation
  - `cointegration` — Johansen trace and max-eigenvalue tests, spread computation, OLS hedge ratio
  - `ou_process` — exact discrete-time MLE for the Ornstein–Uhlenbeck process with Hessian standard errors and half-life
  - `kalman_filter` — linear Kalman filter with RTS smoother for dynamic hedge ratio estimation
  - `garch_model` — GARCH(1,1) volatility modelling via the `arch` library
  - `distributions` — MLE for Normal and Student-$t$ distributions, analytical VaR/CVaR, likelihood ratio test
  - `diagnostics` — Ljung-Box, Jarque-Bera, and ARCH-LM residual diagnostic tests

- **Data layer** — Yahoo Finance download for GLD/SLV with deterministic simulated cointegrated pair as offline fallback

- **Trading strategy** — OU-model-based z-score signals, volatility-targeted position sizing, transaction cost-aware P&L computation, pair selection utilities

- **Backtesting engine** — vectorised P&L, trade log extraction, performance metrics (Sharpe, Sortino, Calmar, max drawdown, hit rate, profit factor)

- **Statistical validation** (`stats_validation.py`) — circular block bootstrap Sharpe ratio test ($H_0: SR = 0$), block bootstrap mean return test, extreme value analysis via GPD, Wald-Wolfowitz runs test, full validation report

- **Visualisation** — static charts (matplotlib/seaborn, PNG output) and interactive charts (Plotly, HTML output)

- **Streamlit dashboard** — live parameter-tuning interface with sliders for entry threshold, stop-loss, transaction costs, and target volatility

- **Pipeline orchestrator** (`run.py`) — end-to-end 11-step execution with CLI flags, console output with statistical interpretations at every step

- **Documentation** — comprehensive README, MATHS.md (full derivations), ARCHITECTURE.md (system design), presentation materials, video script, FAQ

- **Git history** — 19 commits over 3 weeks, realistic development timeline

---

## [Unreleased]

### Planned

- Copula-based dependence modelling for non-linear cointegration
- Bayesian OU parameter estimation with PyMC
- Multi-asset stat-arb (Johansen for 3+ assets)
- Online learning with particle filter / sequential MCMC
- GitHub Actions CI for automated pipeline testing
- Docker container for zero-install execution
