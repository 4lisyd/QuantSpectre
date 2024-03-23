# Mathematical & Statistical Foundations

This document presents the theoretical backbone of QuantSpectre. Each section derives the key formulas used in the code, from first principles.

## Table of Contents

1. [Cointegration](#1-cointegration-engle--granger-1987-johansen-1988)
   - [Definition](#11-definition)
   - [Johansen's VECM Framework](#12-johansens-vecm-framework)
   - [KPSS Test](#13-kwiatkowski-phillips-schmidt-shin-kpss-test)
2. [Ornstein-Uhlenbeck Process](#2-ornstein-uhlenbeck-process)
   - [SDE Definition](#21-sde-definition)
   - [Exact Discrete-Time Transition](#22-exact-discrete-time-transition)
   - [Maximum Likelihood Estimation](#23-maximum-likelihood-estimation)
   - [Half-Life of Mean Reversion](#24-half-life-of-mean-reversion)
   - [Stationary Distribution](#25-stationary-distribution)
3. [Kalman Filter for Dynamic Hedge Ratio](#3-kalman-filter-for-dynamic-hedge-ratio)
4. [GARCH(1,1) Volatility Model](#4-garch11-volatility-model)
5. [Return Distribution & Risk Metrics](#5-return-distribution--risk-metrics)
6. [Bootstrap Inference for Sharpe Ratio](#6-bootstrap-inference-for-sharpe-ratio)
7. [Diagnostic Tests](#7-diagnostic-tests)
8. [Extreme Value Theory & Additional Metrics](#8-extreme-value-theory-peaks-over-threshold)
9. [References](#references)

---

## 1. Cointegration (Engle & Granger, 1987; Johansen, 1988)

### 1.1 Definition

Two (or more) I(1) time series $X_t$ and $Y_t$ are **cointegrated** if there exists a vector $\beta$ such that the linear combination

$$Z_t = Y_t - \beta X_t$$

is stationary, i.e. I(0). The vector $\beta$ is called the **cointegrating vector** (or hedge ratio, in trading parlance).

This is remarkable: two non-stationary series wander without bound, yet their difference is tied to a long-run equilibrium. In trading, deviation from equilibrium creates a trade opportunity; reversion delivers the profit.

### 1.2 Johansen's VECM Framework

The starting point is a $k$-dimensional VAR(p):

$$X_t = \Phi_1 X_{t-1} + \cdots + \Phi_p X_{t-p} + \varepsilon_t$$

Reparameterised as a Vector Error Correction Model (VECM):

$$\Delta X_t = \Pi X_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta X_{t-i} + \varepsilon_t$$

where $\Pi = \Phi_1 + \cdots + \Phi_p - I$ is the **impact matrix**.

If the series are cointegrated of rank $r < k$, then $\Pi = \alpha \beta'$ where:
- $\beta$ ($k \times r$) contains the $r$ cointegrating vectors.
- $\alpha$ ($k \times r$) contains the adjustment coefficients (speed of error correction).

**Johansen's Trace Test**:

$$H_0: \mathrm{rank}(\Pi) \leq r \quad \text{vs} \quad H_1: \mathrm{rank}(\Pi) > r$$

Trace statistic:

$$\lambda_{\text{trace}}(r) = -T \sum_{i=r+1}^{k} \ln(1 - \hat{\lambda}_i)$$

where $\hat{\lambda}_i$ are the estimated eigenvalues from the reduced-rank regression.

**Johansen's Maximum Eigenvalue Test**:

$$H_0: \mathrm{rank}(\Pi) = r \quad \text{vs} \quad H_1: \mathrm{rank}(\Pi) = r + 1$$

$$\lambda_{\max}(r) = -T \ln(1 - \hat{\lambda}_{r+1})$$

For our two-asset system ($k = 2$), we test $r = 0$ (no cointegration) vs $r \geq 1$ (cointegrated). A rejection implies a stationary spread exists.

### 1.3 Kwiatkowski-Phillips-Schmidt-Shin (KPSS) Test

The KPSS test complements the ADF by **inverting** the null hypothesis:

$$H_0: \text{The series is stationary around a deterministic trend (level or trend-stationary)}$$
$$H_1: \text{The series has a unit root (non-stationary)}$$

The test is based on the model $y_t = \delta t + r_t + \varepsilon_t$ where $r_t = r_{t-1} + u_t$ is a random walk and $u_t \sim \text{iid}(0, \sigma_u^2)$. The KPSS LM statistic tests $H_0: \sigma_u^2 = 0$:

$$\text{KPSS} = T^{-2} \sum_{t=1}^{T} \frac{S_t^2}{s^2(l)}$$

where $S_t = \sum_{i=1}^{t} \hat{\varepsilon}_i$ is the cumulative sum of OLS residuals from regressing $y_t$ on an intercept (or a trend), and $s^2(l)$ is a Newey-West long-run variance estimator with bandwidth $l$.

**Joint interpretation with ADF** (the code implements `joint_stationarity_test()`):

| ADF rejects $H_0$ | KPSS rejects $H_0$ | Conclusion |
|---|---|---|
| Yes | No | **Strong evidence of stationarity** |
| No | Yes | **Strong evidence of non-stationarity** (unit root) |
| Yes | Yes | Inconclusive — possible trend-stationary or low power |
| No | No | Inconclusive — possible near-unit-root or short sample |

The combination of both tests provides stronger evidence than either alone: ADF tells us whether a unit root can be confidently rejected, and KPSS independently checks whether stationarity can be confidently rejected.

---

## 2. Ornstein-Uhlenbeck Process

### 2.1 SDE Definition

The OU process is the continuous-time analogue of the AR(1) process:

$$dX_t = \theta(\mu - X_t)dt + \sigma dW_t$$

where:
- $\theta > 0$: speed of mean reversion
- $\mu$: long-run (unconditional) mean
- $\sigma > 0$: instantaneous volatility
- $W_t$: standard Brownian motion

### 2.2 Exact Discrete-Time Transition

The solution to the SDE is:

$$X_{t+\Delta} = \mu + (X_t - \mu)e^{-\theta\Delta} + \sigma \int_t^{t+\Delta} e^{-\theta(t+\Delta - s)} dW_s$$

The stochastic integral is normally distributed with mean 0 and variance $\frac{\sigma^2}{2\theta}(1 - e^{-2\theta\Delta})$. Therefore:

$$X_{t+\Delta} \mid X_t \sim \mathcal{N}\left(\mu + (X_t - \mu)e^{-\theta\Delta},\; \frac{\sigma^2}{2\theta}(1 - e^{-2\theta\Delta})\right)$$

This is an **exact** discretisation — not an Euler approximation. It holds for any $\Delta$.

### 2.3 Maximum Likelihood Estimation

Given observations $X_0, X_1, \ldots, X_n$ at times $t_0, t_1, \ldots, t_n$ with $\Delta = t_i - t_{i-1}$, the conditional log-likelihood is:

$$\ell(\theta, \mu, \sigma) = \sum_{i=1}^{n} \log f(X_i \mid X_{i-1}; \theta, \mu, \sigma)$$

$$= -\frac{n}{2}\log(2\pi V) - \frac{1}{2V} \sum_{i=1}^{n} \left(X_i - \mu - (X_{i-1} - \mu)e^{-\theta\Delta}\right)^2$$

where $V = \frac{\sigma^2}{2\theta}(1 - e^{-2\theta\Delta})$.

The MLE $(\hat{\theta}, \hat{\mu}, \hat{\sigma})$ is obtained by numerically minimising $-\ell$ using L-BFGS-B with positivity constraints on $\theta$ and $\sigma$.

### 2.4 Half-Life of Mean Reversion

The half-life is the expected time for a deviation from the mean to be halved:

$$E[X_{t+h} \mid X_t] - \mu = (X_t - \mu)e^{-\theta h}$$

Setting $(X_t - \mu)e^{-\theta h} = \frac{1}{2}(X_t - \mu)$:

$$t_{1/2} = \frac{\ln 2}{\theta}$$

Interpretation: after $\approx 42$ trading days (if $\theta = 0.0165$), the expected deviation from equilibrium is halved. This directly informs trade horizon and stop-loss placement.

### 2.5 Stationary Distribution

As $t \to \infty$, the OU process converges to its stationary distribution:

$$X_{\infty} \sim \mathcal{N}\left(\mu,\; \frac{\sigma^2}{2\theta}\right)$$

The stationary standard deviation $\sigma_{\text{stat}} = \sigma / \sqrt{2\theta}$ is used to normalise the z-score, making the trading signal structurally meaningful rather than arbitrary.

---

## 3. Kalman Filter for Dynamic Hedge Ratio

### 3.1 State-Space Model

We model the hedge ratio $\beta_t$ as a random walk:

**State equation:**
$$\beta_t = \beta_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q)$$

**Observation equation:**
$$Y_t = \beta_t X_t + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, R)$$

where $Y_t$ and $X_t$ are the log prices of the two assets. The state $\beta_t$ is latent; we observe the pair $(Y_t, X_t)$.

### 3.2 Kalman Recursion

**Prediction step** (before observing $Y_t, X_t$):

$$\hat{\beta}_{t|t-1} = \hat{\beta}_{t-1|t-1}$$
$$P_{t|t-1} = P_{t-1|t-1} + Q$$

**Innovation** (prediction error):

$$\nu_t = Y_t - X_t \hat{\beta}_{t|t-1}$$

**Innovation variance:**

$$S_t = X_t^2 P_{t|t-1} + R$$

**Kalman gain:**

$$K_t = P_{t|t-1} X_t / S_t$$

**Update step** (after observing $Y_t, X_t$):

$$\hat{\beta}_{t|t} = \hat{\beta}_{t|t-1} + K_t \nu_t$$
$$P_{t|t} = (1 - K_t X_t) P_{t|t-1}$$

### 3.3 RTS Smoother

For a retrospective (all-data) estimate, the Rauch-Tung-Striebel smoother runs backward:

$$L_t = P_{t|t} / P_{t+1|t}$$
$$\hat{\beta}_{t|n} = \hat{\beta}_{t|t} + L_t (\hat{\beta}_{t+1|n} - \hat{\beta}_{t+1|t})$$
$$P_{t|n} = P_{t|t} + L_t^2 (P_{t+1|n} - P_{t+1|t})$$

### 3.4 Why a Dynamic Hedge Ratio?

The static Johansen/OLS hedge ratio is a **single number** for the entire sample. In reality, the relationship between two assets can drift over time due to changes in market structure, liquidity, or fundamentals. The Kalman filter provides a **time-varying** $\beta_t$, adapting to structural changes.

However, for trading, the dynamic hedge ratio introduces path-dependency in position sizing and may overfit short-term noise. We offer both static and dynamic beta for comparison.

---

## 4. GARCH(1,1) Volatility Model

### 4.1 Specification (Bollerslev, 1986)

$$\begin{aligned}
r_t &= \mu + \varepsilon_t, \quad \varepsilon_t = \sigma_t z_t, \quad z_t \sim \mathcal{N}(0, 1) \\
\sigma_t^2 &= \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2
\end{aligned}$$

where $\omega > 0$, $\alpha \geq 0$, $\beta \geq 0$, and for covariance stationarity, $\alpha + \beta < 1$.

### 4.2 Interpretation

- $\omega$: baseline (unconditional) variance component
- $\alpha$: reaction to yesterday's shock — how much of $\varepsilon_{t-1}^2$ feeds into today's variance
- $\beta$: persistence — how much of yesterday's variance carries forward
- $\alpha + \beta$: overall persistence; close to 1 implies volatility clustering

### 4.3 Unconditional (Long-Run) Variance

Taking expectations of both sides:

$$E[\sigma_t^2] = \omega + \alpha E[\varepsilon_{t-1}^2] + \beta E[\sigma_{t-1}^2]$$

Since $E[\varepsilon_t^2] = E[\sigma_t^2]$ under stationarity:

$$E[\sigma^2] = \frac{\omega}{1 - \alpha - \beta}$$

This is the **long-run variance** — the level to which volatility reverts.

### 4.4 Application in the Strategy

The GARCH conditional volatility replaces a static (sample) volatility estimate for:
1. **Dynamic position sizing**: when volatility spikes, reduce position; when calm, increase.
2. **Dynamic thresholding**: widen entry/exit bands during high-volatility regimes.

---

## 5. Return Distribution & Risk Metrics

### 5.1 Why Not Assume Normality?

Financial returns exhibit **leptokurtosis** (fat tails) and often **negative skewness**. The Student-t distribution, with degrees of freedom $\nu$, captures fat tails:

$$f(x \mid \nu, \mu, \sigma) = \frac{\Gamma(\frac{\nu+1}{2})}{\Gamma(\frac{\nu}{2})\sqrt{\nu\pi}\sigma} \left(1 + \frac{1}{\nu}\left(\frac{x-\mu}{\sigma}\right)^2\right)^{-\frac{\nu+1}{2}}$$

As $\nu \to \infty$, this converges to the normal distribution.

### 5.2 Maximum Likelihood Fitting

For both Normal and Student-t, we maximise the log-likelihood:

$$\ell(\theta) = \sum_{i=1}^{n} \log f(r_i \mid \theta)$$

Model selection via AIC (Akaike): $\text{AIC} = 2k - 2\ell(\hat{\theta})$, where $k$ is the number of parameters.

Likelihood ratio test for nested models:

$$LR = 2(\ell_{\text{alternative}} - \ell_{\text{null}}) \sim \chi^2_{df}$$

$H_0$: Normal is adequate. $H_1$: Student-t provides a better fit. $df = 1$ (one extra parameter, $\nu$).

### 5.3 Value at Risk (VaR)

**Normal VaR** at confidence level $1 - \alpha$:

$$\text{VaR}_{\alpha} = \mu + \sigma \Phi^{-1}(\alpha)$$

where $\Phi^{-1}(\alpha)$ is the $\alpha$-quantile of the standard normal (e.g., $-1.645$ for $\alpha = 0.05$).

**Student-t VaR**:

$$\text{VaR}_{\alpha} = \mu + \sigma \cdot t_{\nu}^{-1}(\alpha)$$

where $t_{\nu}^{-1}(\alpha)$ is the $\alpha$-quantile of the $t$-distribution with $\nu$ degrees of freedom.

### 5.4 Conditional Value at Risk (CVaR / Expected Shortfall)

CVaR is the expected loss *given* that the loss exceeds VaR:

$$\text{CVaR}_{\alpha} = E[-r \mid -r > \text{VaR}_{\alpha}]$$

**Normal CVaR**:

$$\text{CVaR}_{\alpha} = \mu + \sigma \cdot \frac{\phi(\Phi^{-1}(\alpha))}{1 - \alpha}$$

where $\phi$ is the standard normal density.

**Student-t CVaR** (for $\nu > 1$):

Let $q = t_{\nu}^{-1}(\alpha)$. Then:

$$\text{CVaR}_{\alpha} = \mu + \sigma \cdot \frac{t_{\nu}(q)}{1 - \alpha} \cdot \frac{\nu + q^2}{\nu - 1}$$

where $t_{\nu}(\cdot)$ is the density of the $t$-distribution.

---

## 6. Bootstrap Inference for Sharpe Ratio

### 6.1 Motivation

The Sharpe ratio $\widehat{SR} = \frac{\bar{r}}{\hat{\sigma}}\sqrt{252}$ is a point estimate. Its sampling distribution is complex (autocorrelated returns, non-normality, ratio estimator bias). Asymptotic normality may be unreliable.

### 6.2 Circular Block Bootstrap (Politis & Romano, 1992)

1. Partition the return series into blocks of length $L$ (e.g., 10 days).
2. Resample blocks with replacement from the original series.
3. For each bootstrap replicate, compute $SR^*_b$.
4. After $B$ replicates (e.g., 2,000), we have an empirical distribution of $\widehat{SR}$.

**Why blocks?** Financial returns exhibit serial dependence (volatility clustering, microstructure noise). The block bootstrap preserves within-block autocorrelation structure.

**Why circular?** The circular block bootstrap wraps around the end of the series, eliminating boundary bias.

### 6.3 Hypothesis Test

$$H_0: SR = 0 \quad \text{vs} \quad H_1: SR \neq 0$$

Compute the centred bootstrap distribution: $SR^*_{b,\text{centred}} = SR^*_b - \overline{SR^*}$.

The two-sided p-value is:

$$p = \frac{1}{B} \sum_{b=1}^{B} \mathbb{1}\left(|SR^*_{b,\text{centred}}| \geq |\widehat{SR}|\right)$$

If $p < 0.05$, we reject the hypothesis that the strategy has no risk-adjusted edge.

### 6.4 Confidence Interval

The $(1-\alpha)\times100\%$ percentile confidence interval:

$$CI = \left[SR^*_{(\alpha/2)},\; SR^*_{(1-\alpha/2)}\right]$$

where $SR^*_{(q)}$ denotes the $q$-th empirical quantile of the bootstrap distribution.

---

## 7. Diagnostic Tests

### 7.1 Ljung-Box Test

$$H_0: \rho_1 = \rho_2 = \cdots = \rho_m = 0 \quad \text{(no autocorrelation up to lag } m)$$

Test statistic:

$$Q(m) = n(n+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{n-k} \sim \chi^2_m$$

where $\hat{\rho}_k$ is the sample autocorrelation at lag $k$. Rejection suggests model misspecification (unmodeled autocorrelation).

### 7.2 Jarque-Bera Test

$$H_0: \text{Data are normally distributed}$$

$$JB = \frac{n}{6}\left(S^2 + \frac{1}{4}(K-3)^2\right) \sim \chi^2_2$$

where $S$ is sample skewness and $K$ is sample kurtosis.

### 7.3 Engle's ARCH-LM Test

$$H_0: \text{No ARCH effects (homoskedasticity)}$$

Regress squared residuals on $m$ lags:

$$\varepsilon_t^2 = \alpha_0 + \alpha_1 \varepsilon_{t-1}^2 + \cdots + \alpha_m \varepsilon_{t-m}^2 + u_t$$

$LM = n \cdot R^2 \sim \chi^2_m$. Rejection indicates conditional heteroskedasticity — sign that GARCH modelling is warranted.

---

## 8. Extreme Value Theory (Peaks-Over-Threshold)

For modelling tail risk beyond what parametric distributions can capture:

### 8.1 Generalised Pareto Distribution (GPD)

For exceedances $Y = X - u$ above a high threshold $u$:

$$G(y; \xi, \sigma) = 1 - \left(1 + \frac{\xi y}{\sigma}\right)^{-1/\xi}, \quad y \geq 0$$

where $\xi$ is the shape (tail) parameter:
- $\xi > 0$: heavy-tailed (Fréchet domain) — financial returns
- $\xi = 0$: exponential tail (Gumbel domain)
- $\xi < 0$: bounded tail (Weibull domain)

### 8.2 Extreme VaR

$$\text{VaR}_q = u + \frac{\sigma}{\xi}\left[\left(\frac{1-q}{\zeta_u}\right)^{-\xi} - 1\right]$$

where $\zeta_u = P(X > u)$ is the empirical exceedance probability. This gives VaR at extreme confidence levels (99.5%, 99.9%) where empirical quantiles are unreliable.

### 8.3 Wald-Wolfowitz Runs Test

The runs test checks whether the sequence of positive and negative returns is random:

$$H_0: \text{The sequence of signs } (+/-) \text{ is random (i.i.d.)}$$
$$H_1: \text{The sequence is not random (clustering or mean reversion)}$$

Given $n_+$ positive returns, $n_-$ negative returns, and $n = n_+ + n_-$, the expected number of runs under randomness is:

$$E[R] = 1 + \frac{2n_+ n_-}{n}$$

with variance:

$$\text{Var}[R] = \frac{2n_+ n_- (2n_+ n_- - n)}{n^2 (n - 1)}$$

The test statistic $Z = (R - E[R]) / \sqrt{\text{Var}[R]}$ is approximately standard normal. Rejection indicates non-random clustering of winning/losing days — a warning sign for a strategy whose P&L should be driven by genuine edge, not by streaks of luck.

### 8.4 Sortino and Calmar Ratios

Beyond the Sharpe ratio, the code computes two additional risk-adjusted measures:

**Sortino Ratio** (downside-only volatility):

$$\text{Sortino} = \frac{\bar{r} - r_f}{\sigma_{\text{down}}} \sqrt{252}, \quad \sigma_{\text{down}} = \sqrt{\frac{1}{n}\sum_{r_i < 0} r_i^2}$$

Unlike the Sharpe ratio which penalises all volatility, the Sortino ratio only penalises negative deviations — appropriate for an investor who does not consider upside surprises as "risk."

**Calmar Ratio** (maximum drawdown):

$$\text{Calmar} = \frac{r_{\text{annual}}}{\lvert\text{MaxDD}\rvert}$$

where $\text{MaxDD} = \min_t \left(\frac{V_t - \max_{s \leq t} V_s}{\max_{s \leq t} V_s}\right)$ is the maximum peak-to-trough decline. The Calmar ratio measures return per unit of worst-case loss — a direct gauge of how much pain the strategy inflicts on its user.

---

## References

1. Engle, R. F. & Granger, C. W. J. (1987). *Co-integration and Error Correction: Representation, Estimation, and Testing*. Econometrica, 55(2), 251-276.
2. Johansen, S. (1988). *Statistical Analysis of Cointegration Vectors*. Journal of Economic Dynamics and Control, 12(2-3), 231-254.
3. Bollerslev, T. (1986). *Generalized Autoregressive Conditional Heteroskedasticity*. Journal of Econometrics, 31(3), 307-327.
4. Politis, D. N. & Romano, J. P. (1992). *A Circular Block-Resampling Procedure for Stationary Data*. Exploring the Limits of Bootstrap, 263-270.
5. Ljung, G. M. & Box, G. E. P. (1978). *On a Measure of Lack of Fit in Time Series Models*. Biometrika, 65(2), 297–303.
6. Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). *Testing the Null Hypothesis of Stationarity Against the Alternative of a Unit Root*. Journal of Econometrics, 54(1–3), 159–178.
7. Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
8. Tsay, R. S. (2010). *Analysis of Financial Time Series*, 3rd Edition. Wiley.
9. Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University Press.
10. Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). *Modelling Extremal Events*. Springer.
