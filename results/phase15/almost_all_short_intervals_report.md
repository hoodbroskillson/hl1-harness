# Phase 15 Track D1: Primes in Almost-All Short Intervals $[x, x + x^\theta]$

## 1. Exact Rational Zero-Density $\to$ Almost-All Bridge (`zero_density_antedb.py`)

From $N(\sigma, T) \ll T^{A(\sigma)(1-\sigma)+o(1)}$ with $T = X^{1-\theta}$, Parseval's identity yields
the asymptotic formula $\psi(x + x^\theta) - \psi(x) = x^\theta(1 + o(1))$ for almost all $x \in [X, 2X]$
whenever $A_{\max}(1 - \theta) < 2$, i.e. $\theta > \theta_{\mathrm{aa}} = 1 - 2/A_{\max} = 2\theta_{\mathrm{ZD}} - 1$.

| Envelope | $A_{\max}$ | Peak $\sigma^*$ | $\theta_{\mathrm{ZD}}$ (all intervals) | $\theta_{\mathrm{aa}}$ (almost-all) | Conditional |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ingham+Huxley` | `12/5` (2.400000) | `3/4` | `7/12` (0.583333) | **`1/6`** (0.166667) | `False` |
| `Ingham+Guth_Maynard+Huxley` | `30/13` (2.307692) | `7/10` | `17/30` (0.566667) | **`2/15`** (0.133333) | `False` |
| `Modern_Unconditional` | `30/13` (2.307692) | `7/10` | `17/30` (0.566667) | **`2/15`** (0.133333) | `False` |
| `Density_Hypothesis` | `2` (2.000000) | `1/2` | `1/2` (0.500000) | **`0`** (0.000000) | `True` |

- **Exact Guth–Maynard (2024) improvement over Huxley (1972)**: $\theta_{\mathrm{aa}}$ drops from `1/6` (0.166667) to **`2/15`** (0.133333), an exact rational gain of **`-1/30`** (-0.033333).

## 2. Z3-Certified Regime Thresholds & Exceptional-Set Measure Classes

| Regime | Result Type | Reference $\theta^*$ | Z3 Optimal $\theta^*$ | Exact Match | Exceptional-Set Measure Bound |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Huxley_1972` | `asymptotic_zd` | `1/6` (0.166667) | `1/6` | `True` | O_B(X (log X)^{-B}) [VK: X exp(-c (log X)^{1/3} (log log X)^{-1/3})] |
| `Guth_Maynard_2024` | `asymptotic_zd` | `2/15` (0.133333) | `2/15` | `True` | O_B(X (log X)^{-B}) [VK: X exp(-c (log X)^{1/3} (log log X)^{-1/3})] |
| `Watt_1995` | `lower_bound_harman` | `1/14` (0.071429) | `1/14` | `True` | O_B(X (log X)^{-B}) (mean-square bilinear variance + Chebyshev) |
| `Jia_1996` | `lower_bound_harman` | `1/20` (0.050000) | `1/20` | `True` | O_B(X (log X)^{-B}) (iterated Harman Buchstab sieve + Chebyshev) |
| `Matomaki_Radziwill_Tao` | `multiplicative_bilinear_mr` | `0` (0.000000) | `0` | `True` | o(X) for any H(X) -> infinity (bounded multiplicative / P_2 / MR Type II; parity barrier blocks primes) |
| `Density_Hypothesis` | `asymptotic_zd` | `0` (0.000000) | `0` | `True` | O_B(X (log X)^{-B}) for any theta > 0 (conditional on DH) |

## 3. Z3 & Outward-Rounded `mpmath.iv` $L^2$ Variance Saving Comparison ($\sigma_0 = 7/10$)

For zeros with $\mathrm{Re}(\rho) \le \sigma_0 = 7/10$, the $L^2$ mean-square saving is
$\kappa(\theta, \sigma_0) = (2 - A_{\max}(1-\theta))(1-\sigma_0)$ and the truncated Chebyshev
exceptional-set exponent is $\mu = 1 - \kappa$. Unconditionally near $\sigma = 1$, Vinogradov–Korobov
gives $|E(X; \theta)| \ll X \exp(-c (\log X)^{1/3} (\log\log X)^{-1/3}) \ll_B X (\log X)^{-B}$.

| Envelope | $\theta$ | Above $\theta_{\mathrm{aa}}$ | Uniform $\kappa$ | Sharp Seg $\kappa$ | Truncated $\mu = 1 - \kappa$ | `mpmath.iv` $\kappa$ Enclosure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ingham+Huxley` | `2/15` (0.1333) | `False` | `0` (0.000000) | `0` (0.000000) | `1` (1.000000) | `[0.00000000, 0.00000000]` |
| `Ingham+Huxley` | `1/6` (0.1667) | `False` | `0` (0.000000) | `3/130` (0.023077) | `1` (1.000000) | `[0.00000000, 0.00000000]` |
| `Ingham+Huxley` | `1/5` (0.2000) | `True` | `3/125` (0.024000) | `3/65` (0.046154) | `122/125` (0.976000) | `[0.02400000, 0.02400000]` |
| `Ingham+Guth_Maynard+Huxley` | `2/15` (0.1333) | `False` | `0` (0.000000) | `0` (0.000000) | `1` (1.000000) | `[0.00000000, 0.00000000]` |
| `Ingham+Guth_Maynard+Huxley` | `1/6` (0.1667) | `True` | `3/130` (0.023077) | `3/130` (0.023077) | `127/130` (0.976923) | `[0.02307692, 0.02307692]` |
| `Ingham+Guth_Maynard+Huxley` | `1/5` (0.2000) | `True` | `3/65` (0.046154) | `3/65` (0.046154) | `62/65` (0.953846) | `[0.04615385, 0.04615385]` |
| `Density_Hypothesis` | `2/15` (0.1333) | `True` | `2/25` (0.080000) | `2/25` (0.080000) | `23/25` (0.920000) | `[0.08000000, 0.08000000]` |
| `Density_Hypothesis` | `1/6` (0.1667) | `True` | `1/10` (0.100000) | `1/10` (0.100000) | `9/10` (0.900000) | `[0.10000000, 0.10000000]` |

## 4. Z3 Claim Audits (Feasibility, UNSAT Cores & Measure Certification)

| Regime | Claimed $\theta$ | Feasible | Z3 $\kappa$ | Z3 $\mu = 1 - \kappa$ | `iv` Verified | UNSAT Core / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Huxley_1972` | `2/15` | `False` | `—` | `—` | `False` | [axiom] A_max == 12/5; [axiom] A_max * (1 - theta) <= 2; [claim] theta == 2/15 |
| `Huxley_1972` | `1/6` | `True` | `0` | `1` | `True` | SAT (certified) |
| `Huxley_1972` | `1/5` | `True` | `3/125` | `122/125` | `True` | SAT (certified) |
| `Guth_Maynard_2024` | `1/10` | `False` | `—` | `—` | `False` | [axiom] A_max * (1 - theta) <= 2; [claim] theta == 1/10; [axiom] A_max == 30/13 |
| `Guth_Maynard_2024` | `2/15` | `True` | `0` | `1` | `True` | SAT (certified) |
| `Guth_Maynard_2024` | `1/6` | `True` | `3/130` | `127/130` | `True` | SAT (certified) |
| `Guth_Maynard_2024` | `1/5` | `True` | `3/65` | `62/65` | `True` | SAT (certified) |
| `Watt_1995` | `1/20` | `False` | `—` | `—` | `False` | [axiom] theta >= 1/14; [claim] theta == 1/20 |
| `Watt_1995` | `1/14` | `True` | `—` | `—` | `True` | SAT (certified) |
| `Jia_1996` | `1/30` | `False` | `—` | `—` | `False` | [axiom] theta >= 1/20; [claim] theta == 1/30 |
| `Jia_1996` | `1/20` | `True` | `—` | `—` | `True` | SAT (certified) |
| `Matomaki_Radziwill_Tao` | `1/100` | `True` | `—` | `—` | `True` | SAT (certified) |
| `Density_Hypothesis` | `1/20` | `True` | `3/100` | `97/100` | `True` | SAT (certified) |

## 5. Harman Almost-All Buchstab Sieve & Matomäki–Radziwiłł Bilinear Variance

### 5.1 Parity-Honest Harman Buchstab Density Audits

| Regime | $\theta$ | Type I Max | Type II Window | 1D Loss | 2D Role-Rev Gain | Net Density | Primes Detected |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `Huxley_1972` | `1/5` | `1/4` | $[1/4, 3/4]$ | 0.000000 | +0.000000 | **+1.000000** | `True` |
| `Guth_Maynard_2024` | `1/6` | `1/4` | $[1/4, 3/4]$ | 0.000000 | +0.000000 | **+1.000000** | `True` |
| `Watt_1995` | `1/14` | `3/20` | $[11/50, 39/50]$ | 1.190867 | +0.214084 | **+0.023217** | `True` |
| `Watt_1995` | `1/20` | `9/70` | $[169/700, 531/700]$ | 2.041100 | +0.576830 | **-0.464271** | `False` |
| `Jia_1996` | `1/20` | `3/20` | $[11/50, 39/50]$ | 1.190867 | +0.214084 | **+0.023217** | `True` |
| `Jia_1996` | `1/30` | `2/15` | $[71/300, 229/300]$ | 1.838319 | +0.478299 | **-0.360020** | `False` |

### 5.2 Matomäki–Radziwiłł (2016) Type II Mean-Square Bilinear Window Samples

| $\theta$ | Factor $\alpha$ | Short Exp $\min(\alpha, 1-\alpha)$ | Dual Freq $1-\theta$ | MV Excess | MR-Admissible |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1/20` | `1/25` | `1/25` | `19/20` | `0` | `True` |
| `1/20` | `1/10` | `1/10` | `19/20` | `1/20` | `False` |
| `2/15` | `1/10` | `1/10` | `13/15` | `0` | `True` |
| `2/15` | `1/4` | `1/4` | `13/15` | `7/60` | `False` |
| `1/6` | `1/8` | `1/8` | `5/6` | `0` | `True` |
| `1/6` | `9/10` | `1/10` | `5/6` | `0` | `True` |

## 6. Empirical Prime-Variance & MR Liouville-Variance Cross-Checks ($X = 100,000$)

Sliding-window averages over all $x \in [X, 2X)$ comparing empirical von Mangoldt variance
$V_\psi(X, H) = \frac{1}{X} \sum_{x=X}^{2X-1} (\psi(x+H) - \psi(x) - H)^2$ against Goldston–Montgomery
$H \log(1.5X/H)$, Chebyshev's bound at $\delta = 0.5$, and Matomäki–Radziwiłł Liouville variance $V_\lambda(X, H)$:

| $H$ | $\theta_{\mathrm{eff}}$ | $V_\psi(X, H)$ | $\mathrm{RelVar}_\psi$ | $V_\psi / V_{\mathrm{GM}}$ | $V_\psi / V_{\mathrm{Cramer}}$ | Exc Frac ($\delta=0.5$) | Chebyshev Bound | Holds | Zero-Prime Frac | MR $V_\lambda(X, H)$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 10 | 0.2000 | 82.10 | 0.82099 | 0.8538 | 0.6888 | 0.54709 | 3.28398 | `True` | 0.36384 | 0.10026 |
| 25 | 0.2796 | 181.89 | 0.29103 | 0.8363 | 0.6105 | 0.41618 | 1.16411 | `True` | 0.06932 | 0.04013 |
| 50 | 0.3398 | 323.29 | 0.12932 | 0.8076 | 0.5425 | 0.18955 | 0.51726 | `True` | 0.00380 | 0.02013 |
| 100 | 0.4000 | 568.19 | 0.05682 | 0.7769 | 0.4767 | 0.04472 | 0.22728 | `True` | 0.00000 | 0.01020 |
| 250 | 0.4796 | 1230.47 | 0.01969 | 0.7694 | 0.4130 | 0.00026 | 0.07875 | `True` | 0.00000 | 0.00413 |
| 500 | 0.5398 | 2172.95 | 0.00869 | 0.7619 | 0.3646 | 0.00000 | 0.03477 | `True` | 0.00000 | 0.00205 |
| 1000 | 0.6000 | 3569.57 | 0.00357 | 0.7124 | 0.2995 | 0.00000 | 0.01428 | `True` | 0.00000 | 0.00101 |
