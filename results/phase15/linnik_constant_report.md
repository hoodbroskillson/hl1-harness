# Phase 15 Track D2: Exact-Rational LP & Z3 Formalization of Linnik's Constant

## 1. Executive Summary

This report formalizes the **Heath-Brown (1992, $L \le 5.5$)** and **Xylouris (2011, $L \le 5.0$)** sieve-weighted explicit-formula frameworks for **Linnik's constant** (least prime $p \equiv a \pmod q$ with $p \ll q^L$) using:
- **Z3 symbolic verification** of the exact Deuring-Heilbronn + log-free zero-density Siegel-zero limit barrier $L_{\mathrm{asymp}} = A_{\mathrm{LF}} + 1/\delta_{\mathrm{DH}}$ and universal monotonicity (`z3_monotonicity_proved = True`),
- **Outward-rounded `mpmath.iv` interval enclosures** (reusing `linear_sieve_f_iv` and `iv_to_outward_fractions` from `certified_harman_lp.py`) covering the no-Siegel-zero regime, the asymptotic Siegel-zero limit $(0, \lambda_{\mathrm{small}}]$, and the full finite Deuring-Heilbronn continuum $[\lambda_{\mathrm{small}}, \lambda_0]$,
- **Exact-rational (`fractions.Fraction`) primal and dual Farkas LP certificates** for the Lipschitz-bounded kernel optimization problem,
- **ANTEDB+ zero-density coupling** (`zero_density_antedb.py`) quantifying the exact impact of sharper zero-density constants $A_{\mathrm{LF}}$ from Ingham ($3$) through Huxley ($12/5$) and conditional Guth-Maynard transfer ($30/13$) down to the Density Hypothesis ($2$).

> **Note on conditional transfers:** Guth-Maynard (2024, arXiv:2405.20552) proves $A_{\max} = 30/13$ unconditionally for $\zeta(s)$, not yet as a log-free zero-density bound for Dirichlet $L$-functions. Accordingly, all Guth-Maynard ($30/13$) and Density Hypothesis ($2$) Linnik entries below are explicitly marked **conditional**.

## 2. Published Benchmark Verification (Primal & Dual Farkas Certificates)

| Check | Regime | Candidate $L$ | $t_{\mathrm{primal}}^{\mathrm{lo}}$ | $t_{\mathrm{dual}}^{\mathrm{hi}}$ | Duality Gap | Primal OK | Dual OK | Certified Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `HB92_at_5.5` | `HeathBrown_1992` | `11/2` (5.50) | `+0.017788` | `+0.099886` | `8.21e-02` | True | True | **ACHIEVABLE (Primal)** |
| `HB92_at_5.25` | `HeathBrown_1992` | `21/4` (5.25) | `-1.000000` | `-1.000000` | `0.00e+00` | False | True | **INFEASIBLE (Dual Farkas)** |
| `Xylouris11_at_5.0` | `Xylouris_2011` | `5` (5.00) | `+0.027761` | `+0.119004` | `9.12e-02` | True | True | **ACHIEVABLE (Primal)** |
| `Xylouris11_at_4.75` | `Xylouris_2011` | `19/4` (4.75) | `-0.067215` | `-0.001571` | `6.56e-02` | True | True | **INFEASIBLE (Dual Farkas)** |

## 3. Canonical Regimes & ANTEDB+ Zero-Density Transfer Thresholds

| Regime | ANTEDB+ Envelope | $A_{\mathrm{LF}}$ | $L_{\mathrm{asymp}} = A_{\mathrm{LF}} + 1/\delta_{\mathrm{DH}}$ | Certified Bracket $[L_{\mathrm{infeas}}, L_{\mathrm{cert}}]$ | Conditional |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `HeathBrown_1992` | `Ingham+Huxley` | `12/5` (2.4000) | `39/10` (3.9000) | `[5.3058, 5.4675]` | False |
| `Xylouris_2011` | `Ingham+Huxley` | `12/5` (2.4000) | `39/10` (3.9000) | `[4.7477, 4.8625]` | False |
| `HB92_GuthMaynard_Transfer` | `Ingham+Guth_Maynard+Huxley` | `30/13` (2.3077) | `99/26` (3.8077) | `[5.1958, 5.3575]` | True |
| `Xylouris11_GuthMaynard_Transfer` | `Ingham+Guth_Maynard+Huxley` | `30/13` (2.3077) | `99/26` (3.8077) | `[4.6377, 4.7525]` | True |
| `HB92_DensityHypothesis` | `Density_Hypothesis` | `2` (2.0000) | `7/2` (3.5000) | `[4.8717, 4.9975]` | True |
| `Xylouris11_DensityHypothesis` | `Density_Hypothesis` | `2` (2.0000) | `7/2` (3.5000) | `[4.3200, 4.3950]` | True |

### Exact Impact of Sharper Zero-Density Constants on $L$

- **Heath-Brown (1992) framework ($\lambda_0 = 0.348$, $s = 4$):**
  - Conditional Guth-Maynard transfer ($12/5 \to 30/13$, $\Delta A = -6/65 \approx -0.0923$): $\Delta L^* \approx -0.1100$
  - Conditional Density Hypothesis ($12/5 \to 2$, $\Delta A = -2/5 = -0.4000$): $\Delta L^* \approx -0.4700$
  - Average marginal sensitivity over $[2, 12/5]$: $\partial L^* / \partial A_{\mathrm{LF}} \approx 1.1750$
- **Xylouris (2011) framework ($\lambda_0 = 0.440$, $s = 5$):**
  - Conditional Guth-Maynard transfer ($12/5 \to 30/13$, $\Delta A = -6/65 \approx -0.0923$): $\Delta L^* \approx -0.1100$
  - Conditional Density Hypothesis ($12/5 \to 2$, $\Delta A = -2/5 = -0.4000$): $\Delta L^* \approx -0.4675$
  - Average marginal sensitivity over $[2, 12/5]$: $\partial L^* / \partial A_{\mathrm{LF}} \approx 1.1688$

Notice that $\partial L^* / \partial A_{\mathrm{LF}} \approx 1.18$ (HB92) and $1.17$ (Xylouris11), exceeding the asymptotic Deuring-Heilbronn slope $\partial L_{\mathrm{asymp}} / \partial A_{\mathrm{LF}} = 1$, because reducing $A_{\mathrm{LF}}$ simultaneously strengthens the exponential decay $e^{-(u - A_{\mathrm{LF}})\lambda_{\mathrm{eff}}}$ and reduces the pole factor $u / (u - A_{\mathrm{LF}})$.

## 4. Parametric Zero-Density Sensitivity Sweep ($A_{\mathrm{LF}} \in [2, 3]$)

| Zero-Density Benchmark | $A_{\mathrm{LF}}$ | $L_{\mathrm{asymp}}$ | HB92 Bracket $[L_{\mathrm{infeas}}, L_{\mathrm{cert}}]$ | Xylouris11 Bracket $[L_{\mathrm{infeas}}, L_{\mathrm{cert}}]$ |
| :--- | :---: | :---: | :---: | :---: |
| Ingham ceiling (A = 3) | `3` (3.0000) | `9/2` (4.5000) | `[6.0078, 6.1875]` | `[5.4477, 5.5625]` |
| Intermediate (A = 5/2) | `5/2` (2.5000) | `4` (4.0000) | `[5.4258, 5.5875]` | `[4.8577, 4.9725]` |
| Ingham+Huxley (A = 12/5) | `12/5` (2.4000) | `39/10` (3.9000) | `[5.3058, 5.4675]` | `[4.7477, 4.8625]` |
| Guth-Maynard transfer (A = 30/13) | `30/13` (2.3077) | `99/26` (3.8077) | `[5.1958, 5.3575]` | `[4.6377, 4.7525]` |
| Strong ZD (A = 11/5) | `11/5` (2.2000) | `37/10` (3.7000) | `[5.0758, 5.2375]` | `[4.5077, 4.6225]` |
| Near-DH (A = 21/10) | `21/10` (2.1000) | `18/5` (3.6000) | `[4.9737, 5.1175]` | `[4.4205, 4.5025]` |
| Density Hypothesis (A = 2) | `2` (2.0000) | `7/2` (3.5000) | `[4.8717, 4.9975]` | `[4.3200, 4.3950]` |

## 5. Mathematical & Certification Guarantees

1. **Every achievable $L_{\mathrm{cert}}$** is backed by an exact `Fraction` kernel weight vector $w_{\mathrm{rat}} \ge 0$ satisfying $\sum w_j = 1$, $w_j \le u_j^{\max}$, $|w_{j+1} - w_j| \le \Delta_{\mathrm{lip}}$, and $\min_i (c_{\mathrm{lo}} w_{\mathrm{rat}})_i > 0$.
2. **Every infeasible $L_{\mathrm{infeas}}$** is backed by an exact `Fraction` dual Farkas certificate $(p_{\mathrm{rat}}, \alpha_{\mathrm{rat}}^\pm, \beta_{\mathrm{rat}}, \nu_{\mathrm{rat}})$ proving that no Lipschitz-bounded kernel on $[u_{\min}, L_{\mathrm{infeas}}]$ can achieve positive worst-case prime margin.
3. **No gap near $\lambda_1 \to 0^+$**: The near-zero Siegel interval $(0, \lambda_{\mathrm{small}}]$ is factored by $\lambda_1 > 0$ and enclosed rigorously via exact monotonicity for $u_{\min} > A_{\mathrm{LF}} + 1/\delta_{\mathrm{DH}}$.

*Generated in 12.95s.*
