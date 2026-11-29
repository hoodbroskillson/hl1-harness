# Phase 17 Track 25: Maynard (2019) Primes with Missing Digits & Sieve Feasibility Report

## 1. Outward-Rounded `mpmath.iv` (50-dps) Fourier $L^1$ Norms & Z3 Sieve Feasibility

For base $b$ missing one digit ($|\mathcal{A}_b| = b - 1$, density exponent $\kappa_b = \log(b-1)/\log b$, codimension $\eta_b = 1 - \kappa_b$), $C_b = \sup_{\theta \in [0,1]} \sum_{r=0}^{b-1} |F_b((r+\theta)/b)|$, $\alpha_b = \log C_b / \log b$:

| Base $b$ | $C_b$ Interval | $\alpha_b$ Interval | $\eta_b = 1-\kappa_b$ | $\kappa_{b,d}$ | $L^1$ Wall ($\alpha_b < 1/2$) | Harman Margin | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `3` | `[2.00000, 2.43442]` | `[0.63093, 0.80985]` | `0.36907` | `3/4` | `False` | `-1.35783` | BLOCKED_L1_WALL (alpha_b >= 1/2) |
| `4` | `[2.00000, 2.26730]` | `[0.50000, 0.59049]` | `0.20752` | `2/3` | `False` | `-0.59601` | BLOCKED_L1_WALL (alpha_b >= 1/2) |
| `5` | `[2.00000, 2.22516]` | `[0.43068, 0.49696]` | `0.13865` | `15/16` | `True` | `-0.27121` | BLOCKED_PARITY_SPARSITY (1 - 2*alpha - 2*eta <= 0) |
| `6` | `[2.00000, 2.19328]` | `[0.38685, 0.43834]` | `0.10176` | `3/5` | `True` | `-0.08019` | BLOCKED_PARITY_SPARSITY (1 - 2*alpha - 2*eta <= 0) |
| `8` | `[2.11172, 2.22784]` | `[0.35947, 0.38522]` | `0.06422` | `6/7` | `True` | `+0.10114` | PASS_HARMAN_FEASIBLE |
| `10` | `[2.74469, 2.83147]` | `[0.43849, 0.45201]` | `0.04576` | `5/6` | `True` | `+0.00446` | PASS_MAYNARD_2019 (Harman Type I/II + Markov chain) |
| `12` | `[2.29571, 2.41096]` | `[0.33444, 0.35415]` | `0.03502` | `9/11` | `True` | `+0.22167` | PASS_HARMAN_FEASIBLE |
| `16` | `[2.43948, 2.55498]` | `[0.32164, 0.33833]` | `0.02328` | `14/15` | `True` | `+0.27679` | PASS_HARMAN_FEASIBLE |

- **Base $b = 2$ Trivial Wall** ($\kappa_2 = 0$, $\eta_2 = 1$): Z3 refuted as UNSAT (`True`).
- **Exact Why $b = 10$ Succeeds While $b = 2, 3, 4$ Hit the Wall**:
  - $b = 3$: $\alpha_3 \ge 0.63093 > 1/2$ (Fourier $L^1$ wall blocks Type I).
  - $b = 4$: $\alpha_4 \ge 0.50000 = 1/2$ (exact $L^1$ wall).
  - $b = 5$: passes $\alpha_5 < 1/2$ but fails Harman sparsity-parity margin ($1 - 2\alpha_5 - 2\eta_5 < 0$).
  - $b = 10$: $\alpha_{10} \in [0.43849, 0.45201] < 1/2$ and $\eta_{10} \approx 0.04576$ give strictly positive Harman sieve margin (`+0.00446 > 0`), enabling Maynard (2019, *Invent. Math.*) via Harman Type I/II + Markov chain!

## 2. Empirical Audit: Primes Missing Digit `7` in Base `10` up to $10^6$

Exact Maynard (2019, Theorem 1.1) local factor for $d = 7$ ($\gcd(7, 10) = 1$): $\kappa_{10, 7} = \frac{10 \cdot (\phi(10) - 1)}{9 \cdot \phi(10)} = \frac{5}{6}$ (`0.833333...`).

| Limit $10^k$ | Total Primes | Primes Missing `7` | Main Term $\frac{5}{6}\frac{9^k}{\ln(10^k)}$ | Ratio | Log-Integral Pred. | Ratio (LI) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^{1}$ | `4` | `3` | 3.3 | `0.9210` | 4.1 | `0.7242` |
| $10^{2}$ | `25` | `16` | 14.7 | `1.0916` | 21.5 | `0.7437` |
| $10^{3}$ | `168` | `100` | 87.9 | `1.1371` | 115.3 | `0.8671` |
| $10^{4}$ | `1,229` | `680` | 593.6 | `1.1455` | 718.4 | `0.9466` |
| $10^{5}$ | `9,592` | `4,773` | 4,274.1 | `1.1167` | 4,939.7 | `0.9663` |
| $10^{6}$ | `78,498` | `34,992` | 32,055.8 | `1.0916` | 36,024.1 | `0.9713` |
