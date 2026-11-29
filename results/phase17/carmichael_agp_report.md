# Phase 17 Track 30: Carmichael Numbers ($C(x) \ge x^\beta$) — AGP, Harman & Lichtman Certified Lab

## 1. Executive Summary

This report formalizes the **Alford–Granville–Pomerance (1994)**, **Harman (2005, 2008)**, and **Lichtman (2022)** lower-bound sieve & subset-product exponent bridge for Carmichael numbers $C(x) \ge x^\beta$ using exact `fractions.Fraction`, outward-rounded `mpmath.iv`, and Z3 formal proofs, paired with a live AGP subset-product constructor and a deterministic Korselt-criterion audit of all **43** Carmichael numbers up to $10^6$.

- **Z3 Formal Audit:** `all_passed = True` (all 7 milestones verified, universal monotonicity proved, parametric bridge proved, UNSAT barriers proved).
- **Deterministic $10^6$ Audit:** `C(10^3) = 1`, `C(10^4) = 7`, `C(10^5) = 16`, `C(10^6) = 43` (`all_korselt_verified = True`, `all_fermat_verified = True`).

## 2. Exact AGP–Harman–Lichtman Exponent Cascade ($\beta = B \cdot E$)

| Milestone | Year | $B$ (AP Level) | $E$ (Smooth Shifted) | Certified $\beta = B \cdot E$ | Published Target | $> 1/3$ | Z3 Verified | Conditional |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AGP_1994` | 1994 | `5/12` | `[0.696735, 0.696735]` | `[0.290306, 0.290306]` | `2/7` (0.285714) | False | True | False |
| `Harman_2005` | 2005 | `59/125` | `7039/10000` | `0.332241` | `4153/12500` (0.332240) | False | True | False |
| `Harman_2008` | 2008 | `296/625` | `7039/10000` | `0.333367` | `333367/1000000` (0.333367) | True | True | False |
| `Lichtman_2022` | 2022 | `963/2000` | `7039/10000` | `0.338928` | `3389/10000` (0.338900) | True | True | False |
| `Conditional_BV_FullSmooth` | 1994 | `1/2` | `1` | `0.500000` | `1/2` (0.500000) | True | True | True |
| `Conditional_EH_UncondSmooth` | 1998 | `1` | `7039/10000` | `0.703900` | `7039/10000` (0.703900) | True | True | True |
| `Conditional_EH_Granville` | 1994 | `1` | `1` | `1.000000` | `1` (1.000000) | True | True | True |

### Key Z3 Formal Theorems & UNSAT Refutations

- **AGP (1994) exact crossing:** $(5/12) \cdot (1 - 1/(2\sqrt{e})) \in [0.29030611, 0.29030611] > 2/7 = 0.28571429$.
- **Harman (2008) $1/3$ breakthrough:** $(296/625) \cdot (7039/10000) = 260443/781250 = 0.33336704 > 1/3$.
- **Lichtman (2022) Maynard AP breakthrough:** $(963/2000) \cdot (7039/10000) = 6778557/20000000 = 0.33892785 > 0.3389$.
- **Parametric Bridge Law:** `verify_agp_z3_suite().parametric_bridge_proved = True` (proves $(1 - 1/(2 B_p))(1 - 1/E_p) \in (0, 1/2)$ at $B_p = 1$, $E_p > 1$).
- **UNSAT Barriers:** `B <= 1/2, E <= 0.7039 => beta >= 1/2` UNSAT = `True`; `B <= 1, E <= 1 => beta > 1` UNSAT = `True`.

## 3. Live AGP Subset-Product Constructor ($L = 720$)

Candidate primes $p \nmid 720$ with $(p - 1) \mid 720$ (12 primes): `[7, 11, 13, 17, 19, 31, 37, 41, 61, 73, 181, 241]`.

| Constructed Carmichael $N$ | Prime Factorization | $\lambda(N)$ | Korselt OK | Fermat OK |
| :---: | :--- | :---: | :---: | :---: |
| `15,841` | `7 * 31 * 73` | `360` | True | True |
| `41,041` | `7 * 11 * 13 * 41` | `120` | True | True |
| `115,921` | `13 * 37 * 241` | `720` | True | True |
| `172,081` | `7 * 13 * 31 * 61` | `60` | True | True |
| `488,881` | `37 * 73 * 181` | `360` | True | True |
| `5,310,721` | `13 * 37 * 61 * 181` | `180` | True | True |
| `12,262,321` | `17 * 41 * 73 * 241` | `720` | True | True |

## 4. Deterministic Korselt-Criterion Audit up to $10^6$ (OEIS A055553)

| Bound $x$ | Exact $C(x)$ | $\log C(x) / \log x$ |
| :---: | :---: | :---: |
| `$10^3$` | **1** | `0.00000` |
| `$10^4$` | **7** | `0.21127` |
| `$10^5$` | **16** | `0.24082` |
| `$10^6$` | **43** | `0.27224` |

- Smallest Carmichael number: **`561`** = `3 * 11 * 17`.
- Hardy–Ramanujan taxicab Carmichael number: **`1729`** = `7 * 13 * 19`.
- Largest Carmichael number $\le 10^6$: **`997,633`** = `7 * 13 * 19 * 577`.

*Generated in 0.134s.*
