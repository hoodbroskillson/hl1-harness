# Phase 17 Track 29: Large Gaps Between Primes — Rankin (1938) & FGKMT (2016/2018) Explicit Covering-System Lab

## Executive Summary

End-to-end rigorous audit of maximal prime gaps $G(X) = \max_{p_n \le X}(p_{n+1} - p_n)$ completed in **`0.47s`**:
- **Outward-rounded `mpmath.iv` (`dps = 50`) Rankin progression**: strict interval separation verified (`ladder_strictly_monotone = True`) from `Rankin 1938 (1/3)` through `Pintz 1997 (2*e^gamma ~= 3.562145)` to `FGKMT 2016/2018 (+infinity)`.
- **Deterministic Jacobsthal $j(P_k)$ & Explicit Covering Systems**: exact $j(P_k)$ verified on $(\mathbb{Z}/P_k\mathbb{Z})^*$ for $k = 1..6$ (`2, 4, 6, 10, 14, 22`); explicit prime covering systems verified with **`0` uncovered integers** across all $k \in \{6..50\}$ (matching exact OEIS A048670 for $k = 6..10$, reaching **`j(P_50) >= 599`**, with exact CRT witnesses verified for all $k \le 25$).
- **Empirical Audit up to $X = 500,000$**: `41,538` primes, `18` record gaps, maximal gap **`G(500,000) = 114`** at **`(492,113, 492,227)`** (merit `8.7350`, Cramér ratio `0.6636 < 1.0`).

## 1. Outward-Rounded `mpmath.iv` Rankin Constant Progression & FGKMT Breakthrough

Rankin scale: $R(X) = \dfrac{\log X \log_2 X \log_4 X}{(\log_3 X)^2}$, FGKMT scale: $F(X) = \dfrac{\log X \log_2 X \log_4 X}{\log_3 X} = (\log_3 X)\,R(X)$.

| Milestone | Year | Authors | Asymptotic Bound | Outward-Rounded `mpmath.iv` Constant $c$ |
| :--- | ---: | :--- | :--- | :--- |
| `Westzynthius_1931` | 1931 | E. Westzynthius | `G(X) >> (log X * log_3 X) / log_4 X` | `0 (sub-Rankin order)` |
| `Erdos_1935` | 1935 | P. Erdos | `G(X) >> (log X * log_2 X) / (log_3 X)^2` | `0 (missing log_4 X factor)` |
| `Rankin_1938` | 1938 | R. A. Rankin | `G(X) >= (1/3 - o(1)) * (log X * log_2 X * log_4 X) / (log_3 X)^2` | `[0.333333333333333, 0.333333333333333]` |
| `Schonhage_1963` | 1963 | A. Schonhage | `G(X) >= (e^gamma / 2 - o(1)) * R(X)` | `[0.890536208995099, 0.890536208995099]` |
| `Rankin_1963` | 1963 | R. A. Rankin | `G(X) >= (e^gamma - o(1)) * R(X)` | `[1.7810724179902, 1.7810724179902]` |
| `Maier_Pomerance_1990` | 1990 | H. Maier & C. Pomerance | `G(X) >= (1.31256 * e^gamma - o(1)) * R(X)` | `[2.33776441295721, 2.33776441295721]` |
| `Pintz_1997` | 1997 | J. Pintz | `G(X) >= (2 * e^gamma - o(1)) * R(X)` | `[3.5621448359804, 3.5621448359804]` |
| `FGKMT_2016_2018` | 2018 | K. Ford, B. Green, S. Konyagin, J. Maynard & T. Tao | `G(X) >> (log X * log_2 X * log_4 X) / log_3 X` | `+infinity (gains full log_3 X factor)` |

### Asymptotic Scale Comparison (`mpmath.iv` Lower Endpoints)

| $X$ | Rankin $R(X)$ | FGKMT $F(X)$ | FGKMT / Rankin ($\log_3 X$) | Cramér $(\log X)^2$ | Granville $2 e^{-\gamma} (\log X)^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| $10^{10}$ | `7.39` | `8.45` | `1.1431x` | `530.19` | `595.36` |
| $10^{100}$ | `230.05` | `389.62` | `1.6936x` | `53,018.98` | `59,536.02` |
| $10^{1,000}$ | `3,047.96` | `6,238.05` | `2.0466x` | `5,301,898.11` | `5,953,601.95` |
| $10^{10,000}$ | `36,326.26` | `83,805.14` | `2.3070x` | `530,189,811.05` | `595,360,195.01` |

## 2. Deterministic Jacobsthal Function $j(P_k)$ & Explicit Prime Covering Systems

### Exact $j(P_k)$ on $(\mathbb{Z} / P_k \mathbb{Z})^*$ ($k = 1..6$)

| $k$ | $p_k$ | Primorial $P_k$ | Exact $j(P_k)$ | Matches OEIS A048670 |
| ---: | ---: | ---: | ---: | :---: |
| 1 | 2 | `2` | **`2`** | **YES** |
| 2 | 3 | `6` | **`4`** | **YES** |
| 3 | 5 | `30` | **`6`** | **YES** |
| 4 | 7 | `210` | **`10`** | **YES** |
| 5 | 11 | `2,310` | **`14`** | **YES** |
| 6 | 13 | `30,030` | **`22`** | **YES** |

### Explicit Verified Prime Covering Systems ($k = 6..50$)

| $k$ | $p_k$ | Covered Run $L$ | Proven $j(P_k) \ge$ | OEIS Exact | Ratio | Strategy | Uncovered | CRT Verified |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :---: |
| 6 | 13 | `21` | **`22`** | `22` | `1.000` | `rodl_nibble_greedy` | `0` | YES (5d) |
| 7 | 17 | `25` | **`26`** | `26` | `1.000` | `rodl_nibble_greedy` | `0` | YES (6d) |
| 8 | 19 | `33` | **`34`** | `34` | `1.000` | `rankin_centered(z=5)+rodl_nibble` | `0` | YES (7d) |
| 9 | 23 | `39` | **`40`** | `40` | `1.000` | `rodl_nibble_greedy` | `0` | YES (8d) |
| 10 | 29 | `45` | **`46`** | `46` | `1.000` | `rankin_centered(z=7)+rodl_nibble` | `0` | YES (10d) |
| 12 | 37 | `63` | **`64`** | `66` | `0.970` | `rodl_nibble_greedy` | `0` | YES (13d) |
| 15 | 47 | `94` | **`95`** | `100` | `0.950` | `rankin_centered(z=5)+rodl_nibble` | `0` | YES (16d) |
| 20 | 71 | `142` | **`143`** | `174` | `0.822` | `rodl_nibble_greedy` | `0` | YES (27d) |
| 25 | 97 | `204` | **`205`** | `258` | `0.795` | `rankin_centered(z=5)+rodl_nibble` | `0` | YES (37d) |
| 30 | 113 | `262` | **`263`** | `354` | `0.743` | `rodl_nibble_greedy` | `0` | — |
| 40 | 173 | `426` | **`427`** | `572` | `0.747` | `rankin_centered(z=5)+rodl_nibble` | `0` | — |
| 50 | 229 | `598` | **`599`** | `842` | `0.711` | `rodl_nibble_greedy` | `0` | — |

## 3. Empirical Maximal Prime-Gap Audit up to $X = 500,000$ vs. Cramér's $(\log X)^2$

- **Primes sieved**: `41,538` (deterministic sieve up to `500,000`)
- **Maximal gap**: **`G(500,000) = 114`** between `492,113` and `492,227`
- **Peak Cramér ratio** ($p \ge 7$): `1.0564` at `(7, 11)` (Granville constant $2 e^{-\gamma} \approx 1.122919$)

| Checkpoint $X$ | $\pi(X)$ | $G(X)$ | Gap Pair | $(\log X)^2$ | $G(X) / (\log X)^2$ | $G(X) / (2 e^{-\gamma} (\log X)^2)$ |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `100` | `25` | **`8`** | `(89, 97)` | `21.21` | `0.3772` | `0.3359` |
| `1,000` | `168` | **`20`** | `(887, 907)` | `47.72` | `0.4191` | `0.3733` |
| `10,000` | `1,229` | **`36`** | `(9,551, 9,587)` | `84.83` | `0.4244` | `0.3779` |
| `50,000` | `5,133` | **`72`** | `(31,397, 31,469)` | `117.07` | `0.6150` | `0.5477` |
| `100,000` | `9,592` | **`72`** | `(31,397, 31,469)` | `132.55` | `0.5432` | `0.4837` |
| `250,000` | `22,044` | **`86`** | `(155,921, 156,007)` | `154.49` | `0.5567` | `0.4957` |
| `500,000` | `41,538` | **`114`** | `(492,113, 492,227)` | `172.20` | `0.6620` | `0.5896` |

## Reproducibility

```bash
uv run pytest tests/test_phase17_large_gaps.py -v
uv run python -m hl1_harness.large_prime_gaps_fgkmt
```
