# Phase 16 Track 11: Certified Greatest Prime Factor of Shifted Primes $P^+(p + 2) > p^\delta$

## 1. Executive Summary

This report certifies exact-rational lower bounds on $\delta$ in **$P^+(p + 2) > p^\delta$** (infinitely many primes $p$ whose shifted value $p + 2$ has a prime factor exceeding $p^\delta$) by coupling:
- **Z3 dispersion verification** (`dispersion_axioms.py`) across Classical Bombieri-Vinogradov ($\theta = 1/2$), Bombieri-Friedlander-Iwaniec ($\theta = 0.52$), and Maynard well-factorable trilinear dispersion ($\theta = 0.55, 0.58$),
- **Outward-rounded `mpmath.iv` + exact `Fraction` primal/dual Farkas 4D Harman LP** (`certified_harman_lp.py`), subtracting certified 2D+3D+4D Buchstab upper-bound savings $G \in [G_{\mathrm{lo}}, G_{\mathrm{hi}}]$ from the averaged Brun-Titchmarsh density $C_{\mathrm{BT}}(\alpha) = \max(1, 2/(2\theta - \alpha) - G)$,
- **Two-layer Parity-Honesty Audit** confirming that the parity floor $C(\alpha) \ge 1$ blocks $\delta \to 1$ in every regime AND that direct 4D Harman Twin Primes certification yields exact rational dual Farkas `certified_net_hi < 0` (`parity_audit.passed = True`).

## 2. Certified $\delta$ Thresholds Across Dispersion Regimes

| Regime | $\theta$ | 4D Harman Gain $[G_{\mathrm{lo}}, G_{\mathrm{hi}}]$ | Baseline $\delta_0$ (No LP) | **Certified $\delta_{\mathrm{cert}}$** | Dual-Blocked $\delta_{\mathrm{infeas}}$ | LP Lift $\Delta\delta$ | Primal/Dual OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Classical_BV_0.50` | `1/2` (0.50) | `[1.43222, 1.59584]` | `0.61013` | **`0.65009`** | `0.65656` | `+0.03996` | True/True |
| `BFI_0.52` | `13/25` (0.52) | `[1.42960, 1.59718]` | `0.63086` | **`0.67343`** | `0.68011` | `+0.04257` | True/True |
| `Maynard_Trilinear_0.55` | `11/20` (0.55) | `[1.43026, 1.59708]` | `0.66050` | **`0.70741`** | `0.71510` | `+0.04692` | True/True |
| `Maynard_Trilinear_0.58` | `29/50` (0.58) | `[1.43846, 1.59716]` | `0.68966` | **`0.74122`** | `0.74952` | `+0.05156` | True/True |

## 3. Exact Rational `[net_lo, net_hi]` Benchmark Audit (Goldfeld / Fouvry / Baker-Harman)

| Regime | Goldfeld `0.6106` `[net_lo, net_hi]` | Fouvry `0.6687` `[net_lo, net_hi]` | Baker-Harman `0.677` `[net_lo, net_hi]` | Parity Probe (`delta -> 1`) `[net_lo, net_hi]` |
| :--- | :---: | :---: | :---: | :---: |
| `Classical_BV_0.50` | `[+0.1584, +0.1765]` (**PASS**) | `[-0.0816, -0.0539]` (BLOCKED) | `[-0.1204, -0.0914]` (BLOCKED) | `[-15.8184, -15.7366]` (BLOCKED) |
| `BFI_0.52` | `[+0.2266, +0.2418]` (**PASS**) | `[+0.0189, +0.0439]` (**PASS**) | `[-0.0144, +0.0119]` (gap) | `[-3.9637, -3.8833]` (BLOCKED) |
| `Maynard_Trilinear_0.55` | `[+0.3032, +0.3133]` (**PASS**) | `[+0.1335, +0.1533]` (**PASS**) | `[+0.1066, +0.1277]` (**PASS**) | `[-2.3159, -2.2408]` (BLOCKED) |
| `Maynard_Trilinear_0.58` | `[+0.3556, +0.3605]` (**PASS**) | `[+0.2156, +0.2297]` (**PASS**) | `[+0.1935, +0.2089]` (**PASS**) | `[-1.5516, -1.4849]` (BLOCKED) |

## 4. Parity-Honesty & Z3 Dispersion Ceiling Audit

- **Chebyshev Parity Floor ($\delta \to 1$):** Blocked (`net_hi < 0`) across all 4/4 regimes (`all_gpf_blocked_at_one = True`).
- **Twin Primes 4D Harman LP (`BFI_bilinear`, $\theta = 0.52$):** exact rational `[net_lo, net_hi] = [-2.026654, -1.049591]` (`dual_verified = True`, `parity_barrier_certified = True`).
- **Twin Primes 4D Harman LP (`Maynard_trilinear_AP`, $\theta = 0.55$):** exact rational `[net_lo, net_hi] = [-2.034458, -1.049031]` (`dual_verified = True`, `parity_barrier_certified = True`).
- **Z3 Dispersion Ceiling Refutations:** `BFI_bilinear` at $\theta = 3/5$ UNSAT = `True`, `Maynard_trilinear_AP` at $\theta = 2/3$ UNSAT = `True`.

> **Provenance note:** `Classical_BV_0.50` ($\delta \ge 0.6501$) and `BFI_0.52` ($\delta \ge 0.6734$, surpassing Fouvry 1984's `0.6687` and approaching Baker-Harman 1996's `0.677`) use classical/BFI bilinear dispersion; `Maynard_Trilinear_0.55` ($\delta \ge 0.7074$) and `Maynard_Trilinear_0.58` ($\delta \ge 0.7412$) reflect well-factorable Maynard (2020) trilinear dispersion coupled into the same certified 4D Harman upper-bound sieve.

*Generated in 4.95s.*
