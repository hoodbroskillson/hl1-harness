# Phase 7 Workstream 3: Coupled Z3-Dispersion -> Harman/Chen $P_2$ Optimization Report

## Executive Summary

This report couples Z3-certified bilinear/trilinear dispersion exponent regions (`DispersionChecker`) directly into the hardened Harman/Chen Buchstab sieve evaluator (`HarmanSieveEvaluator`) and symbolic tree evolver (`HarmanTreeEvolver`). Every reported decomposition passes all legality and parity-barrier anti-cheating checks (`legal == True`).

- **Canonical Chen $P_2$ BV Baseline (`sieve_alpha = 0.10`, $\theta = 0.50$)**: `net_lower_bound = 2.662009` (in units of $2 C_2 x / (\log x)^2$).
- **Naive Twin Primes BV Baseline (`sieve_alpha = 0.10`, $\theta = 0.50$)**: `deficit_to_zero = 3.624467`.
- **Parity-Barrier Honesty**: For `target="twin_primes"`, 1D semiprime subtractions strictly retain the upper-sieve factor `2.0` across `[sieve_alpha, 0.5]`; Z3-certified Type II windows only unlock higher $\theta$ and legal 2D Harman role-reversal gains on 3-prime terms $p_1 p_2 p_3$. Consequently, **every regime retains a strictly positive Twin Primes Buchstab deficit (`deficit > 0`)**, respecting Selberg's parity barrier.

## Cross-Regime Optimization Summary

| Regime | Max $\theta$ | Best Chen $P_2$ LB | Chen $\delta_{\max}$ ($p_i \ge x^\delta$) | Twin Primes Deficit | Reduction vs Naive BV | Legal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unconditional_BV` | `0.50000` | `2.662009` ($\theta=0.5000$) | `0.2347` ($\theta=0.5000$) | `1.936982` ($\theta=0.5000$) | `-1.687485` (46.6%) | PASS |
| `Zhang_smooth_dispersion` | `0.50171` | `2.870198` ($\theta=0.5004$) | `0.2357` ($\theta=0.5017$) | `1.896804` ($\theta=0.5004$) | `-1.727663` (47.7%) | PASS |
| `Polymath8a_TypeI_II_III` | `0.52333` | `3.157624` ($\theta=0.5233$) | `0.2505` ($\theta=0.5233$) | `1.358757` ($\theta=0.5233$) | `-2.265710` (62.5%) | PASS |
| `BFI_bilinear` | `0.57143` | `3.157122` ($\theta=0.5200$) | `0.2769` ($\theta=0.5714$) | `0.972349` ($\theta=0.5300$) | `-2.652118` (73.2%) | PASS |
| `Maynard_trilinear_AP` | `0.60000` | `3.162287` ($\theta=0.6000$) | `0.2948` ($\theta=0.6000$) | `0.802238` ($\theta=0.6000$) | `-2.822229` (77.9%) | PASS |

## Z3-Certified Universal Type II Windows ($\theta \leftrightarrow \text{Width}$ Tradeoff)

| Regime | $\theta$ | Type II Window $[\alpha_{\min}, \alpha_{\max}]$ | Width | Z3 Endpoints Verified |
| :--- | :---: | :---: | :---: | :---: |
| `unconditional_BV` | `0.500000` | `[0.000000, 0.000000]` | `0.000000` | `True` |
| `Zhang_smooth_dispersion` | `0.500428` | `[0.376712, 0.499572]` | `0.122860` | `True` |
| `Zhang_smooth_dispersion` | `0.500856` | `[0.378425, 0.499144]` | `0.120719` | `True` |
| `Zhang_smooth_dispersion` | `0.501284` | `[0.380137, 0.498716]` | `0.118579` | `True` |
| `Zhang_smooth_dispersion` | `0.501712` | `[0.381849, 0.498288]` | `0.116438` | `True` |
| `Polymath8a_TypeI_II_III` | `0.504667` | `[0.254667, 0.490667]` | `0.236000` | `True` |
| `Polymath8a_TypeI_II_III` | `0.509333` | `[0.259333, 0.481333]` | `0.222000` | `True` |
| `Polymath8a_TypeI_II_III` | `0.514000` | `[0.264000, 0.472000]` | `0.208000` | `True` |
| `Polymath8a_TypeI_II_III` | `0.518667` | `[0.268667, 0.462667]` | `0.194000` | `True` |
| `Polymath8a_TypeI_II_III` | `0.523333` | `[0.273333, 0.453333]` | `0.180000` | `True` |
| `BFI_bilinear` | `0.500000` | `[0.000000, 0.500000]` | `0.500000` | `True` |
| `BFI_bilinear` | `0.510000` | `[0.040000, 0.470000]` | `0.430000` | `True` |
| `BFI_bilinear` | `0.520000` | `[0.080000, 0.440000]` | `0.360000` | `True` |
| `BFI_bilinear` | `0.530000` | `[0.120000, 0.410000]` | `0.290000` | `True` |
| `BFI_bilinear` | `0.540000` | `[0.160000, 0.380000]` | `0.220000` | `True` |
| `BFI_bilinear` | `0.550000` | `[0.200000, 0.350000]` | `0.150000` | `True` |
| `BFI_bilinear` | `0.560000` | `[0.240000, 0.320000]` | `0.080000` | `True` |
| `BFI_bilinear` | `0.571429` | `[0.285714, 0.285714]` | `0.000000` | `True` |
| `Maynard_trilinear_AP` | `0.500000` | `[0.000000, 0.500000]` | `0.500000` | `True` |
| `Maynard_trilinear_AP` | `0.500856` | `[0.000000, 0.499144]` | `0.499144` | `True` |
| `Maynard_trilinear_AP` | `0.520000` | `[0.000000, 0.480000]` | `0.480000` | `True` |
| `Maynard_trilinear_AP` | `0.540000` | `[0.000000, 0.460000]` | `0.460000` | `True` |
| `Maynard_trilinear_AP` | `0.560000` | `[0.000000, 0.440000]` | `0.440000` | `True` |
| `Maynard_trilinear_AP` | `0.580000` | `[0.000000, 0.420000]` | `0.420000` | `True` |
| `Maynard_trilinear_AP` | `0.600000` | `[0.000000, 0.400000]` | `0.400000` | `True` |

## Detailed Per-Regime Breakdown

### `unconditional_BV` (max $\theta = 0.500000$)

- **Max Chen $P_2$ Constant**: `net_lower_bound = 2.662009` at $\theta = 0.500000$, `sieve_alpha = 0.1000`, Type II window `[0.0000, 0.0000]` (main term `5.604723`, gain `+0.000000`, loss `-2.942714`).
- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\delta_{\max} = 0.2347$` (every $P_2 = p_1 p_2$ has $p_1, p_2 \ge x^{0.2347}$, squeezing toward Twin Primes $1/3 = 0.3333$) at $\theta = 0.500000$, `net_lower_bound = 0.004492 > 0`.
- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = 1.936982` (`net_lower_bound = -1.936982`) at $\theta = 0.500000$, `sieve_alpha = 0.1800`, Type II window `[0.0000, 0.0000]` (main term `2.301457`, 2D role-reversal gain `+0.000000`, 1D semiprime loss `-4.238438`).

### `Zhang_smooth_dispersion` (max $\theta = 0.501712$)

- **Max Chen $P_2$ Constant**: `net_lower_bound = 2.870198` at $\theta = 0.500428$, `sieve_alpha = 0.1000`, Type II window `[0.3767, 0.4996]` (main term `5.604835`, gain `+0.208077`, loss `-2.942714`).
- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\delta_{\max} = 0.2357$` (every $P_2 = p_1 p_2$ has $p_1, p_2 \ge x^{0.2357}$, squeezing toward Twin Primes $1/3 = 0.3333$) at $\theta = 0.501712$, `net_lower_bound = 0.002973 > 0`.
- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = 1.896804` (`net_lower_bound = -1.896804`) at $\theta = 0.500428$, `sieve_alpha = 0.1761`, Type II window `[0.3767, 0.4996]` (main term `2.439729`, 2D role-reversal gain `+0.039039`, 1D semiprime loss `-4.375572`).

### `Polymath8a_TypeI_II_III` (max $\theta = 0.523333$)

- **Max Chen $P_2$ Constant**: `net_lower_bound = 3.157624` at $\theta = 0.523333$, `sieve_alpha = 0.1000`, Type II window `[0.2733, 0.4533]` (main term `5.609343`, gain `+0.490995`, loss `-2.942714`).
- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\delta_{\max} = 0.2505$` (every $P_2 = p_1 p_2$ has $p_1, p_2 \ge x^{0.2505}$, squeezing toward Twin Primes $1/3 = 0.3333$) at $\theta = 0.523333$, `net_lower_bound = 0.004168 > 0`.
- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = 1.358757` (`net_lower_bound = -1.358757`) at $\theta = 0.523333$, `sieve_alpha = 0.1716`, Type II window `[0.2733, 0.4533]` (main term `2.744303`, 2D role-reversal gain `+0.442456`, 1D semiprime loss `-4.545516`).

### `BFI_bilinear` (max $\theta = 0.571429$)

- **Max Chen $P_2$ Constant**: `net_lower_bound = 3.157122` at $\theta = 0.520000$, `sieve_alpha = 0.1000`, Type II window `[0.0800, 0.4400]` (main term `5.608841`, gain `+0.490995`, loss `-2.942714`).
- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\delta_{\max} = 0.2769$` (every $P_2 = p_1 p_2$ has $p_1, p_2 \ge x^{0.2769}$, squeezing toward Twin Primes $1/3 = 0.3333$) at $\theta = 0.571429$, `net_lower_bound = 0.005925 > 0`.
- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = 0.972349` (`net_lower_bound = -0.972349`) at $\theta = 0.530000$, `sieve_alpha = 0.1442`, Type II window `[0.1200, 0.4100]` (main term `3.714851`, 2D role-reversal gain `+1.101834`, 1D semiprime loss `-5.789033`).

### `Maynard_trilinear_AP` (max $\theta = 0.600000$)

- **Max Chen $P_2$ Constant**: `net_lower_bound = 3.162287` at $\theta = 0.600000$, `sieve_alpha = 0.1000`, Type II window `[0.0000, 0.4000]` (main term `5.614006`, gain `+0.490995`, loss `-2.942714`).
- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\delta_{\max} = 0.2948$` (every $P_2 = p_1 p_2$ has $p_1, p_2 \ge x^{0.2948}$, squeezing toward Twin Primes $1/3 = 0.3333$) at $\theta = 0.600000$, `net_lower_bound = 0.000335 > 0`.
- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = 0.802238` (`net_lower_bound = -0.802238`) at $\theta = 0.600000$, `sieve_alpha = 0.1675`, Type II window `[0.0000, 0.4000]` (main term `3.161997`, 2D role-reversal gain `+0.739762`, 1D semiprime loss `-4.703997`).
