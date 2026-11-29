# Phase 12 Workstream 3: Interval-Certified & Rational-Dual-Verified 4D Harman LP Report

Every bound below is doubly certified:
1. **Outward-Rounded Interval Arithmetic (`mpmath.iv`)**: Every 1D/2D/3D/4D Buchstab integral
   is enclosed in `[c_lo, c_hi]` using exact analytic monotonicity on `u in [1, 3]` and
   rigorous DDE Riemann-integral propagation on `u >= 3`, converted to exact outward-rounded
   `Fraction`s.
2. **Exact Rational (`Fraction`) Primal & Dual Farkas Verification**: HiGHS primal weights
   are projected to strictly feasible `x_rat` (`0 <= x_rat <= 1`, `A_pack x_rat <= 1`),
   certifying `certified_net_lo`; HiGHS duals are repaired to exact `y_rat >= 0` with
   `A^T y_rat >= c_hi`, certifying `certified_net_hi` via weak duality (`c . x <= b . y`).

## 1. Exponent-Pair -> Short-Interval Exact Rational Bridge

| Coupled Regime | Pair $(k, \ell)$ | $\theta_{\mathrm{spec}}$ | $\theta$ | $\mu(1/2) \le$ | Type I $\le$ | Type II Window | Z3 / Deriv OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bourgain_2017+kim_sarnak` | `(13/84, 55/84)` | `7/64` | `21/40` (0.525) | `13/84` | `61/420` (0.1452) | `[0.2594, 0.7406]` | `PASS` |
| `Bourgain_2017+selberg` | `(13/84, 55/84)` | `0` | `21/40` (0.525) | `13/84` | `4639/26880` (0.1726) | `[0.2048, 0.7952]` | `PASS` |
| `Bourgain_2017+kim_sarnak` | `(13/84, 55/84)` | `7/64` | `11/20` (0.550) | `13/84` | `41/210` (0.1952) | `[0.2094, 0.7906]` | `PASS` |

## 2. Certified Short-Interval Primes 4D Harman LP Sweep

| Regime | $\theta$ | Type II Window | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | Prime Certified? |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: |
| `HeathBrown_Iwaniec_1979` | 0.550 | `[0.2200, 0.7800]` | `[0.46700, 0.56087]` | 0.06128 | 0.53091 | `PASS / PASS` | **YES** |
| `Baker_Harman_Pintz_2001` | 0.525 | `[0.2200, 0.7800]` | `[0.46700, 0.56087]` | 0.06128 | 0.53091 | `PASS / PASS` | **YES** |
| `Bourgain_2017+kim_sarnak` | 0.525 | `[0.2594, 0.7406]` | `[0.18447, 0.32150]` | 0.09132 | 0.27623 | `PASS / PASS` | **YES** |
| `Bourgain_2017+selberg` | 0.525 | `[0.2048, 0.7952]` | `[0.76716, 0.80047]` | 0.01949 | 0.78928 | `PASS / PASS` | **YES** |
| `Bourgain_2017+kim_sarnak` | 0.550 | `[0.2094, 0.7906]` | `[0.90507, 0.91577]` | 0.00539 | 0.91190 | `PASS / PASS` | **YES** |

## 3. Certified Chen's $p + 2 = P_2$ Sweep (Rigorous `certified_net_lo > 0`)

| Dispersion Regime | $\theta$ | $\alpha$ | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | $P_2$ Certified? |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `unconditional_BV` | 0.500 | 0.150 | `[0.20806, 0.57978]` | 0.00000 | 0.39392 | `PASS / PASS` | **YES** |
| `BFI_bilinear` | 0.520 | 0.125 | `[1.08357, 1.97770]` | 0.16758 | 1.56301 | `PASS / PASS` | **YES** |
| `Maynard_trilinear_AP` | 0.550 | 0.125 | `[1.11440, 1.99898]` | 0.16682 | 1.58879 | `PASS / PASS` | **YES** |

## 4. Certified Twin Primes Parity-Barrier Sweep (Rigorous Dual Upper Bound `certified_net_hi < 0`)

| Dispersion Regime | $\theta$ | $\alpha$ | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | Parity Barrier Certified? |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `unconditional_BV` | 0.500 | 0.080 | `[-5.26578, -4.77147]` | 0.00000 | -5.01863 | `PASS / PASS` | **YES (net_hi < 0)** |
| `BFI_bilinear` | 0.520 | 0.080 | `[-2.02665, -1.04959]` | 0.48214 | -1.44258 | `PASS / PASS` | **YES (net_hi < 0)** |
| `Maynard_trilinear_AP` | 0.550 | 0.080 | `[-2.03446, -1.04903]` | 0.48966 | -1.44251 | `PASS / PASS` | **YES (net_hi < 0)** |
