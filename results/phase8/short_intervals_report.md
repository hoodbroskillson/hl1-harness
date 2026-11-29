# Phase 8 Workstream 3: Primes in Short Intervals $[x, x + x^\theta]$ Harman-Sieve & Z3 Mean-Value Report

## 1. Regime Threshold Sweep ($\theta \in [0.525, 0.60]$)

All Type I upper bounds and universal Type II bilinear strips are computed directly by Z3 (`ShortIntervalZ3Checker`) from exact rational axioms in `SHORT_INTERVAL_REGIMES` and audited by the parity-honest `ShortIntervalHarmanEvaluator` (normalized so asymptotic prime density in $[x, x + x^\theta]$ equals `1.0` in units of $x^\theta / \log x$).

| Regime | Historical Reference $\theta$ | Z3+Harman Min $\theta^*$ | Density at $\theta^*$ | Type I Max at $\theta^*$ | Type II Window at $\theta^*$ | Density at $0.525$ | Density at $0.550$ | Density at $0.600$ |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `Huxley_1972` | 0.5833 | **0.5834** | +1.0000 | 0.1667 | [0.1667, 0.8333] | -9.2292 | -3.6146 | +1.0000 |
| `HeathBrown_Iwaniec_1979` | 0.5500 | **0.5495** | +0.0007 | 0.1491 | [0.2209, 0.7791] | -1.9049 | +0.0232 | +1.0000 |
| `Watt_Harman_1995` | 0.5350 | **0.5345** | +0.0007 | 0.1491 | [0.2209, 0.7791] | -0.4332 | +0.8402 | +1.0000 |
| `Baker_Harman_Pintz_2001` | 0.5250 | **0.5250** | +0.0232 | 0.1500 | [0.2200, 0.7800] | +0.0232 | +1.0000 | +1.0000 |

## 2. Baker-Harman-Pintz (2001) World-Record Audit at $\theta = 0.525$

- **Legal**: `True` (`prime_detected=True`)
- **Z3 Type I ceiling**: $\alpha_I(0.525) = 0.1500$
- **Z3 Type II window**: $[0.2200, 0.7800]$
- **Exact Buchstab baseline** ($\omega(1/\alpha_0)/\alpha_0 - I_1(\alpha_0, 1/2)$): `1.000000`
- **Uncovered 1D discarded loss** ($I_1(0.15, 0.22)$): `-1.190867`
- **Legal 2D role-reversal gain** ($\alpha_1 + \alpha_2 \in [0.22, 0.78]$): `+0.214084`
- **Net lower-bound density**: **`+0.023217`** $> 0$ (breaks the parity barrier via 2D role reversal; without the 2D gain, the bound would be `-0.190867 < 0`).

## 3. Parity-Honest Anti-Cheat Verification

- Attempting a 1D `role_reversal_gain` on `[0.15, 0.22]` under `HeathBrown_Iwaniec_1979` at $\theta = 0.54$ (where Z3 Type II is `[0.24, 0.76]`): **`legal=False`**, **`prime_detected=False`**.
- Recorded violation: `ILLEGAL ROLE-REVERSAL OUTSIDE TYPE II: 1D region 'illegal_1d_gain_outside_type_ii' [0.1500, 0.2200] lies outside Z3 Type II strip [0.2400, 0.7600].`

## 4. Empirical Short-Interval Prime Verification

Counting actual primes in $n = 50$ disjoint short intervals $[x_j, x_j + x_j^\theta]$ starting at $x = 200,000$ vs the Prime Number Theorem expectation $x_j^\theta / \log x_j$:

| $\theta$ | Samples | Mean Actual Primes | Mean Predicted ($x_j^\theta / \log x_j$) | Mean Ratio | Std Ratio | Min Actual | Max Actual | All Non-Empty |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.525 | 50 | 51.42 | 51.35 | 1.0012 | 0.0825 | 43 | 63 | `True` |
| 0.550 | 50 | 70.40 | 70.64 | 0.9966 | 0.0665 | 61 | 81 | `True` |

Every sampled short interval at $\theta = 0.525$ and $\theta = 0.550$ contains primes well above the Baker-Harman-Pintz lower-bound density, with mean ratio close to `1.0`.
