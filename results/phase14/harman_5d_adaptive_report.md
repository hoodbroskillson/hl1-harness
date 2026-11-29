# Phase 14 Workstream 2: 5D Adaptive Buchstab Octree & Role-Reversal Engine Report

## 1. Exact 4D -> 5D Buchstab Recursion Identity Verification

Verifies `I_4(R_1234) == I_{4, 5-prime}(R_1234) + I_5(R_1234 x [a4_min, 0.5])` to `< 1e-5`:

| Test Box | `I_4` | `I_{4, 5-prime}` | `I_5` | `I_{4, 5p} + I_5` | Abs Error | Rel Error | Pass (<1e-5)? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Box A (small 5-prime) | 0.05594229 | 0.02218881 | 0.03375346 | 0.05594226 | 2.26e-08 | 4.03e-07 | PASS |
| Box B (mid 5-prime) | 0.04132678 | 0.02135013 | 0.01997665 | 0.04132678 | 5.77e-09 | 1.40e-07 | PASS |
| Box C (crosses u=2 kink) | 0.18486711 | 0.09290332 | 0.09196392 | 0.18486724 | 1.34e-07 | 7.26e-07 | PASS |
| Box D (BHP deep 5-prime) | 0.00444576 | 0.00125420 | 0.00319159 | 0.00444579 | 2.58e-08 | 5.79e-06 | PASS |
| Box E (ordered-disjoint 12/8) | 0.01368877 | 0.00569028 | 0.00799853 | 0.01368881 | 4.43e-08 | 3.23e-06 | PASS |

## 2. 5D Adaptive Octree Recovery vs 4D Uniform Grid & 3D Trees (BHP Narrow Type II)

Evaluates BHP (`theta = 0.525`), `theta = 0.524`, and `theta = 0.520` with all `2^5 - 1 = 31` subproduct legality checks and recursive role-reversal recovery on discarded cells:

| theta | Type II Window | 3D Tree Net | 4D Uniform Net | 4D Adaptive Net | 5D Adaptive `[lo, hi]` | 5D Gain vs 4D Unif | 5D Gain vs 3D | Adaptive Leaves | Uniform Equiv | Cell Savings |
| ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 0.525 | [0.365, 0.635] | -2.530130 | -3.566982 | -2.222963 | [-2.213310, -2.213310] | +1.353673 | +0.316821 | 242 | 15,568 | 64.3x |
| 0.524 | [0.372, 0.628] | -2.673261 | -3.736346 | -2.350256 | [-2.340459, -2.340459] | +1.395886 | +0.332802 | 260 | 72,251 | 277.9x |
| 0.520 | [0.390, 0.610] | -3.351820 | -4.601733 | -2.996857 | [-2.967637, -2.967236] | +1.634096 | +0.384183 | 412 | 26,432 | 64.2x |

### Per-Dimension Adaptive Recovery Breakdown (BHP 5-Prime Regime)

| theta | 2D Gain | 3D Gain | 4D Gain | 5D Gain `[lo, hi]` | 5D Leaves | 5D Uniform Equiv | 5D Savings |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 0.525 | +1.539552 | +0.862716 | +0.307167 | [+0.009653, +0.009653] | 20 | 20 | 1.0x |
| 0.524 | +1.489301 | +0.901082 | +0.323005 | [+0.009797, +0.009798] | 31 | 24,020 | 774.8x |
| 0.520 | +1.335397 | +0.886321 | +0.354963 | [+0.029220, +0.029621] | 49 | 4,369 | 89.2x |

## 3. Standard Z3-Certified Short-Interval Regimes (`ShortIntervalZ3Checker`)

| Regime | theta | `alpha_I` | Type II Window | 2D Net | 3D Net | 4D Net | 5D Net `[lo, hi]` | Adaptive Leaves | Cell Savings |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Baker_Harman_Pintz_2001` | 0.525 | 0.150 | [0.220, 0.780] | 0.531065 | 0.531065 | 0.531065 | [0.531065, 0.531065] | 1 | 1.0x |
| `Baker_Harman_Pintz_2001` | 0.524 | 0.148 | [0.222, 0.778] | 0.503675 | 0.503675 | 0.503675 | [0.503675, 0.503675] | 1 | 1.0x |
| `Baker_Harman_Pintz_2001` | 0.520 | 0.140 | [0.230, 0.770] | 0.393021 | 0.393021 | 0.393021 | [0.393021, 0.393021] | 1 | 1.0x |
| `HeathBrown_Iwaniec_1979` | 0.525 | 0.100 | [0.270, 0.730] | -0.632330 | -0.342225 | -0.342225 | [-0.342225, -0.342225] | 32 | 64.3x |
| `HeathBrown_Iwaniec_1979` | 0.524 | 0.098 | [0.272, 0.728] | -0.697948 | -0.382981 | -0.382981 | [-0.382981, -0.382981] | 33 | 62.4x |
| `HeathBrown_Iwaniec_1979` | 0.520 | 0.090 | [0.280, 0.720] | -1.213404 | -0.650842 | -0.647908 | [-0.647908, -0.647908] | 40 | 33.8x |
