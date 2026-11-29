# Phase 9 Workstream 5: 3D Harman Buchstab Trees & Obstruction-Driven Discovery Report

## 1. Fast Vectorized 3D Buchstab Quadrature Verification

The 3D Buchstab density integral over ordered triple-factor regions $a_1 \le a_2 \le a_3$, $a_1 + a_2 + 2a_3 \le 1$ is:

$$I_3(R) = \iiint_{R} \frac{\omega\!\left(\frac{1 - a_1 - a_2 - a_3}{a_3}\right)}{a_1 \, a_2 \, a_3^2} \, da_3 \, da_2 \, da_1$$

Normalized identically to `integrate_buchstab_1d` and `integrate_buchstab_2d` so that the exact Buchstab recursion identity $I_2(R_{12}) = I_{2,\text{3-prime}}(R_{12}) + I_3(R_{12} \times [a_2, (1-a_1-a_2)/2])$ holds.

| Check | Gauss-Legendre (`n=16`) | Reference Value | Absolute Error | Elapsed (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Buchstab Recursion (`[0.10, 0.14] x [0.15, 0.22]`) | 0.21600213 | 0.21600211 | 2.64e-08 | 3.50 |
| `scipy.integrate.tplquad` (`[0.10,0.13]x[0.14,0.18]x[0.19,0.28]`) | 0.06171327 | 0.06171328 | 1.05e-08 | 0.19 |

## 2. Twin Primes (Parity-Honest Buchstab Deficit): 3D Lift over 2D

Every 3D `role_reversal_gain` box is strictly disjoint from all 2D gains in $(a_1, a_2)$-projection and has at least one of the 7 non-empty subproducts $\{a_1, a_2, a_3, a_1+a_2, a_1+a_3, a_2+a_3, a_1+a_2+a_3\}$ contained inside the Z3-certified Type II window $[t_{\min}, t_{\max}]$. All results respect Selberg's parity barrier (`net_lower_bound < 0`).

| Dispersion Regime | $\theta$ | $\alpha_0$ | Z3 Type II Window | 2D Baseline LB | 3D Tree LB | **3D Lift** | 3D Boxes | Legal |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `BFI_bilinear` | 0.55000 | 0.08 | [0.2000, 0.3500] | -2.260374 | -2.080607 | **+0.179767** | 299 | True |
| `BFI_bilinear` | 0.56000 | 0.08 | [0.2400, 0.3200] | -3.553386 | -3.179609 | **+0.373777** | 214 | True |
| `Polymath8a_TypeI_II_III` | 0.52333 | 0.08 | [0.2733, 0.4533] | -2.762510 | -2.031025 | **+0.731486** | 325 | True |
| `Maynard_trilinear_AP` | 0.60000 | 0.08 | [0.0000, 0.4000] | -1.442354 | -1.442354 | **+0.000000** | 0 | True |

## 3. Chen $p + 2 = P_2$: 3D Role-Reversal Lift over 2D

Evaluated on the extended 2D switching-loss box $[\alpha_0, 1/3] \times [\alpha_0, 0.5]$ (weight $-2.0$) with strictly disjoint 2D and 3D role-reversal gains (weight $\le +1.0$).

| Dispersion Regime | $\theta$ | $\alpha_0$ | Z3 Type II Window | 2D Baseline LB | 3D Tree LB | **3D Lift** | 3D Boxes | Legal |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `BFI_bilinear` | 0.55000 | 0.08 | [0.2000, 0.3500] | -0.038228 | 0.141539 | **+0.179767** | 299 | True |
| `BFI_bilinear` | 0.56000 | 0.08 | [0.2400, 0.3200] | -1.331240 | -0.957463 | **+0.373777** | 214 | True |
| `Polymath8a_TypeI_II_III` | 0.52333 | 0.08 | [0.2733, 0.4533] | -0.540365 | 0.191121 | **+0.731486** | 325 | True |
| `Maynard_trilinear_AP` | 0.60000 | 0.08 | [0.0000, 0.4000] | 0.779792 | 0.779792 | **+0.000000** | 0 | True |

## 4. Primes in Short Intervals $[x, x + x^\theta]$ ($\theta = 0.525, 0.535, 0.550$)

Coupled to `ShortIntervalZ3Checker`. Strictly 3D-only lift over the *optimal* 2D baseline occurs whenever $2 \alpha_I < m_1$ (where pairs $(a_1, a_2)$ with $a_1 + a_2 < m_1$ miss every 2D subproduct, yet triple-factor subproducts $a_1+a_2+a_3$, $a_2+a_3$, $a_3$ land inside $[m_1, m_2]$). Lift over the Phase-8 *canonical* 2D baseline is also shown.

| Regime | $\theta$ | $\alpha_I$ | Z3 Type II Strip | Canonical 2D LB | Optimal 2D LB | 3D Tree LB | **3D Lift (vs Opt 2D)** | Lift (vs Canon 2D) | 3D Boxes |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Baker_Harman_Pintz_2001` | 0.525 | 0.1500 | [0.2200, 0.7800] | 0.023217 | 0.531065 | 0.531065 | **+0.000000** | +0.507848 | 0 |
| `Baker_Harman_Pintz_2001` | 0.535 | 0.1700 | [0.2000, 0.8000] | 0.543731 | 0.800667 | 0.800667 | **+0.000000** | +0.256936 | 0 |
| `Baker_Harman_Pintz_2001` | 0.550 | 0.2000 | [0.1700, 0.8300] | 1.000000 | 1.000000 | 1.000000 | **+0.000000** | +0.000000 | 0 |
| `Watt_Harman_1995` | 0.525 | 0.1300 | [0.2400, 0.7600] | -0.433170 | 0.251721 | 0.251721 | **+0.000000** | +0.684891 | 0 |
| `Watt_Harman_1995` | 0.535 | 0.1500 | [0.2200, 0.7800] | 0.023217 | 0.531065 | 0.531065 | **+0.000000** | +0.507848 | 0 |
| `Watt_Harman_1995` | 0.550 | 0.1800 | [0.1900, 0.8100] | 0.840212 | 0.933663 | 0.933663 | **+0.000000** | +0.093451 | 0 |
| `HeathBrown_Iwaniec_1979` | 0.525 | 0.1000 | [0.2700, 0.7300] | -1.904853 | -0.631217 | -0.402157 | **+0.229060** | +1.502696 | 253 |
| `HeathBrown_Iwaniec_1979` | 0.535 | 0.1200 | [0.2500, 0.7500] | -0.744152 | 0.091970 | 0.096766 | **+0.004796** | +0.840918 | 247 |
| `HeathBrown_Iwaniec_1979` | 0.550 | 0.1500 | [0.2200, 0.7800] | 0.023217 | 0.531065 | 0.531065 | **+0.000000** | +0.507848 | 0 |

## 5. `ObstructionGraph` Discovery Loop Telemetry

- **Total Nodes**: 71 (`goal`: 1, `hypothesis`: 35, `obstruction`: 21, `witness`: 14)
- **Total Edges**: 70 (`decomposed_to`: 35, `blocked_by`: 21, `certified_by`: 14)
- **Failed Claim Fingerprints Cached**: 21
- **Obstruction Categories**:
  - `harman_3d_overlap_2d`: 12
  - `harman_3d_saturated_by_2d`: 4
  - `harman_3d_suboptimal_partition`: 3
  - `harman_3d_illegal_subproduct`: 2
