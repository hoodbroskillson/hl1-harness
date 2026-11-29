# Phase 14 Workstream 4: Guth–Maynard (2024) Zero-Density & ANTEDB+ Exact Rational Deduction Cascade

## 1. Exact Rational Zero-Density Axiom Base (`LITERATURE_ZD_BOUNDS`)

For $N(\sigma, T) \ll T^{A(\sigma)(1 - \sigma) + o(1)}$ on $\sigma \in [1/2, 1]$:

| Bound | Formula $A(\sigma)$ | Valid Domain | $A(\sigma_{\min})$ | $A(\sigma_{\max})$ | Citation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Ingham_1940` | `3 / (2 - sigma)` | $[1/2, 1]$ | `2` | `3` | A. E. Ingham (1940), Q. J. Math. Oxford 11, 291-292 |
| `Huxley_1972` | `3 / (3*sigma - 1)` | $[3/4, 1]$ | `12/5` | `3/2` | M. N. Huxley (1972), Invent. Math. 15, 164-170 |
| `Guth_Maynard_2024` | `15 / (5*sigma + 3)` | $[7/10, 1]$ | `30/13` | `15/8` | L. Guth & J. Maynard (2024), arXiv:2405.20552, Theorem 1.1 |
| `Jutila_1977` | `2` | $[11/14, 1]$ | `2` | `2` | M. Jutila (1977), Acta Arith. 32, 55-62 |
| `HeathBrown_1979` | `9 / (7*sigma - 1)` | $[11/14, 1]$ | `2` | `3/2` | D. R. Heath-Brown (1979), J. London Math. Soc. (2) 19, 221-232 |
| `Bourgain_2000` | `2` | $[25/32, 1]$ | `2` | `2` | J. Bourgain (2000), Int. Math. Res. Not. 2000(3), 133-146 |
| `Density_Hypothesis` | `2` | $[1/2, 1]$ | `2` | `2` | Density Hypothesis (conditional: N(sigma, T) << T^{2(1-sigma)+o(1)}) |

### Exact Rational Intersection Identities

- **Ingham $\cap$ Guth–Maynard** at $\sigma = 7/10$: $A_{\mathrm{Ingham}}(7/10) = A_{\mathrm{GM}}(7/10) = 30/13$ (2.30769231), exact match: `True`.
- **Guth–Maynard $\cap$ Huxley** at $\sigma = 4/5$: $A_{\mathrm{GM}}(4/5) = A_{\mathrm{Huxley}}(4/5) = 15/7$ (2.14285714), exact match: `True`.
- **Ingham $\cap$ Huxley** (classical peak) at $\sigma = 3/4$: $A_{\mathrm{Ingham}}(3/4) = A_{\mathrm{Huxley}}(3/4) = 12/5$ (2.40000000).

## 2. Exact Downward Deduction Cascade

| Envelope | $A_{\max}$ | Peak $\sigma^*$ | $\theta_{\mathrm{ZD}} = 1 - 1/A_{\max}$ | $\theta_{\mathrm{aa}} = 1 - 2/A_{\max}$ | $\delta_{\mathrm{TypeII}}(21/40)$ | Goldbach $\delta_G$ | $\sup_{[25/32,1]} A^*$ | Mean $\bar{A}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ingham+Huxley` | `12/5` (2.40000) | `3/4` | `7/12` (0.583333) | `1/6` (0.166667) | `43/200` (0.215000) | `18/25` (0.720000) | `96/43` | 2.033937 |
| `Ingham+Guth_Maynard+Huxley` | `30/13` (2.30769) | `7/10` | `17/30` (0.566667) | `2/15` (0.133333) | `47/208` (0.225962) | `87/130` (0.669231) | `480/221` | 2.016603 |
| `Ingham+Guth_Maynard+Bourgain` | `30/13` (2.30769) | `7/10` | `17/30` (0.566667) | `2/15` (0.133333) | `47/208` (0.225962) | `87/130` (0.669231) | `2` | 2.084584 |
| `Modern_Unconditional` | `30/13` (2.30769) | `7/10` | `17/30` (0.566667) | `2/15` (0.133333) | `47/208` (0.225962) | `87/130` (0.669231) | `2` | 1.979964 |
| `Density_Hypothesis` | `2` (2.00000) | `1/2` | `1/2` (0.500000) | `0` (0.000000) | `21/80` (0.262500) | `1/2` (0.500000) | `2` | 2.000000 |

## 3. Exact Guth–Maynard (2024) Improvements over Classical Huxley (1972)

- **Global Zero-Density Peak $A_{\max}$**: `12/5` (2.400000) $\to$ `30/13` (2.307692), exact drop `-6/65` (-0.092308).
- **Short-Interval Prime Gap $\theta_{\mathrm{ZD}}$**: `7/12` (0.583333) $\to$ `17/30` (0.566667), exact change `-1/60` (-0.016667).
- **Almost-All Short Intervals $\theta_{\mathrm{aa}}$**: `1/6` (0.166667) $\to$ `2/15` (0.133333), exact change `-1/30` (-0.033333).
- **Inscribed Type II Bilinear Half-Width at BHP $\theta = 21/40$**: `43/200` (0.215000) $\to$ `47/208` (0.225962), exact expansion `+57/5200` (+0.010962).
- **Goldbach Exceptional Set Bridge $\delta_G$**: `18/25` (0.720000) $\to$ `87/130` (0.669231), exact change `-33/650` (-0.050769) *(conditional on transferring Guth–Maynard's $A_{\max} = 30/13$ to Dirichlet $L$-functions $N^*(\sigma, Q, T)$)*.

## 4. Piecewise-Exact Envelope Breakpoints

### `Ingham+Huxley`

| Subinterval | Winning Bound | Formula | $A(\sigma_{\mathrm{lo}})$ | $A(\sigma_{\mathrm{hi}})$ |
| :---: | :--- | :---: | :---: | :---: |
| $[1/2, 3/4]$ | `Ingham_1940` | `3 / (2 - sigma)` | `2` | `12/5` |
| $[3/4, 1]$ | `Huxley_1972` | `3 / (3*sigma - 1)` | `12/5` | `3/2` |

### `Ingham+Guth_Maynard+Huxley`

| Subinterval | Winning Bound | Formula | $A(\sigma_{\mathrm{lo}})$ | $A(\sigma_{\mathrm{hi}})$ |
| :---: | :--- | :---: | :---: | :---: |
| $[1/2, 7/10]$ | `Ingham_1940` | `3 / (2 - sigma)` | `2` | `30/13` |
| $[7/10, 4/5]$ | `Guth_Maynard_2024` | `15 / (5*sigma + 3)` | `30/13` | `15/7` |
| $[4/5, 1]$ | `Huxley_1972` | `3 / (3*sigma - 1)` | `15/7` | `3/2` |

### `Ingham+Guth_Maynard+Bourgain`

| Subinterval | Winning Bound | Formula | $A(\sigma_{\mathrm{lo}})$ | $A(\sigma_{\mathrm{hi}})$ |
| :---: | :--- | :---: | :---: | :---: |
| $[1/2, 7/10]$ | `Ingham_1940` | `3 / (2 - sigma)` | `2` | `30/13` |
| $[7/10, 25/32]$ | `Guth_Maynard_2024` | `15 / (5*sigma + 3)` | `30/13` | `480/221` |
| $[25/32, 9/10]$ | `Bourgain_2000` | `2` | `2` | `2` |
| $[9/10, 1]$ | `Guth_Maynard_2024` | `15 / (5*sigma + 3)` | `2` | `15/8` |

### `Modern_Unconditional`

| Subinterval | Winning Bound | Formula | $A(\sigma_{\mathrm{lo}})$ | $A(\sigma_{\mathrm{hi}})$ |
| :---: | :--- | :---: | :---: | :---: |
| $[1/2, 7/10]$ | `Ingham_1940` | `3 / (2 - sigma)` | `2` | `30/13` |
| $[7/10, 25/32]$ | `Guth_Maynard_2024` | `15 / (5*sigma + 3)` | `30/13` | `480/221` |
| $[25/32, 11/14]$ | `Bourgain_2000` | `2` | `2` | `2` |
| $[11/14, 1]$ | `HeathBrown_1979` | `9 / (7*sigma - 1)` | `2` | `3/2` |

### `Density_Hypothesis`

| Subinterval | Winning Bound | Formula | $A(\sigma_{\mathrm{lo}})$ | $A(\sigma_{\mathrm{hi}})$ |
| :---: | :--- | :---: | :---: | :---: |
| $[1/2, 1]$ | `Density_Hypothesis` | `2` | `2` | `2` |

## 5. Exact Pointwise Dominance Matrix ($A^*_{\mathrm{row}}(\sigma) \le A^*_{\mathrm{col}}(\sigma)$ for all $\sigma \in [1/2, 1]$)

| Row $\le$ Col | `Ingham+Huxley` | `Ingham+Guth_Maynard+Huxley` | `Ingham+Guth_Maynard+Bourgain` | `Modern_Unconditional` | `Density_Hypothesis` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ingham+Huxley` | YES | no | no | no | no |
| `Ingham+Guth_Maynard+Huxley` | YES | YES | no | no | no |
| `Ingham+Guth_Maynard+Bourgain` | no | no | YES | no | no |
| `Modern_Unconditional` | YES | YES | YES | YES | no |
| `Density_Hypothesis` | no | no | no | no | YES |
