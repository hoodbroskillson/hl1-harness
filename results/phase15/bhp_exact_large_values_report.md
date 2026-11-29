# Phase 15 Track C1: Exact Published Large-Value & Mean-Value Oracle (Closing the Phase 14 Model-vs-Theorem Gap)

## 1. Exact Published Theorems Encoded in `Fraction` + Z3 QF_LRA

For a Dirichlet polynomial $N(s) = \sum_{n \sim N} a_n n^{-s}$ ($N = T^\eta$, $T = x^{1-\theta}$) taking values $|N(\tfrac{1}{2}+it_r)| \ge N^{\sigma - 1/2}$ at $R$ $1$-well-spaced points $t_r \in [0, T]$:

| Theorem / Regime | Exact Published Bound on $R$ (up to $T^{o(1)}$) | Valid Domain | Zero-Density $A_{\max}$ |
| :--- | :--- | :--- | :-: |
| **MVT (Montgomery 1969)** | $N^{2-2\sigma} + T N^{1-2\sigma}$ | $\sigma \in [1/2, 1]$ | — |
| **Halász–Montgomery (1969)** | $N^{2-2\sigma}$ | $N^{4\sigma-2} \ge T$ | — |
| **Huxley (1972)** | $N^{2-2\sigma} + T N^{4-6\sigma}$ | $\sigma \in [1/2, 1]$ | $12/5$ ($\theta_{\mathrm{ZD}} = 7/12$) |
| **Heath-Brown (1979, Thm 1)** | $N^{2-2\sigma} + T^{2/3} N^{4 - \frac{16}{3}\sigma}$ | $\sigma > 3/4$ | $12/5$ |
| **Heath-Brown 12th Moment (1978)** | $N^{2-2\sigma} + T N^{10 - 13\sigma}$ | $\sigma > 6/7$ | $12/5$ |
| **Watt (1995, Thm 1) / BHP (2001)** | $\int_T^{2T} |M|^2 |\zeta|^4 dt \ll T^{1+o(1)}(1 + M^2 T^{-1/2})$ | $a \le \theta,\; b \le \frac{3\theta-1}{4},\; a+2b \le \frac{1+\theta}{2}$ | $12/5$ |
| **Guth–Maynard (2024, Thm 1.1 & 1.2)** | $N^{2-2\sigma} + N^{18/5-4\sigma} + T N^{12/5-4\sigma}$ | $\sigma \in [1/2, 1]$ | $30/13$ ($\theta_{\mathrm{ZD}} = 17/30$) |
| **Montgomery LVC / DH (Conditional)** | $N^{2-2\sigma} + T N^{2-4\sigma}$ | $\sigma \in [1/2, 1]$ | $2$ ($\theta_{\mathrm{ZD}} = 1/2$) |

## 2. Z3 Formal Theorem & Hierarchy Verification

- `hm_subsumed_by_huxley_on_domain`: **PASS**
- `huxley_dominates_mvt_above_three_quarters`: **PASS**
- `heath_brown_1979_strictly_beats_huxley_small_eta`: **PASS**
- `guth_maynard_thm11_beats_huxley_at_three_quarters`: **PASS**
- `guth_maynard_thm12_exact_derivation`: **PASS**
- `watt_1995_exact_type_i2_23_over_160`: **PASS**
- `exact_7_regime_nested_inclusion`: **PASS**
- `guth_maynard_strict_3factor_separation`: **PASS**
- `parity_honest_all_7_regimes`: **PASS**
- `all_verified`: **PASS**

## 3. Exact Theorem Coverage vs Phase 14 Linear-Model Coverage (2D–5D)

Evaluated on identical deterministic ordered $d$-prime Buchstab simplices ($0 < a_1 \le \dots \le a_d$, $a_1 + \dots + a_{d-1} + 2a_d \le 1$).
`Lin FP` = Phase 14 linear-model false positives (model claimed legal, exact theorems fail); `Exact New` = non-rectangular exact theorem unlocks missed by the Phase 14 linear model.

| Dim | $\theta$ | Regime | Exact Thm | Phase 14 Linear | Gap (`Exact - Lin`) | `Lin FP` | `Exact New` |
| :-: | :-: | :--- | --: | --: | --: | --: | --: |
| 2D | `0.525` | `MVT_classical` | ** 23.3%** |  23.3% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 2D | `0.525` | `BHP_2001_Watt` | ** 71.7%** |  75.8% | ` -4.2%` | `25.8%` | `21.7%` |
| 2D | `0.525` | `Guth_Maynard_2024` | ** 71.7%** |  78.3% | ` -6.7%` | `26.7%` | `20.0%` |
| 2D | `0.525` | `Density_Hypothesis_benchmark` | ** 88.3%** |  85.0% | `+  3.3%` | `10.8%` | `14.2%` |
| 2D | `0.550` | `MVT_classical` | ** 35.0%** |  37.5% | ` -2.5%` | ` 2.5%` | ` 0.0%` |
| 2D | `0.550` | `BHP_2001_Watt` | ** 87.5%** |  81.7% | `+  5.8%` | `12.5%` | `18.3%` |
| 2D | `0.550` | `Guth_Maynard_2024` | ** 89.2%** |  84.2% | `+  5.0%` | `10.8%` | `15.8%` |
| 2D | `0.550` | `Density_Hypothesis_benchmark` | ** 91.7%** |  88.3% | `+  3.3%` | ` 8.3%` | `11.7%` |
| 2D | `0.570` | `MVT_classical` | ** 46.7%** |  51.7% | ` -5.0%` | ` 5.0%` | ` 0.0%` |
| 2D | `0.570` | `BHP_2001_Watt` | ** 95.0%** |  87.5% | `+  7.5%` | ` 5.0%` | `12.5%` |
| 2D | `0.570` | `Guth_Maynard_2024` | ** 96.7%** |  88.3% | `+  8.3%` | ` 3.3%` | `11.7%` |
| 2D | `0.570` | `Density_Hypothesis_benchmark` | ** 96.7%** |  94.2% | `+  2.5%` | ` 3.3%` | ` 5.8%` |
| 2D | `0.585` | `MVT_classical` | ** 55.8%** |  62.5% | ` -6.7%` | ` 6.7%` | ` 0.0%` |
| 2D | `0.585` | `BHP_2001_Watt` | **100.0%** |  95.0% | `+  5.0%` | ` 0.0%` | ` 5.0%` |
| 2D | `0.585` | `Guth_Maynard_2024` | **100.0%** |  95.0% | `+  5.0%` | ` 0.0%` | ` 5.0%` |
| 2D | `0.585` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 3D | `0.525` | `MVT_classical` | ** 25.0%** |  25.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 3D | `0.525` | `BHP_2001_Watt` | ** 80.8%** |  75.8% | `+  5.0%` | `19.2%` | `24.2%` |
| 3D | `0.525` | `Guth_Maynard_2024` | ** 80.8%** |  76.7% | `+  4.2%` | `19.2%` | `23.3%` |
| 3D | `0.525` | `Density_Hypothesis_benchmark` | **100.0%** |  85.8% | `+ 14.2%` | ` 0.0%` | `14.2%` |
| 3D | `0.550` | `MVT_classical` | ** 38.3%** |  38.3% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 3D | `0.550` | `BHP_2001_Watt` | ** 93.3%** |  83.3% | `+ 10.0%` | ` 6.7%` | `16.7%` |
| 3D | `0.550` | `Guth_Maynard_2024` | ** 95.8%** |  85.8% | `+ 10.0%` | ` 4.2%` | `14.2%` |
| 3D | `0.550` | `Density_Hypothesis_benchmark` | **100.0%** |  89.2% | `+ 10.8%` | ` 0.0%` | `10.8%` |
| 3D | `0.570` | `MVT_classical` | ** 54.2%** |  55.8% | ` -1.7%` | ` 1.7%` | ` 0.0%` |
| 3D | `0.570` | `BHP_2001_Watt` | ** 99.2%** |  90.8% | `+  8.3%` | ` 0.8%` | ` 9.2%` |
| 3D | `0.570` | `Guth_Maynard_2024` | **100.0%** |  90.8% | `+  9.2%` | ` 0.0%` | ` 9.2%` |
| 3D | `0.570` | `Density_Hypothesis_benchmark` | **100.0%** |  96.7% | `+  3.3%` | ` 0.0%` | ` 3.3%` |
| 3D | `0.585` | `MVT_classical` | ** 58.3%** |  60.8% | ` -2.5%` | ` 2.5%` | ` 0.0%` |
| 3D | `0.585` | `BHP_2001_Watt` | **100.0%** |  94.2% | `+  5.8%` | ` 0.0%` | ` 5.8%` |
| 3D | `0.585` | `Guth_Maynard_2024` | **100.0%** |  95.8% | `+  4.2%` | ` 0.0%` | ` 4.2%` |
| 3D | `0.585` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 4D | `0.525` | `MVT_classical` | ** 52.5%** |  52.5% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 4D | `0.525` | `BHP_2001_Watt` | ** 85.8%** |  89.2% | ` -3.3%` | `14.2%` | `10.8%` |
| 4D | `0.525` | `Guth_Maynard_2024` | ** 86.7%** |  91.7% | ` -5.0%` | `13.3%` | ` 8.3%` |
| 4D | `0.525` | `Density_Hypothesis_benchmark` | **100.0%** |  95.0% | `+  5.0%` | ` 0.0%` | ` 5.0%` |
| 4D | `0.550` | `MVT_classical` | ** 75.0%** |  75.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 4D | `0.550` | `BHP_2001_Watt` | ** 95.8%** |  93.3% | `+  2.5%` | ` 4.2%` | ` 6.7%` |
| 4D | `0.550` | `Guth_Maynard_2024` | ** 98.3%** |  94.2% | `+  4.2%` | ` 1.7%` | ` 5.8%` |
| 4D | `0.550` | `Density_Hypothesis_benchmark` | **100.0%** |  98.3% | `+  1.7%` | ` 0.0%` | ` 1.7%` |
| 4D | `0.570` | `MVT_classical` | ** 81.7%** |  81.7% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 4D | `0.570` | `BHP_2001_Watt` | ** 99.2%** |  95.8% | `+  3.3%` | ` 0.8%` | ` 4.2%` |
| 4D | `0.570` | `Guth_Maynard_2024` | **100.0%** |  96.7% | `+  3.3%` | ` 0.0%` | ` 3.3%` |
| 4D | `0.570` | `Density_Hypothesis_benchmark` | **100.0%** |  99.2% | `+  0.8%` | ` 0.0%` | ` 0.8%` |
| 4D | `0.585` | `MVT_classical` | ** 83.3%** |  83.3% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 4D | `0.585` | `BHP_2001_Watt` | **100.0%** |  96.7% | `+  3.3%` | ` 0.0%` | ` 3.3%` |
| 4D | `0.585` | `Guth_Maynard_2024` | **100.0%** |  99.2% | `+  0.8%` | ` 0.0%` | ` 0.8%` |
| 4D | `0.585` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.525` | `MVT_classical` | ** 76.7%** |  76.7% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.525` | `BHP_2001_Watt` | ** 95.0%** |  95.0% | `+  0.0%` | ` 5.0%` | ` 5.0%` |
| 5D | `0.525` | `Guth_Maynard_2024` | ** 95.8%** |  95.0% | `+  0.8%` | ` 4.2%` | ` 5.0%` |
| 5D | `0.525` | `Density_Hypothesis_benchmark` | **100.0%** |  98.3% | `+  1.7%` | ` 0.0%` | ` 1.7%` |
| 5D | `0.550` | `MVT_classical` | ** 87.5%** |  88.3% | ` -0.8%` | ` 0.8%` | ` 0.0%` |
| 5D | `0.550` | `BHP_2001_Watt` | ** 99.2%** |  96.7% | `+  2.5%` | ` 0.8%` | ` 3.3%` |
| 5D | `0.550` | `Guth_Maynard_2024` | **100.0%** |  97.5% | `+  2.5%` | ` 0.0%` | ` 2.5%` |
| 5D | `0.550` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.570` | `MVT_classical` | ** 90.0%** |  90.8% | ` -0.8%` | ` 0.8%` | ` 0.0%` |
| 5D | `0.570` | `BHP_2001_Watt` | **100.0%** |  99.2% | `+  0.8%` | ` 0.0%` | ` 0.8%` |
| 5D | `0.570` | `Guth_Maynard_2024` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.570` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.585` | `MVT_classical` | ** 92.5%** |  93.3% | ` -0.8%` | ` 0.8%` | ` 0.0%` |
| 5D | `0.585` | `BHP_2001_Watt` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.585` | `Guth_Maynard_2024` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |
| 5D | `0.585` | `Density_Hypothesis_benchmark` | **100.0%** | 100.0% | `+  0.0%` | ` 0.0%` | ` 0.0%` |

## 4. Key Findings: Closing the Model-vs-Theorem Gap

- **Eliminated Linear-Model False Positives:** Across the 2D–5D sweep, Phase 14's rectangular linear-window approximation exhibited up to **`26.7%`** false positives (claiming points legal that fail the exact published large-value & Watt inequalities with explicit Z3 rational counterexamples $\vec{\sigma}^* \in [1/2, 1]^m$).
- **Genuine Non-Rectangular Unlocks:** Conversely, the exact non-rectangular Watt (1995) twisted fourth-moment polytope ($a \le \theta, b \le \frac{3\theta-1}{4}, a+2b \le \frac{1+\theta}{2}$) and exact multi-factor large-value level-set integration unlocked up to **`24.2%`** additional simplex volume missed by the Phase 14 linear model.
- **Exact Watt Type I$_2$ Threshold:** At $\theta = 21/40 = 0.525$, the exact Watt (1995) Type I$_2$ ceiling is $\frac{3\theta-1}{4} = \frac{23}{160} = 0.14375$ (replacing Phase 14's ad-hoc $0.15$).
- **Emergent Guth–Maynard (2024) Threshold:** Without hardcoding $17/30$ or $7/12$, the Z3 level-set solver proves that the canonical balanced 3-factor point $(1/3, 1/3, 1/3)$ fails Huxley (1972) and Heath-Brown (1979) at $\theta = 0.570$ (with explicit rational counterexample $\vec{\sigma}^*$) while **passing** Guth–Maynard (2024, Theorem 1.1) via exact QF_LRA `unsat`.
- **100% Parity-Honest & Counterexample-Auditable:** Every regime collapses to `False` at $\theta \le 1/2$, and every `False` verdict exports an exact rational counterexample $\vec{\sigma}^* \in [1/2, 1]^m$.

- **Exact `BHP_2001_Watt` coverage at $\theta = 0.525$:** 2D=71.7%, 3D=80.8%, 4D=85.8%, 5D=95.0%.
- **Exact `Guth_Maynard_2024` coverage at $\theta = 0.570$:** 2D=96.7%, 3D=100.0%, 4D=100.0%, 5D=100.0%.
