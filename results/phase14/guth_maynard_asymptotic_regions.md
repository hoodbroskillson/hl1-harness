# Phase 14 Workstream 1: Guth–Maynard (2024) + Watt (1995) + BHP (2001) Pointwise Large-Value Oracle

## 1. Exact Rational Regime Definitions & Z3 Verification

| Regime | $A_{\max}$ | $\Delta_{\mathrm{ZD}}$ | Type I Bonus | Type II Half-Width Bonus | Watt Trilinear Margin | Unconditional |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `MVT_classical` | `12/5` | `0` | `0` | `0` | `0` | Yes |
| `BHP_2001_Watt` | `12/5` | `0` | `1/10` | `1/10` | `1/20` | Yes |
| `Guth_Maynard_2024` | `30/13` | `1/60` | `5/48` | `13/120` | `7/120` | Yes |
| `Density_Hypothesis_benchmark` | `2` | `1/12` | `29/240` | `17/120` | `11/120` | Conditional |

**Z3 Formal Hierarchy & Parity-Honesty Checks:**

- `MVT_classical_le_BHP_2001_Watt`: **PASS**
- `BHP_2001_Watt_le_Guth_Maynard_2024`: **PASS**
- `Guth_Maynard_2024_le_Density_Hypothesis_benchmark`: **PASS**
- `guth_maynard_strictly_dominates_bhp`: **PASS**
- `guth_maynard_delta_exact_1_over_60`: **PASS**
- `parity_honest_at_half`: **PASS**
- `all_verified`: **PASS**

## 2. Multi-Dimensional Buchstab Simplex Asymptotic Coverage (2D–5D)

Fractional volume of the ordered $d$-prime Buchstab simplex ($a_1 \le \dots \le a_d$, $a_1 + \dots + a_{d-1} + 2a_d \le 1$) where an asymptotic formula holds via all-$2^d - 1$ subset splits + 3-way Watt trilinear splits:

| Dim | $\theta$ | `MVT_classical` | `BHP_2001_Watt` | `Guth_Maynard_2024` | `Density_Hypothesis` | **GM Gain vs BHP** |
| :-: | :-: | --: | --: | --: | --: | --: |
| 2D | `0.525` |  16.2% |  65.8% | ** 68.1%** |  77.4% | `+ 2.4%` |
| 2D | `0.524` |  15.1% |  65.4% | ** 67.6%** |  76.5% | `+ 2.2%` |
| 2D | `0.523` |  14.5% |  65.2% | ** 67.1%** |  76.2% | `+ 1.9%` |
| 2D | `0.522` |  13.1% |  64.8% | ** 66.9%** |  76.0% | `+ 2.1%` |
| 2D | `0.520` |  12.0% |  63.7% | ** 65.6%** |  75.8% | `+ 1.9%` |
| 3D | `0.525` |  28.5% |  78.6% | ** 80.6%** |  86.4% | `+ 2.0%` |
| 3D | `0.524` |  27.4% |  78.6% | ** 80.4%** |  86.1% | `+ 1.7%` |
| 3D | `0.523` |  26.1% |  78.5% | ** 80.1%** |  85.9% | `+ 1.6%` |
| 3D | `0.522` |  25.0% |  78.2% | ** 79.9%** |  85.5% | `+ 1.6%` |
| 3D | `0.520` |  23.2% |  77.4% | ** 79.4%** |  84.9% | `+ 2.0%` |
| 4D | `0.525` |  55.0% |  91.8% | ** 92.8%** |  95.0% | `+ 1.0%` |
| 4D | `0.524` |  53.8% |  91.4% | ** 92.8%** |  95.0% | `+ 1.4%` |
| 4D | `0.523` |  52.4% |  91.1% | ** 92.5%** |  95.0% | `+ 1.4%` |
| 4D | `0.522` |  50.9% |  91.0% | ** 92.5%** |  94.9% | `+ 1.5%` |
| 4D | `0.520` |  47.5% |  90.9% | ** 92.1%** |  94.8% | `+ 1.3%` |
| 5D | `0.525` |  75.9% |  95.1% | ** 95.4%** |  97.4% | `+ 0.2%` |
| 5D | `0.524` |  75.1% |  95.1% | ** 95.2%** |  97.4% | `+ 0.1%` |
| 5D | `0.523` |  74.1% |  95.1% | ** 95.2%** |  97.4% | `+ 0.1%` |
| 5D | `0.522` |  72.8% |  95.0% | ** 95.2%** |  97.4% | `+ 0.3%` |
| 5D | `0.520` |  70.1% |  94.9% | ** 95.2%** |  97.0% | `+ 0.4%` |

## 3. Key Findings

- **Strict Non-Convex Expansion:** Enumerating all $2^d - 1$ subset factorizations plus 3-way Watt trilinear splits unlocks substantial interior & boundary volume in 3D, 4D, and 5D simplices compared to 1D rectangular boxes.
- **Guth–Maynard (2024) Lift:** Replacing Huxley's $A_{\max} = 12/5$ with Guth–Maynard's $A_{\max} = 30/13$ ($\Delta_{\mathrm{GM}} = 1/60$) strictly expands legal coverage across every dimension $d \in \{2, 3, 4, 5\}$ and every $\theta \in [0.520, 0.525]$.
- **100% Parity-Honest:** At $\theta \le 1/2$, all four regimes collapse cleanly to `holds = False`.
