# Phase 16 Track 6: Exact Non-Rectangular Z3 BHP + Guth-Maynard 5D Octree LP Report

Wires Phase 15's **exact published non-rectangular large-value & mean-value oracle** (`bhp_exact_large_values.py` — zero linear-window approximation!) directly into the 5D Adaptive Boundary-Refining Buchstab Octree Column-Generation LP (`octree_colgen_5d.py`), certified with outward-rounded `mpmath.iv` 1D..5D enclosures, exact `Fraction` primal/dual Farkas verification (`certified_harman_lp.py`), and `HostileHarmanAuditor` (`lean_buchstab_audit.py`).

- Total exact-oracle search & certification runtime: `145.487s`

## 1. First 100% Theorem-Backed `theta*` (Exact Certified Binary Search)

| Regime | Status | Float `theta*` | Certified `theta*` | Crosses `< 0.525`? | Cert Net at `theta*` `[lo, hi]` | Z3 Calls | Farkas + Hostile Audit |
| :--- | :---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `BHP_2001_Watt` | Unconditional | 0.59844 | **0.60403** | NO | [0.006424, 0.113819] | 51 | PASS |
| `Guth_Maynard_2024` | Unconditional | 0.59844 | **0.60403** | NO | [0.006424, 0.113819] | 51 | PASS |
| `Density_Hypothesis` | Conditional | 0.59844 | **0.60243** | NO | [0.009696, 0.117154] | 36 | PASS |

## 2. Exact Evaluation at BHP World-Record Benchmark `theta = 21/40 = 0.525`

| Regime | `zd_ti` | `watt_ti2` | MVT Type II | Float Net | Certified Net `[lo, hi]` | Cols by Dim | Farkas + Hostile Audit |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `BHP_2001_Watt` | 0.00000 | 0.14375 | [0.475, 0.525] | -1.722668 | [-1.779414, -1.672092] | `{2: 3, 3: 47, 4: 1, 5: 0}` | PASS |
| `Guth_Maynard_2024` | 0.00000 | 0.14375 | [0.475, 0.525] | -1.722668 | [-1.779414, -1.672092] | `{2: 3, 3: 47, 4: 1, 5: 0}` | PASS |
| `Density_Hypothesis` | 0.05000 | 0.14375 | [0.475, 0.525] | -0.890295 | [-1.111425, -0.724285] | `{2: 21, 3: 19, 4: 1, 5: 0}` | PASS |

## 2b. Exact Theorem-Backed Guth-Maynard Separation (`theta = 57/100` & `58/100`)

Direct non-rectangular Z3 large-value separation (`Guth_Maynard_2024` Thm 1.1 strictly beats `BHP_2001_Watt` in the 3-factor zone around `(1/3, 1/3, 1/3)`):

| Regime | `theta` | Float Net | Certified Net `[lo, hi]` | Certified Lift vs `BHP_2001_Watt` | Z3 Calls | Farkas + Hostile Audit |
| :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| `BHP_2001_Watt` | `57/100` | -0.335565 | [-0.422155, -0.252313] | baseline | 117 | PASS |
| `Guth_Maynard_2024` | `57/100` | -0.251527 | [-0.347002, -0.151210] | **+0.075153** | 59 | PASS |
| `Density_Hypothesis` | `57/100` | -0.251527 | [-0.347002, -0.151210] | **+0.075153** | 59 | PASS |
| `BHP_2001_Watt` | `58/100` | -0.170945 | [-0.261610, -0.094507] | baseline | 91 | PASS |
| `Guth_Maynard_2024` | `58/100` | -0.160059 | [-0.252517, -0.073494] | **+0.009093** | 57 | PASS |
| `Density_Hypothesis` | `58/100` | -0.160059 | [-0.252517, -0.073494] | **+0.009093** | 57 | PASS |

## 3. Honest Mathematical Diagnosis (Model vs Exact Theorem Gap)

Under the **pure published large-value + Watt twisted 4th-moment oracle** (zero linear-window approximation), `Guth_Maynard_2024` strictly improves upon `BHP_2001_Watt` via Theorem 1.1 (`N^{18/5 - 4*sigma} + T*N^{12/5 - 4*sigma}`) and Theorem 1.2 (`A_max = 30/13`, `theta_ZD = 17/30`), and `Density_Hypothesis` achieves a strictly lower conditional ceiling (`A_max = 2`). However, **none** of the pure large-value + single-cofactor Watt regimes crosses `< 0.525` on its own: Baker-Harman-Pintz (2001) reaches `0.525` only by combining Watt's twisted 4th moment with additional Harman upper/lower Buchstab iterations, multi-variable Type I_2 / Type II trilinear mean-value decompositions, and Baker-Harman-Pintz Lemmas 7-12 (bilinear exponential sum estimates beyond pure Dirichlet-polynomial large-value level sets).

## 4. Parity-Wall Honesty Check at `theta = 1/2`

| Regime | `theta` | Certified Net `[lo, hi]` | `net_hi < 0`? | Prime Cert? | Farkas + Hostile Audit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BHP_2001_Watt` | `1/2` | [-5.110990, -4.926944] | YES | NO | PASS |
| `Guth_Maynard_2024` | `1/2` | [-5.110990, -4.926944] | YES | NO | PASS |
| `Density_Hypothesis` | `1/2` | [-5.110990, -4.926944] | YES | NO | PASS |
