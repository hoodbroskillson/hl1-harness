# Phase 15 Track C3: Certified Guth–Maynard Goldbach Exceptional Set & Sharper Chen $p + 2 = P_2$ 4D Harman LP Report

This report couples:
1. **Exact Rational Zero-Density Engine (`zero_density_antedb.py`)** + **Z3 Goldbach Checker & FFT Circle-Method Lab (`goldbach_exceptional.py`)**, and
2. **Outward-Rounded `mpmath.iv` + Exact Rational (`Fraction`) Primal/Dual 4D Harman LP (`certified_harman_lp.py`)**.

---

## 1. Exact Rational + Z3-Certified Goldbach Exceptional-Set Bounds $E(X) \ll X^{\Delta}$

Comparing Pintz's unconditional regime ($A = 12/5$), Guth–Maynard (2024) transfer ($A_{\max} = 30/13$ at $\sigma^* = 7/10$, explicitly flagged as conditional on transferring $A(\sigma) = 15/(5\sigma + 3)$ from $\zeta(s)$ to Dirichlet $L$-functions $N^*(\sigma, Q, T)$), the conditional Density Hypothesis ($A = 2$), and GRH ($\Delta = 0$):

| Regime | Status | $A_{\max}$ | Peak $\sigma^*$ | Bridge $\Delta_G$ | Conservative Pintz–DH $\Delta$ | $\Delta_G - 18/25$ | Z3 Bridge | UNSAT Barrier Probe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pintz_2018_2023` | `unconditional` | `12/5` (2.40000) | `3/4` | `18/25` (0.720000) | `18/25` (0.720000) | `0` (+0.000000) | `PASS` | PASS (`<= 71/100` UNSAT) |
| `Guth_Maynard_2024_Transfer` | `conditional_dirichlet_transfer` | `30/13` (2.30769) | `7/10` | `87/130` (0.669231) | `453/650` (0.696923) | `-33/650` (-0.050769) | `PASS` | PASS (`<= 2/3` UNSAT) |
| `Density_Hypothesis` | `conditional_DH` | `2` (2.00000) | `1/2` | `1/2` (0.500000) | `31/50` (0.620000) | `-11/50` (-0.220000) | `PASS` | PASS (`<= 49/100` UNSAT) |
| `GRH` | `conditional_GRH` | `2` (2.00000) | `1/2` | `0` (0.000000) | — | `-18/25` (-0.720000) | `PASS` | PASS (`<= -1/100` UNSAT) |

### Zero-Density Envelope Dominance & FFT Circle-Method Cross-Check

- **Envelope Dominance Checks**: `{'GM_dominates_Huxley': True, 'Modern_dominates_GM': True, 'DH_Amax_strictly_below_Modern': True, 'Modern_beats_DH_at_sigma_1': True, 'GM_equals_Modern_Amax': True}` (all `True`).
- **FFT Circle-Method Lab (`X = 2,048`, `Q = 8`, `delta = 6.0`)**: `von_mangoldt` has `0` empirical exceptions (max Parseval error `1.36e-12`, major/HL ratio `0.9896`), while zero-prime `parity_even` exhibits illusion ratio `0.9036x`.

---

## 2. Sharper Certified Lower Bounds on Chen's Constant $C_{\mathrm{Chen}}$ ($p + 2 = P_2$)

Normalized to the Hardy–Littlewood density $2 C_2 X / (\log X)^2$ (matching `harman_sieve.py` and `certified_harman_lp.py`), every bound below is doubly certified via outward-rounded `mpmath.iv` Buchstab enclosures and exact `Fraction` primal (`A_pack x_rat <= 1`) / dual Farkas (`A^T y_rat >= c_hi`) weak-duality verification:

| Configuration | Dispersion Regime | $\theta$ | $\alpha$ | Phase 12 Baseline `lo` | **Phase 15 Certified `[lo, hi]`** | Gain vs Ph12 | Duality Gap | Float LP | Primal / Dual |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `BV_classical_sharpened` | `unconditional_BV` | 0.50 | 0.170 | 0.20806 | **`[0.371236, 0.483314]`** | **+0.16318** | 0.00000 | 0.427275 | `PASS / PASS` |
| `BFI_bilinear_sharpened` | `BFI_bilinear` | 0.52 | 0.140 | 1.08357 | **`[1.323757, 1.648746]`** | **+0.24019** | 0.12280 | 1.509877 | `PASS / PASS` |
| `Maynard_AP_055_sharpened` | `Maynard_trilinear_AP` | 0.55 | 0.145 | 1.11440 | **`[1.400298, 1.693932]`** | **+0.28590** | 0.11053 | 1.568829 | `PASS / PASS` |
| `Maynard_AP_059_pushed` | `Maynard_trilinear_AP` | 0.59 | 0.165 | — | **`[1.478470, 1.671000]`** | new | 0.06887 | 1.585464 | `PASS / PASS` |

### Twin Primes Parity-Barrier Dual Audit

- Regime `Maynard_trilinear_AP` at $\theta = 0.55$, $\alpha = 0.080$: certified net in `[-2.034458, -1.049031]` (exact dual upper bound `certified_net_hi < 0`, `parity_barrier_certified = True`, `primal_verified = True`, `dual_verified = True`).

---

## 3. Key Diagnostics

- Goldbach Exceptional Set: Pintz unconditional Delta = 18/25 (0.720000) -> Guth-Maynard transfer Delta = 87/130 (0.669231, exact saving -33/650; conservative Pintz-DH slope 453/650) -> Density Hypothesis Delta = 1/2 (0.500000).
- Classical BV Chen Constant (theta=0.50, alpha=0.170): sharpened certified C_Chen >= 0.371236 (vs Phase 12 baseline 0.208060, gain +0.163176).
- Peak Certified Chen Constant (Maynard_AP_059_pushed, Maynard_trilinear_AP at theta=0.59, alpha=0.165): C_Chen in [1.478470, 1.671000] (duality gap 0.06887, exact Fraction primal/dual PASS).
- Parity-Barrier Honesty: Twin Primes dual upper bound certified_net_hi = -1.049031 < 0.
- Total certified pipeline runtime: `7.21s`.
