# Phase 15 Track E2: Cold-Start Zero-Shared-Code Hostile Referee Audit Report

- **Overall Verdict:** **PASS**
- **Referee Script:** `scripts/cold_start_referee.py` (ZERO imports from `hl1_harness`)
- **AST Self-Audit Imported Modules:** `__future__, argparse, ast, dataclasses, fractions, hashlib, json, mpmath, pathlib, re, sys, time, typing`
- **Forbidden Imports / Dynamic Imports:** `0` / `0`
- **Interval Precision:** `mpmath.iv` at `50` decimal digits
- **Total Wall-Clock Runtime:** `0.2749s`

---

## Summary Matrix

| Audit Pillar | Target / Claim | Independent Cold-Start Result | Verdict |
|:---|:---|:---|:---:|
| **0. Zero-Shared-Code** | Zero imports from `hl1_harness` | `forbidden_imports=[]`, `dynamic_import_calls=[]` | **PASS** |
| **1a. Full Tuple** | `tuple-3409.txt` (`k=3,409`, `D=30,634`, 479 primes) | `k=3409`, `D=30634`, `479` primes, `0` blocking | **PASS** |
| **1b. Subtuple `[0:3408]`** | `tuple-3409[0:3408]` (`k=3,408`, `D=30,628`, 479 primes) | `k=3408`, `D=30628`, `479` primes, `0` blocking | **PASS** |
| **2a. 20,232 Barrier** | Classical BV standard-simplex (`k >= 2,973`, `D >= 20,232`) | `M_max(2972).b < 8 < M_max(2973).a`, chain `= 20232` | **PASS** |
| **2b. 10,000 Barrier** | `k_max = 1,498` (tightened) / `1,507` (MIT), `theta_min >= 0.546689` | `k_max=1498`, `theta_min.a = 0.5466892787` | **PASS** |
| **3. Guth–Maynard Identities** | Exact `30/13 -> 17/30`, `15/7`, `2/15`, `1/60`, `47/208` | `19/19` exact `Fraction` identities verified | **PASS** |
| **4. Lean 4 Hygiene Audit** | Zero `sorry`/`axiom`/`native_decide` across ALL `results/**/*.lean` | `35` files, `3126` lines, `0` violations | **PASS** |

---

## 1. Raw Admissible Tuple Re-Verification (`tuple-3409.txt`)

- **Source file:** `results/classical-bv-30634/tuple-3409.txt`
- **SHA-256:** `70cd1d0fc40744de0ed6d9b965bf2871bf7cbfb56aa48fc0ec93cc849fc29b8a`
- **Full tuple (`k = 3409`):** range `[0, 30634]`, diameter **`30634`**, strictly increasing = `True`, all `479` primes $\le 3,409$ (max prime `3407`) checked, blocking primes = `[]`, minimum avoided residues = `1`.
- **Prefix subtuple `[0:3408]` (`k = 3408`):** range `[0, 30628]`, diameter **`30628`**, strictly increasing = `True`, all `479` primes $\le 3,408$ checked, blocking primes = `[]`.

---

## 2. Independent `mpmath.iv` Barrier Verification (`20,232` and `10,000`)

### 2A. Classical Bombieri–Vinogradov Standard-Simplex Barrier (`20,232`)

- Polymath8b Corollary 37 cap $M_{\max}(k) = \frac{k \ln k}{k - 1}$ in 50-dps outward-rounded `mpmath.iv`:
  - $M_{\max}(2972) \in [7.99968208890928,\; 7.99968208890928] < 8$ (`True`)
  - $M_{\max}(2973) \in [8.00001771358457,\; 8.00001771358457] > 8$ (`True`)
- Explicit MIT block chain at $k = 2,973$ ($m = 2,972$ gaps): `6*H(341) + 2*H(342) + 1*H(251) = 6*2322 + 2*2328 + 1644 = 20232` (DP bound = `20232`).
- Enlarged-simplex minimum $\epsilon$ at $k = 2,305$: $\epsilon_{\min} \ge 0.032764910711 > 0.0327649$ (`True`).

### 2B. The `10,000` Barrier (`k_max = 1,498`, `theta_min >= 0.546689`)

- Exhaustive elementary proofs: $H(2) = 2$ (`True`), $H(3) = 6$ (`True`).

| Block Basis | $k_{\max}(10{,}000)$ | Witness at $k_{\max}+1$ | $M_{\max}$ (upper) | $\theta_{\min}$ (lower) | $\epsilon_{\min}(\theta=0.50)$ | $\epsilon_{\min}(\theta=0.525)$ |
|:---|---:|:---|---:|---:|---:|---:|
| MIT + parity | **1507** | `{341: 4, 50: 3}` $\to$ `10026` | `7.322735346` | **`0.546243966`** | `0.092487932` | `0.040464697` |
| MIT + $H(3)=6$ | **1498** | `{342: 4, 105: 1, 3: 15}` $\to$ `10002` | `7.316770523` | **`0.546689278`** | `0.093378557` | `0.041312911` |

---

## 3. Exact Rational Guth–Maynard (2024) Zero-Density Identities

| Identity | Exact Verified Value | Status |
|:---|:---:|:---:|
| `A_Ingham(7/10) == 30/13` | exact `Fraction` | **PASS** |
| `A_GM(7/10) == 30/13` | exact `Fraction` | **PASS** |
| `A_GM(4/5) == 15/7` | exact `Fraction` | **PASS** |
| `A_Huxley(4/5) == 15/7` | exact `Fraction` | **PASS** |
| `A_Ingham(3/4) == A_Huxley(3/4) == 12/5` | exact `Fraction` | **PASS** |
| `A_GM(25/32) == 480/221` | exact `Fraction` | **PASS** |
| `A_GM(9/10) == 2` | exact `Fraction` | **PASS** |
| `A_HB(11/14) == 2` | exact `Fraction` | **PASS** |
| `theta_ZD_classical == 7/12` | exact `Fraction` | **PASS** |
| `theta_ZD_GM == 17/30` | exact `Fraction` | **PASS** |
| `Delta_GM_ZD == 1/60` | exact `Fraction` | **PASS** |
| `theta_aa_classical == 1/6` | exact `Fraction` | **PASS** |
| `theta_aa_GM == 2/15` | exact `Fraction` | **PASS** |
| `Delta_GM_aa == 1/30` | exact `Fraction` | **PASS** |
| `Delta_A_max == 6/65` | exact `Fraction` | **PASS** |
| `delta_TypeII_classical(21/40) == 43/200` | exact `Fraction` | **PASS** |
| `delta_TypeII_GM(21/40) == 47/208` | exact `Fraction` | **PASS** |
| `delta_TypeII_gain == 57/5200` | exact `Fraction` | **PASS** |
| `piecewise_monotonicity_peak_at_7_10` | exact `Fraction` | **PASS** |

---

## 4. Lean 4 Hygiene Audit (`results/**/*.lean`)

- **Files audited:** `35`
- **Total lines scanned:** `3126`
- **Forbidden tokens checked (outside comments/strings):** `sorry, axiom, native_decide, admit, sorryAx`
- **Total violations:** `0`
- **Failed files:** `[]`

<details>
<summary>Full audited Lean 4 file manifest (35 files)</summary>

| File | Lines | Has Decl | Violations | Status |
|:---|---:|:---:|---:|:---:|
| `results/phase12/lean_3409/admissible_k3409_d30634.lean` | 989 | `True` | 0 | **PASS** |
| `results/phase12/lean_3409/lp_dual_certificate.lean` | 286 | `True` | 0 | **PASS** |
| `results/phase13/lean_h2_barrier/long_pair_lemma.lean` | 99 | `True` | 0 | **PASS** |
| `results/phase14/lean_harman/buchstab_packing_soundness.lean` | 178 | `True` | 0 | **PASS** |
| `results/phase15/lean_records/admissible_k1223_d9996.lean` | 514 | `True` | 0 | **PASS** |
| `results/phase15/lean_records/admissible_k54_d276.lean` | 268 | `True` | 0 | **PASS** |
| `results/phase15/lean_records/guth_maynard_identities.lean` | 175 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m2_bv_k385_H2820.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m2_eh_k5_H12.lean` | 35 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m3_bv_k29158_H351166.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m3_eh_k385_H2820.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m4_bv_k1772604_H29050680.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m4_eh_k3560_H34930.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m5_bv_k109257179_H2398660268.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m5_eh_k29158_H351166.lean` | 19 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k100_d572.lean` | 25 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k105_d602.lean` | 25 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k10_d32.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k11_d36.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k12_d42.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k15_d56.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k200_d1278.lean` | 25 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k20_d80.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k25_d110.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k2_d2.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k30_d136.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k3_d6.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k4_d8.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k50_d246.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k54_d270.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k5_d12.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k6_d16.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k7_d20.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k8_d26.lean` | 22 | `True` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k9_d30.lean` | 22 | `True` | 0 | **PASS** |

</details>
