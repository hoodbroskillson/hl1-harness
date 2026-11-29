# Phase 16B Track 17: Independent Zero-Shared-Code Cold-Start Hostile Referee v2 Report

- **Overall Verdict**: **PASS (ALL PILLARS VERIFIED)**
- **Zero-Shared-Code AST Audit**: `passed=True`, `forbidden_imports=[]`, `imported_modules=['__future__', 'argparse', 'ast', 'dataclasses', 'fractions', 'hashlib', 'json', 'mpmath', 'pathlib', 're', 'sys', 'time', 'typing']`.
- **Elapsed Time**: `0.292s`.

---

## Pillar 1: Independent Tuple Admissibility & Diameter Audit (`tuple-3409.txt`)

- Raw file SHA-256: `70cd1d0fc40744de0ed6d9b965bf2871bf7cbfb56aa48fc0ec93cc849fc29b8a`

| Slice | Spec | $k$ | Diameter | Primes Checked ($p \le k$) | Blocking Primes | Min Avoided | Verdict |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tuple-3409 full` | `[0:3409]` | 3,409 | **30,634** | 479 (max 3407) | 0 | 1 | **PASS** |
| `tuple-3409 prefix [0:3408]` | `[0:3408]` | 3,408 | **30,628** | 479 (max 3407) | 0 | 1 | **PASS** |
| `tuple-3409 suffix [2:3409]` | `[2:3409]` | 3,407 | **30,612** | 479 (max 3407) | 0 | 1 | **PASS** |
| `tuple-3409 interior [2:3408]` | `[2:3408]` | 3,406 | **30,606** | 478 (max 3391) | 0 | 1 | **PASS** |

---

## Pillar 2: Independent 50-dps `mpmath.iv` Dusart (2010) & RS (1962) Diameter Bounds

| Gap | $k$ | Precision | RS (1962) Diameter Upper | Dusart (2010) Diameter Upper | Dusart < RS | Verdict |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `H_4 (m=5)` | 11,030,000 | 50 dps | 215,725,620 | **202,117,076** | `True` | **PASS** |
| `H_5 (m=6)` | 612,500,000 | 50 dps | 14,546,294,065 | **13,792,200,895** | `True` | **PASS** |
| `H_6 (m=7)` | 34,200,000,000 | 50 dps | 954,844,516,686 | **912,763,750,397** | `True` | **PASS** |

---

## Pillar 3: Independent Exact `Fraction` Verification (2-Param GM & FKM $d_3$)

| Identity | Computed | Expected | Detail | Verdict |
| :--- | :---: | :---: | :--- | :---: |
| `GM_2param_triple_equilibrium_(4/5,5/6)` | `1/3` | `1/3` | branches=(1/3, 1/3, 1/3), E_30/13(4/5)=6/13 | **PASS** |
| `GM_2param_max_advantage_(4/5,5/6)` | `5/39` | `5/39` | 6/13 - 1/3 = 5/39 (~0.12820513) | **PASS** |
| `GM_2param_advantage_vs_both_(79/105,5/6)` | `5/63` | `5/63` | E_30/13=4/7, E_GM=31/63, diff=5/63 | **PASS** |
| `GM_2param_advantage_(7/10,5/6)_and_(3/4,5/6)` | `(1/39, 1/13)` | `(1/39, 1/13)` | Exact Fraction advantage at (7/10, 5/6) and (3/4, 5/6) | **PASS** |
| `FKM_2015_d3_individual_prime_q` | `12/23` | `12/23` | 1/2 + 1/46 = 12/23 (~0.52173913) | **PASS** |
| `FKM_2015_d3_fixed_residue_avg` | `9/17` | `9/17` | 1/2 + 1/34 = 9/17 (~0.52941176) | **PASS** |
| `FKM_d3_hierarchy_and_KMS_1/32` | `58/115 < 21/41 < 12/23 < 9/17 | KMS=1/32` | `58/115 < 21/41 < 12/23 < 9/17 | KMS=1/32` | 9/17 - 12/23 = 3/391, KMS(1/2, 1/2) = 1/32 | **PASS** |

---

## Pillar 4: Complete Lean 4 Hygiene Audit (`results/` across `phase6..phase17`)

- **Total `.lean` Files Audited**: `41` across `['phase12', 'phase13', 'phase14', 'phase15', 'phase16', 'phase17', 'phase6']`
- **Forbidden Tokens Checked (outside comments)**: `['sorry', 'axiom', 'native_decide', 'admit', 'sorryAx']`
- **Total Violations**: **`0`**

| File | Bucket | Lines | SHA-256 (12) | Violations | Verdict |
| :--- | :--- | ---: | :---: | ---: | :---: |
| `results/phase12/lean_3409/admissible_k3409_d30634.lean` | `phase12` | 989 | `e78a2f54ae3e` | 0 | **PASS** |
| `results/phase12/lean_3409/lp_dual_certificate.lean` | `phase12` | 286 | `9ec1de236cb6` | 0 | **PASS** |
| `results/phase13/lean_h2_barrier/long_pair_lemma.lean` | `phase13` | 99 | `674107e58410` | 0 | **PASS** |
| `results/phase14/lean_harman/buchstab_packing_soundness.lean` | `phase14` | 178 | `1c4bcb26d714` | 0 | **PASS** |
| `results/phase15/lean_records/admissible_k1223_d9996.lean` | `phase15` | 514 | `7b45d2d1a03c` | 0 | **PASS** |
| `results/phase15/lean_records/admissible_k54_d276.lean` | `phase15` | 268 | `2c0c72d72174` | 0 | **PASS** |
| `results/phase15/lean_records/guth_maynard_identities.lean` | `phase15` | 175 | `65034b8fdf4f` | 0 | **PASS** |
| `results/phase16/lean_3feat/admissible_k3406_d30606.lean` | `phase16` | 989 | `d0f62ed58215` | 0 | **PASS** |
| `results/phase16/lean_3feat/three_feature_telescoping.lean` | `phase16` | 138 | `16250b575941` | 0 | **PASS** |
| `results/phase17/lean_omega/admissible_k445_d3210.lean` | `phase17` | 349 | `58dd4559a383` | 0 | **PASS** |
| `results/phase17/lean_omega/exponent_pair_algebra.lean` | `phase17` | 186 | `3fa158809b1d` | 0 | **PASS** |
| `results/phase17/lean_omega/four_feature_telescoping.lean` | `phase17` | 187 | `06e6e693742d` | 0 | **PASS** |
| `results/phase17/lean_omega/sieve_parity_barrier.lean` | `phase17` | 179 | `def428fc6e6c` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m2_bv_k385_H2820.lean` | `phase6` | 19 | `6a620a0fdb69` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m2_eh_k5_H12.lean` | `phase6` | 35 | `81fd04d83e0a` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m3_bv_k29158_H351166.lean` | `phase6` | 19 | `f15a0b08a844` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m3_eh_k385_H2820.lean` | `phase6` | 19 | `71b079e6aad1` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m4_bv_k1772604_H29050680.lean` | `phase6` | 19 | `e841a019f7d2` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m4_eh_k3560_H34930.lean` | `phase6` | 19 | `2cfd3ffec61c` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m5_bv_k109257179_H2398660268.lean` | `phase6` | 19 | `0cd84f76cd7e` | 0 | **PASS** |
| `results/phase6/lean_gaps/gap_m5_eh_k29158_H351166.lean` | `phase6` | 19 | `04b4b3210de7` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k100_d572.lean` | `phase6` | 25 | `4a044445a109` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k105_d602.lean` | `phase6` | 25 | `233ab1e94d2d` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k10_d32.lean` | `phase6` | 22 | `71629804bce9` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k11_d36.lean` | `phase6` | 22 | `948d9bbe11f7` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k12_d42.lean` | `phase6` | 22 | `b8b27e5fbc16` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k15_d56.lean` | `phase6` | 22 | `547ddb09ef92` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k200_d1278.lean` | `phase6` | 25 | `311c06fd1fb9` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k20_d80.lean` | `phase6` | 22 | `cfa2c1d9c7ed` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k25_d110.lean` | `phase6` | 22 | `c9da0074396b` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k2_d2.lean` | `phase6` | 22 | `9d6ad78dc8fc` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k30_d136.lean` | `phase6` | 22 | `cf94be648501` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k3_d6.lean` | `phase6` | 22 | `7b7741232677` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k4_d8.lean` | `phase6` | 22 | `a504cfa6b98a` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k50_d246.lean` | `phase6` | 22 | `2a6974e83880` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k54_d270.lean` | `phase6` | 22 | `1d648bdef13d` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k5_d12.lean` | `phase6` | 22 | `ff36ad862eff` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k6_d16.lean` | `phase6` | 22 | `6e105e1b5052` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k7_d20.lean` | `phase6` | 22 | `4e35ed9b71d9` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k8_d26.lean` | `phase6` | 22 | `d4808456224b` | 0 | **PASS** |
| `results/phase6/lean_tuples/admissible_k9_d30.lean` | `phase6` | 22 | `03561a52a043` | 0 | **PASS** |
