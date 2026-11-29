# `hl1-harness` — arXiv Supplementary Data Bundle v2

Canonical, SHA-256-verified supplementary bundle cataloging every flagship certified
analytic number theory bound and standalone Core Lean 4 (`Init`-only) certificate
in `hl1-harness`.

## Bundle Summary

- **Schema version**: `2.0.0`
- **Flagship certified bounds**: `15`
- **Standalone Core Lean 4 certificates**: `41` (`5,156` lines, `261,081` bytes, hygiene clean: `True`)
- **Total SHA-256-tracked files**: `61`

## One-Command Integrity & Tamper Verification

```bash
uv run python -m hl1_harness.witness_bundle_v2 --verify
```

## Flagship Certified Bounds

| ID | Category | Headline Bound | Verification Tier | Reproduction Command |
|---|---|---|---|---|
| `H2_BV_30596` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_2 <= 30,596 (W-tricked; 30,600 singular-series)** | mpmath.iv (dps=40) + Rump/Higham ball + deterministic admissibility | `uv run pytest tests/test_phase16_h2_3feat_pair.py -v` |
| `H2_BV_30606` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_2 <= 30,606** | mpmath.iv (dps=40) + Core Lean 4 (admissible_k3406_d30606.lean) | `uv run pytest tests/test_phase15_h2_3407.py tests/test_phase16_lean_3feat.py -v` |
| `H2_BV_30634` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_2 <= 30,634** | FLINT/Arb + mpmath.iv + Core Lean 4 (admissible_k3409_d30634.lean) | `uv run python results/classical-bv-30634/certificate.py` |
| `H3_BV_2623238` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_3 <= 2,623,238** | mpmath.iv (dps=40) + deterministic admissibility | `uv run pytest tests/test_phase15_h3_sub2500k.py -v` |
| `H4_BV_202117076` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_4 <= 202,117,076** | FLINT/Arb / mpmath.iv outward-rounded interval certification | `uv run pytest tests/test_phase13_arb_layercake.py -v` |
| `H5_BV_13792200895` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_5 <= 13,792,200,895** | FLINT/Arb / mpmath.iv outward-rounded interval certification | `uv run pytest tests/test_phase13_arb_layercake.py -v` |
| `H6_BV_912763750397` | Classical Bombieri-Vinogradov (theta < 1/2) | **H_6 <= 912,763,750,397** | mpmath.iv outward-rounded interval certification | `uv run pytest tests/test_phase15_h6_higher.py -v` |
| `H2_EH_270` | Conditional Elliott-Halberstam (theta < 1, eps = 0) | **H_2 <= 270** | mpmath.iv (dps=40) + Core Lean 4 (admissible_k54_d276.lean) | `uv run pytest tests/test_phase15_lean_records.py -v` |
| `H3_EH_3198` | Conditional Elliott-Halberstam (theta < 1, eps = 0) | **H_3 <= 3,198 (Core Lean 4 certified <= 3,210)** | mpmath.iv (dps=40) + deterministic admissibility + Core Lean 4 | `uv run pytest tests/test_phase16_deep_tuples.py tests/test_phase17_lean_parity.py -v` |
| `H4_EH_31890` | Conditional Elliott-Halberstam (theta < 1, eps = 0) | **H_4 <= 31,890** | mpmath.iv (dps=40) + deterministic admissibility | `uv run pytest tests/test_phase15_eh_multi_prime.py -v` |
| `H5_EH_297160` | Conditional Elliott-Halberstam (theta < 1, eps = 0) | **H_5 <= 297,160** | mpmath.iv (dps=40) + deterministic admissibility (2,896 primes) | `uv run pytest tests/test_phase16_deep_tuples.py -v` |
| `H2_THETA05714_9960` | Conditional H_2 < 10,000 Frontier | **H_2 <= 9,960 at theta* = 0.5714443 (Core Lean 4 certified <= 9,996)** | mpmath.iv (dps=40) + Core Lean 4 (admissible_k1223_d9996.lean) | `uv run pytest tests/test_phase13_h2_kaioken.py tests/test_phase16_deep_tuples.py -v` |
| `BARRIER_STD_20232` | Rigorous Method Barriers | **Classical-BV standard-simplex barrier H_2 >= 20,232** | FLINT/Arb + mpmath.iv barrier proof | `uv run python results/classical-bv-30634/barrier.py` |
| `BARRIER_10K_KMAX1498` | Rigorous Method Barriers | **H_2 < 10,000 standard-simplex barrier: k_max(10k) = 1,498, theta_min >= 0.546689** | mpmath.iv outward-rounded upper bound on M_k | `uv run pytest tests/test_phase13_h2_10k_barrier.py -v` |
| `GUTH_MAYNARD_30_13` | Exact Zero-Density & ANTEDB+ Cascade | **A_max = 30/13 -> theta_ZD = 17/30, theta_aa = 2/15, Delta_GM = 1/60** | Exact Fraction + Z3 + Core Lean 4 (guth_maynard_identities.lean) | `uv run pytest tests/test_phase14_zero_density.py tests/test_phase15_lean_records.py -v` |

## Standalone Core Lean 4 Certificates (`Init`-only)

All files below are zero-Mathlib, `sorry`-free, `axiom`-free, `native_decide`-free
and compile directly with `lean <file>`.

| Certificate Path | Lines | Bytes | SHA-256 (prefix) | Clean |
|---|---:|---:|---|:---:|
| `results/phase12/lean_3409/admissible_k3409_d30634.lean` | 989 | 60,703 | `a9b8c707d952218c` | PASS |
| `results/phase12/lean_3409/lp_dual_certificate.lean` | 286 | 10,235 | `077551ac14936ab6` | PASS |
| `results/phase13/lean_h2_barrier/long_pair_lemma.lean` | 99 | 3,869 | `f9b4650262a41d8d` | PASS |
| `results/phase14/lean_harman/buchstab_packing_soundness.lean` | 178 | 7,456 | `5eb3a3ba8a909555` | PASS |
| `results/phase15/lean_records/admissible_k1223_d9996.lean` | 514 | 26,402 | `c82923d13423db81` | PASS |
| `results/phase15/lean_records/admissible_k54_d276.lean` | 268 | 9,519 | `30dbce58871400d2` | PASS |
| `results/phase15/lean_records/guth_maynard_identities.lean` | 175 | 8,447 | `f30e11caa184cb5f` | PASS |
| `results/phase16/lean_3feat/admissible_k3406_d30606.lean` | 989 | 60,671 | `a6ccf86a09a8048f` | PASS |
| `results/phase16/lean_3feat/three_feature_telescoping.lean` | 138 | 6,270 | `e7e715621f8537f2` | PASS |
| `results/phase17/lean_omega/admissible_k445_d3210.lean` | 349 | 15,072 | `97cb601a8f0eea10` | PASS |
| `results/phase17/lean_omega/exponent_pair_algebra.lean` | 188 | 8,766 | `85ad063f4207d6f8` | PASS |
| `results/phase17/lean_omega/four_feature_telescoping.lean` | 187 | 8,160 | `00ea3654ead4e2dd` | PASS |
| `results/phase17/lean_omega/sieve_parity_barrier.lean` | 179 | 6,847 | `edefd468e62c24e6` | PASS |
| `results/phase6/lean_gaps/gap_m2_bv_k385_H2820.lean` | 19 | 537 | `ae07d8297d391f1f` | PASS |
| `results/phase6/lean_gaps/gap_m2_eh_k5_H12.lean` | 35 | 1,869 | `03083c108205cdb7` | PASS |
| `results/phase6/lean_gaps/gap_m3_bv_k29158_H351166.lean` | 19 | 541 | `7b342b41ceb8c8af` | PASS |
| `results/phase6/lean_gaps/gap_m3_eh_k385_H2820.lean` | 19 | 537 | `fd391b96b8de535f` | PASS |
| `results/phase6/lean_gaps/gap_m4_bv_k1772604_H29050680.lean` | 19 | 540 | `afea96ffb6e6c423` | PASS |
| `results/phase6/lean_gaps/gap_m4_eh_k3560_H34930.lean` | 19 | 536 | `d5a9aaa6b8a572db` | PASS |
| `results/phase6/lean_gaps/gap_m5_bv_k109257179_H2398660268.lean` | 19 | 550 | `3c3426b5511d3780` | PASS |
| `results/phase6/lean_gaps/gap_m5_eh_k29158_H351166.lean` | 19 | 541 | `d57b4c383c735488` | PASS |
| `results/phase6/lean_tuples/admissible_k100_d572.lean` | 25 | 2,139 | `1a8f267b75e3bb30` | PASS |
| `results/phase6/lean_tuples/admissible_k105_d602.lean` | 25 | 2,225 | `94ef3dfc4a8cc376` | PASS |
| `results/phase6/lean_tuples/admissible_k10_d32.lean` | 22 | 788 | `72d0525dae184ac7` | PASS |
| `results/phase6/lean_tuples/admissible_k11_d36.lean` | 22 | 816 | `789cc5602786d5e4` | PASS |
| `results/phase6/lean_tuples/admissible_k12_d42.lean` | 22 | 822 | `2fcad12013835eaa` | PASS |
| `results/phase6/lean_tuples/admissible_k15_d56.lean` | 22 | 866 | `845f936c1bae1d69` | PASS |
| `results/phase6/lean_tuples/admissible_k200_d1278.lean` | 25 | 3,659 | `3739c6f4c1dbbc55` | PASS |
| `results/phase6/lean_tuples/admissible_k20_d80.lean` | 22 | 944 | `57a0ee1fbf343ada` | PASS |
| `results/phase6/lean_tuples/admissible_k25_d110.lean` | 22 | 1,012 | `80f9901cb2ea4c81` | PASS |
| `results/phase6/lean_tuples/admissible_k2_d2.lean` | 22 | 675 | `4133886b2b2cbb1e` | PASS |
| `results/phase6/lean_tuples/admissible_k30_d136.lean` | 22 | 1,086 | `ca63fe64c93498f0` | PASS |
| `results/phase6/lean_tuples/admissible_k3_d6.lean` | 22 | 697 | `d87b5bbe61460b8d` | PASS |
| `results/phase6/lean_tuples/admissible_k4_d8.lean` | 22 | 703 | `9e6ca13a6ac611d3` | PASS |
| `results/phase6/lean_tuples/admissible_k50_d246.lean` | 22 | 1,372 | `a8326014a6102008` | PASS |
| `results/phase6/lean_tuples/admissible_k54_d270.lean` | 22 | 1,432 | `b07bba280cc93d7f` | PASS |
| `results/phase6/lean_tuples/admissible_k5_d12.lean` | 22 | 731 | `3784ab758a067ec1` | PASS |
| `results/phase6/lean_tuples/admissible_k6_d16.lean` | 22 | 739 | `9779b565e3009f76` | PASS |
| `results/phase6/lean_tuples/admissible_k7_d20.lean` | 22 | 761 | `f4a7f8a3b3da56f1` | PASS |
| `results/phase6/lean_tuples/admissible_k8_d26.lean` | 22 | 769 | `bafdbe06fdc0f95b` | PASS |
| `results/phase6/lean_tuples/admissible_k9_d30.lean` | 22 | 777 | `38d03fee10b2ec09` | PASS |
