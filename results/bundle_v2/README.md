# `hl1-harness` — arXiv Supplementary Data Bundle v2

Canonical, SHA-256-verified supplementary bundle cataloging every flagship certified
analytic number theory bound and standalone Core Lean 4 (`Init`-only) certificate
in `hl1-harness`.

## Bundle Summary

- **Schema version**: `2.0.0`
- **Flagship certified bounds**: `15`
- **Standalone Core Lean 4 certificates**: `41` (`5,154` lines, `266,110` bytes, hygiene clean: `True`)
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
| `results/phase12/lean_3409/admissible_k3409_d30634.lean` | 989 | 61,692 | `e78a2f54ae3e4af7` | PASS |
| `results/phase12/lean_3409/lp_dual_certificate.lean` | 286 | 10,521 | `9ec1de236cb6885d` | PASS |
| `results/phase13/lean_h2_barrier/long_pair_lemma.lean` | 99 | 3,968 | `674107e58410cfcc` | PASS |
| `results/phase14/lean_harman/buchstab_packing_soundness.lean` | 178 | 7,634 | `1c4bcb26d714b3c8` | PASS |
| `results/phase15/lean_records/admissible_k1223_d9996.lean` | 514 | 26,916 | `7b45d2d1a03c993f` | PASS |
| `results/phase15/lean_records/admissible_k54_d276.lean` | 268 | 9,787 | `2c0c72d7217463ce` | PASS |
| `results/phase15/lean_records/guth_maynard_identities.lean` | 175 | 8,622 | `65034b8fdf4f3294` | PASS |
| `results/phase16/lean_3feat/admissible_k3406_d30606.lean` | 989 | 61,660 | `d0f62ed58215e514` | PASS |
| `results/phase16/lean_3feat/three_feature_telescoping.lean` | 138 | 6,408 | `16250b5759410da3` | PASS |
| `results/phase17/lean_omega/admissible_k445_d3210.lean` | 349 | 15,421 | `58dd4559a383cc66` | PASS |
| `results/phase17/lean_omega/exponent_pair_algebra.lean` | 186 | 8,827 | `3fa158809b1dfe83` | PASS |
| `results/phase17/lean_omega/four_feature_telescoping.lean` | 187 | 8,347 | `06e6e693742df917` | PASS |
| `results/phase17/lean_omega/sieve_parity_barrier.lean` | 179 | 7,026 | `def428fc6e6c809c` | PASS |
| `results/phase6/lean_gaps/gap_m2_bv_k385_H2820.lean` | 19 | 556 | `6a620a0fdb69b9e0` | PASS |
| `results/phase6/lean_gaps/gap_m2_eh_k5_H12.lean` | 35 | 1,904 | `81fd04d83e0ae2fc` | PASS |
| `results/phase6/lean_gaps/gap_m3_bv_k29158_H351166.lean` | 19 | 560 | `f15a0b08a84402a8` | PASS |
| `results/phase6/lean_gaps/gap_m3_eh_k385_H2820.lean` | 19 | 556 | `71b079e6aad13953` | PASS |
| `results/phase6/lean_gaps/gap_m4_bv_k1772604_H29050680.lean` | 19 | 559 | `e841a019f7d240fb` | PASS |
| `results/phase6/lean_gaps/gap_m4_eh_k3560_H34930.lean` | 19 | 555 | `2cfd3ffec61c7c92` | PASS |
| `results/phase6/lean_gaps/gap_m5_bv_k109257179_H2398660268.lean` | 19 | 569 | `0cd84f76cd7ef39f` | PASS |
| `results/phase6/lean_gaps/gap_m5_eh_k29158_H351166.lean` | 19 | 560 | `04b4b3210de781a5` | PASS |
| `results/phase6/lean_tuples/admissible_k100_d572.lean` | 25 | 2,164 | `4a044445a109a013` | PASS |
| `results/phase6/lean_tuples/admissible_k105_d602.lean` | 25 | 2,250 | `233ab1e94d2d715b` | PASS |
| `results/phase6/lean_tuples/admissible_k10_d32.lean` | 22 | 810 | `71629804bce9300b` | PASS |
| `results/phase6/lean_tuples/admissible_k11_d36.lean` | 22 | 838 | `948d9bbe11f71e73` | PASS |
| `results/phase6/lean_tuples/admissible_k12_d42.lean` | 22 | 844 | `b8b27e5fbc1648f3` | PASS |
| `results/phase6/lean_tuples/admissible_k15_d56.lean` | 22 | 888 | `547ddb09ef92b427` | PASS |
| `results/phase6/lean_tuples/admissible_k200_d1278.lean` | 25 | 3,684 | `311c06fd1fb9ff74` | PASS |
| `results/phase6/lean_tuples/admissible_k20_d80.lean` | 22 | 966 | `cfa2c1d9c7ed0069` | PASS |
| `results/phase6/lean_tuples/admissible_k25_d110.lean` | 22 | 1,034 | `c9da0074396b8d8c` | PASS |
| `results/phase6/lean_tuples/admissible_k2_d2.lean` | 22 | 697 | `9d6ad78dc8fc5db0` | PASS |
| `results/phase6/lean_tuples/admissible_k30_d136.lean` | 22 | 1,108 | `cf94be648501cf9f` | PASS |
| `results/phase6/lean_tuples/admissible_k3_d6.lean` | 22 | 719 | `7b77412326775280` | PASS |
| `results/phase6/lean_tuples/admissible_k4_d8.lean` | 22 | 725 | `a504cfa6b98a295f` | PASS |
| `results/phase6/lean_tuples/admissible_k50_d246.lean` | 22 | 1,394 | `2a6974e838803378` | PASS |
| `results/phase6/lean_tuples/admissible_k54_d270.lean` | 22 | 1,454 | `1d648bdef13d3453` | PASS |
| `results/phase6/lean_tuples/admissible_k5_d12.lean` | 22 | 753 | `ff36ad862eff3e18` | PASS |
| `results/phase6/lean_tuples/admissible_k6_d16.lean` | 22 | 761 | `6e105e1b50520ca8` | PASS |
| `results/phase6/lean_tuples/admissible_k7_d20.lean` | 22 | 783 | `4e35ed9b71d9de02` | PASS |
| `results/phase6/lean_tuples/admissible_k8_d26.lean` | 22 | 791 | `d4808456224ba5f0` | PASS |
| `results/phase6/lean_tuples/admissible_k9_d30.lean` | 22 | 799 | `03561a52a04340e1` | PASS |
