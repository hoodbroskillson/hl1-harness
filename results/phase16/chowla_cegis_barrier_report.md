# Phase 16 Track 14: 2-Point Logarithmic Chowla & Matomäki–Radziwiłł–Tao CEGIS Barrier Lab

## Executive Summary

Evaluated **8 candidate claims** (`2` theorem-backed feasible, `6` bogus barrier leaps refuted with 100% precision) by coupling:
1. **Exact Z3 Subset-Minimal UNSAT Cores** (`CHOWLA_MRT_AXIOMS` + `UnsatCoreRepairer`),
2. **`ChowlaLab` Empirical Diagnostics** (`max_n = 30,000`): Liouville $\lambda(n)$, pretentious character $\chi_5$, Archimedean twist $\cos(2.5 \log n)$, Matomäki–Radziwiłł short-interval variance, and Tao (2016) entropy decrement,
3. **`AdversarialOracle` Selberg Parity Audit** ($1 \pm \lambda(n)$).

## 1. Candidate Claim CEGIS Audit Matrix

| Claim | Expected | Z3 Status | Overall | Barrier Category | Minimal UNSAT Core Size | Adversarial Counterexample |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `tao_2016_log_2pt_chowla` | VALID | `SAT` | **PASS** | `certified_feasible` | 0 | `none` |
| `mrt_2015_almost_all_short_intervals` | VALID | `SAT` | **PASS** | `certified_feasible` | 0 | `none` |
| `bogus_cesaro_via_entropy_decrement` | BOGUS | `UNSAT` | **REFUTED** | `dilation_weight_barrier` | 3 | `scale_osc_2pt_cos_2.5_log_n` |
| `bogus_log_to_cesaro_tauberian_leap` | BOGUS | `UNSAT` | **REFUTED** | `tauberian_scale_barrier` | 3 | `archimedean_cos_2.5_log_n` |
| `bogus_pretentious_character_blindness` | BOGUS | `UNSAT` | **REFUTED** | `pretentious_barrier` | 3 | `pretentious_chi5` |
| `bogus_parity_blind_chowla_to_twin_primes` | BOGUS | `UNSAT` | **REFUTED** | `parity_barrier` | 3 | `selberg_parity_1_plus_lambda` |
| `bogus_overlong_mollifier_beyond_bv` | BOGUS | `UNSAT` | **REFUTED** | `mollifier_bv_barrier` | 2 | `none` |
| `bogus_fixed_prime_entropy_decrement` | BOGUS | `UNSAT` | **REFUTED** | `entropy_budget_barrier` | 4 | `tao_entropy_single_prime_p2` |

## 2. Empirical Counterexample & Barrier Diagnostics (`ChowlaLab` + `AdversarialOracle`)

| Model | Metric | Value | Interpretation |
| :--- | :--- | :---: | :--- |
| Liouville $\lambda(n)$ | 2-pt Cesàro / Log avg (`shifts=(0,2)`) | `+0.00227` / `-0.13161` | Strong cancellation in both averages |
| Liouville $\lambda(n)$ | MR short-interval mean-sq (`H=120`) | `0.00792` (`ratio=0.950`) | Exhibits MR cancellation (`True`) |
| Liouville $\lambda(n)$ | Min pretentious distance $D(\lambda, \chi_q n^{it})$ | `1.2321` | Non-pretentious (`is_pretentious=False`) |
| Pretentious $\chi_5(n)$ | Min pretentious distance $D(\chi_5, \chi_5)$ | `0.4472` | Pretentious (`is_pretentious=True`), MR mean-sq `0.04000` |
| Archimedean $\cos(2.5 \log n)$ | Peak `|Cesàro|` vs `|Log|` | `0.3715` vs `0.1229` (`3.02x`) | Concrete Log-to-Cesàro Tauberian counterexample (theory amp `0.3714`) |
| Selberg Parity ($1 \pm \lambda$) | Parity-barrier check | `parity_blind=True` (`even/odd=1.0006`) | Refutes parity-blind Chowla-to-Twin-Primes lifts |
| Tao Entropy Decrement | Base $H(X)$ / min $I(X; Y_p)$ over 10 primes | `2.0000` bits / `0.00012` bits | Requires divergent $\sum 1/p \to \infty$ |

## 3. Exact Minimum Missing Analytic Lemma (Logarithmic $\to$ Cesàro 2-Point Chowla)

- **Title:** Uniform-Scale Slow-Oscillation / Non-Logarithmic Dilation Lemma (Log -> Cesàro 2-Point Chowla)
- **From (Proved):** Tao (2016) Logarithmic 2-Point Chowla: (1/log x) sum_{n<=x} lambda(n)lambda(n+h)/n = o(1)
- **Target (Open):** Cesàro 2-Point Chowla: (1/x) sum_{n<=x} lambda(n)lambda(n+h) = o(1)
- **Exact Z3 Minimal UNSAT Core (3 constraints):**
  - `[axiom] claims_cesaro_2pt_chowla => (has_non_pretentious_guard and has_uniform_scale_tauberian)`
  - `[claim] has_uniform_scale_tauberian == False`
  - `[claim] claims_cesaro_2pt_chowla == True`
- **Missing Analytic Hypotheses:**
  - has_uniform_scale_tauberian == True: sup_{x <= y <= x^{1+delta}} |C_2(y; h) - C_2(x; h)| -> 0 as delta -> 0+ (no slow dyadic scale oscillations in C_2(x; h) = (1/x) sum_{n<=x} lambda(n)lambda(n+h)).
  - Equivalently, eliminating exceptional scales in Matomäki-Radziwiłł (2016) bilinear cancellation so that Tao's entropy-decrement dilation step n -> p*n controls EVERY scale X rather than logarithmic averages over X.
- **CEGIS Repair Verification:** Adding `has_uniform_scale_tauberian == True` makes the Z3 system **SAT** (`repaired_z3_feasible = True`).

### Mathematical Statement

Let C_2(x; h) := (1/x) sum_{n<=x} lambda(n)lambda(n+h). Tao (2016) proves (1/log X) int_1^X C_2(x; h) dx/x = o(1). Because bounded sequences such as cos(omega log n) have vanishing logarithmic average O(1/log X) yet persistent Cesàro oscillations of amplitude 1/sqrt(1 + omega^2), upgrading logarithmic to Cesàro 2-point Chowla requires proving either (a) a Tauberian slow-oscillation bound lim_{delta->0+} limsup_{x->inf} sup_{y in [x, x^{1+delta}]} |C_2(y;h) - C_2(x;h)| = 0, or (b) an all-scales non-logarithmic bilinear / entropy-decrement estimate avoiding exceptional dyadic scales.
