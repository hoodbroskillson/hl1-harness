# Phase 17 Track 31: Unified Sieve-Parity Obstruction Atlas

Audits 6 classical prime-distribution problems through **3 independent proof engines**:
1. **Engine 1 (`AdversarialOracle`, $n \le 30,000$)**: Selberg $(1 \pm \lambda(n))$ parity-blindness enrichment ratio.
2. **Engine 2 (`Z3ParityBarrierChecker`)**: Formal Z3 parity-barrier axioms with deletion-minimized UNSAT cores vs SAT witnesses.
3. **Engine 3 (`CertifiedHarmanLPSolver`)**: Exact `Fraction` + outward-rounded `mpmath.iv` Farkas primal/dual certificates (`net_hi < 0` for parity-blocked binary problems; `net_lo > 0` for Chen $P_2$ & BHP short intervals; $M_{50} > 4$ pigeonhole for $H_1 \le 246$).

## 1. Master 6-Problem Parity Obstruction Matrix

| Problem | Status | E1: Even/Odd Ratio | E1: Parity-Blind | E2: Z3 Result | E3: Farkas / Cert Verdict | 3-Engine Consensus |
| :--- | :---: | ---: | :---: | :---: | :--- | :---: |
| **Twin Primes (p, p + 2)** | `PARITY_BLOCKED` | 1.0012 | `True` | `UNSAT (core=6)` | `net_hi = -1.0363 < 0` (dual OK) | `True` |
| **Binary Goldbach (2N = p + q)** | `PARITY_BLOCKED` | 0.9993 | `True` | `UNSAT (core=6)` | `net_hi = -1.0363 < 0` (dual OK) | `True` |
| **Sophie Germain (p, 2p + 1)** | `PARITY_BLOCKED` | 0.9992 | `True` | `UNSAT (core=6)` | `net_hi = -1.0363 < 0` (dual OK) | `True` |
| **Polignac k-shift (p, p + 2k)** | `PARITY_BLOCKED` | 1.0012 | `True` | `UNSAT (core=6)` | `net_hi = -1.0363 < 0` (dual OK) | `True` |
| **Chen's Theorem (p + 2 = P_2)** | `PARITY_ESCAPED` | 1.0012 | `True` | `SAT` | `net_lo = +1.1110 > 0` (primal+dual OK) | `True` |
| **Bounded Prime Gaps (H_1 <= 246)** | `PARITY_ESCAPED` | 0.9999 | `True` | `SAT` | Maynard-Tao `M_50 > 4` (`(theta/2)*M_50 > 1`) | `True` |

- **Companion Type II Parity-Breaking Farkas Certificate (`Baker_Harman_Pintz_2001`, $\theta = 0.525$)**: `certified_net_lo = +0.46700 > 0`, `certified_net_hi = +0.56087`, `primal_verified=True`, `dual_verified=True`.
- **All 6 problems achieve strict 3-engine consensus**: `True`.

## 2. Exact Minimal Z3 UNSAT Cores & Escape Mechanisms

| Problem | Z3 Status | Subset-Minimal UNSAT Core / Escape Mechanism | Type II Repair -> SAT? |
| :--- | :---: | :--- | :---: |
| `Twin_Primes` | `UNSAT` | `axiom_selberg_parity_barrier`, `claim_positive_lower_bound`, `fact_allows_even_omega_target`, `fact_has_parity_breaking_type_ii`, `fact_requires_exact_odd_parity`, `fact_uses_multi_tuple_pigeonhole` | `True` |
| `Binary_Goldbach` | `UNSAT` | `axiom_selberg_parity_barrier`, `claim_positive_lower_bound`, `fact_allows_even_omega_target`, `fact_has_parity_breaking_type_ii`, `fact_requires_exact_odd_parity`, `fact_uses_multi_tuple_pigeonhole` | `True` |
| `Sophie_Germain` | `UNSAT` | `axiom_selberg_parity_barrier`, `claim_positive_lower_bound`, `fact_allows_even_omega_target`, `fact_has_parity_breaking_type_ii`, `fact_requires_exact_odd_parity`, `fact_uses_multi_tuple_pigeonhole` | `True` |
| `Polignac_k_shift` | `UNSAT` | `axiom_selberg_parity_barrier`, `claim_positive_lower_bound`, `fact_allows_even_omega_target`, `fact_has_parity_breaking_type_ii`, `fact_requires_exact_odd_parity`, `fact_uses_multi_tuple_pigeonhole` | `True` |
| `Chen_P2` | `SAT` | Target relaxation: P_2 admits both Omega=1 (odd) and Omega=2 (even semiprimes). | `True` |
| `Bounded_Gaps_H1_246` | `SAT` | Multi-tuple pigeonhole: Maynard-Tao / Polymath8b proves sum_{i=1}^{50} 1_P(n+h_i) > 1 via M_50 > 4 at theta = 1/2. | `True` |

## 3. Exact Rational Farkas Dual & Primal Certificate Details

| Problem | Certificate Kind | Regime | $\theta$ | `net_lo` | `net_hi` | Primal OK | Dual OK |
| :--- | :--- | :--- | :---: | ---: | ---: | :---: | :---: |
| `Twin_Primes` | `binary_shifted_prime_farkas_dual` | `BFI_bilinear` | 0.500 | -2.02332 | -1.03625 | `True` | `True` |
| `Binary_Goldbach` | `binary_shifted_prime_farkas_dual` | `BFI_bilinear` | 0.500 | -2.02332 | -1.03625 | `True` | `True` |
| `Sophie_Germain` | `binary_shifted_prime_farkas_dual` | `BFI_bilinear` | 0.500 | -2.02332 | -1.03625 | `True` | `True` |
| `Polignac_k_shift` | `binary_shifted_prime_farkas_dual` | `BFI_bilinear` | 0.500 | -2.02332 | -1.03625 | `True` | `True` |
| `Chen_P2` | `chen_p2_farkas_primal_dual` | `BFI_bilinear` | 0.500 | +1.11102 | +1.87594 | `True` | `True` |
| `Bounded_Gaps_H1_246` | `maynard_tao_pigeonhole_M50` | `Bombieri_Vinogradov_theta_1_2` | 0.500 | +0.00100 | +0.05000 | `True` | `True` |
| `BHP_Short_Interval_0525` | `bhp_short_interval_farkas_primal_dual` | `Baker_Harman_Pintz_2001` | 0.525 | +0.46700 | +0.56087 | `True` | `True` |
