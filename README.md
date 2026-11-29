# First Hardy–Littlewood Verification Harness (`hl1-harness`)

[![Verify](https://github.com/hoodbroskillson/hl1-harness/actions/workflows/verify.yml/badge.svg)](https://github.com/hoodbroskillson/hl1-harness/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Verification kernel, evolutionary sieve/tuple search engine, and outward-rounded interval-arithmetic certifier for **First Hardy–Littlewood** and **bounded gaps between primes** research.

**Three primes within 30,634.** An enlarged-simplex sieve witness at $k=3{,}409$ clears the threshold of 8 using classical Bombieri–Vinogradov. The standalone Arb checker verifies the sieve bound and the admissibility of the tuple. [Certificate, proof, and reproduction command](results/classical-bv-30634/README.md)

> **Highlighted Computer-Verified Results (Phase 13 KAIOKEN x200 — Classical Bombieri–Vinogradov $\theta < 1/2$):**
> Using Polymath8b Theorem 26(i) ($\varepsilon$-enlarged simplex), 2D $(\max t_i, \sum t_i)$ periodized-DFT outward-rounded enclosures (`flint.arb` / `mpmath.iv`), exact rational primal/dual LP certification, and zero-Mathlib Core Lean 4 proofs verified in CI:
>
> - **$H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 30{,}628$** ($k = 3{,}408$, $M_{3408,9/2048} \ge 8.00000874 > 8$; beating `30,634` at $k=3{,}409$, whose FLINT/Arb certificate + Core Lean 4 `admissible_k3409_d30634.lean` both pass CI) — [results/phase13/h2_kaioken_push_report.md](results/phase13/h2_kaioken_push_report.md), [results/classical-bv-30634/README.md](results/classical-bv-30634/README.md)
> - **$H_2 \le 10{,}000$ Formal Barrier & Crossing:** Proved $k_{\max}(10{,}000) = 1{,}498$ and $\theta_{\min}^{\text{std}}(10{,}000) \ge 0.546689$ (ruling out standard-simplex full-tuple proofs under both classical BV `0.50` and Stadlmann `0.525`); certified **$H_2 \le 9{,}996 < 10{,}000$** ($k = 1{,}223$) at **$\theta^* = 0.571444$** and **$H_2 \le 276$ under EH** ($\theta < 1$, $k = 54$) — [results/phase13/h2_10k_barrier_proof.md](results/phase13/h2_10k_barrier_proof.md), [results/phase13/pair_penalty_h2_push.md](results/phase13/pair_penalty_h2_push.md)
> - **$H_3 = \liminf_{n \to \infty} (p_{n+3} - p_n) \le 2{,}652{,}034$** ($k = 198{,}500$, $M_{k,\varepsilon} \ge 12.000992 > 12$, asymmetric Sutherland compression; **9.35× smaller** than Polymath8b's `24,797,814`) — [results/phase13/h3_sutherland_certificate.md](results/phase13/h3_sutherland_certificate.md)
> - **$H_4 = \liminf_{n \to \infty} (p_{n+4} - p_n) \le 218{,}198{,}956$** ($k = 11{,}150{,}000$, $M_{k,\varepsilon} \ge 16.001460 > 16$; **6.56× smaller** than Polymath8b) — [results/phase12/arb_h3_h4_h5_certificates.md](results/phase12/arb_h3_h4_h5_certificates.md)
> - **$H_5 = \liminf_{n \to \infty} (p_{n+5} - p_n) \le 14{,}732{,}257{,}215$** ($k = 620{,}000{,}000$, $M_{k,\varepsilon} \ge 20.001219 > 20$; **~6× smaller** than Polymath8b) — [results/phase12/arb_h3_h4_h5_certificates.md](results/phase12/arb_h3_h4_h5_certificates.md)
> - **Interval & Exact-Rational-Dual 4D Harman LP + Core Lean 4 Proofs:** Certified short-interval primes (`BHP 0.525`), Chen $p+2=P_2$, and Twin Primes parity-barrier dual bound (`net_hi < 0`), plus Core Lean 4 inductive proofs of `lp_weak_duality`, `farkas_primal_infeasible`, and `long_pair_indicator_bound` — [results/phase12/certified_harman_lp_report.md](results/phase12/certified_harman_lp_report.md), [results/phase13/lean_h2_barrier/long_pair_lemma.lean](results/phase13/lean_h2_barrier/long_pair_lemma.lean), [paper/main.tex](paper/main.tex)
>
> Reproduce the flagship FLINT/Arb certificate and Phase 13 suite with:
> ```bash
> uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py
> uv run pytest -k "phase13" -v
> ```

## Components

1. **Singular Series & Empirical Verifier (`singular_series.py`)**
   - Checks admissibility of any $k$-tuple $\mathcal{H} = \{h_1, \dots, h_k\}$.
   - Computes the Hardy–Littlewood singular series $\mathfrak{S}(\mathcal{H})$ with Euler-product convergence tracking.
   - Counts empirical prime $k$-tuples up to $x$ via a segmented/vectorized sieve and compares against $\mathfrak{S}(\mathcal{H}) \int_2^x \frac{dt}{(\log t)^k}$.

2. **Z3 Exponent-Feasibility & Hypothesis Checker (`exponent_checker.py`)**
   - Formalizes analytic number theory hypotheses (`BV`, `EH`, `GRH`, `TypeI`, `TypeII`, `MaynardTao`).
   - Uses Z3 to check whether a proposed proof step's exponent constraints are mathematically feasible, catching hidden assumptions (e.g., $\theta > 1/2$ without proving beyond Bombieri–Vinogradov).

3. **Adversarial Model Oracle (`adversarial_oracle.py`)**
   - Tests candidate sieve weights and correlation estimators against:
     - **Selberg Parity Models** ($1 \pm \lambda(n)$, where $\lambda$ is the Liouville function) — catches parity-barrier violations.
     - **Pretentious Models** (real Dirichlet characters $\chi(n)$ simulating Siegel zeros, and Archimedean twists $n^{it}$).
     - **True Primes / von Mangoldt** ($\Lambda(n)$).

4. **Exact Maynard–Tao Variational Sieve Engine (`sieve_optimizer.py`)**
   - Evaluates Maynard–Tao multidimensional sieve functionals $I_k(F)$, $J_k^{(m)}(F)$, and $M_k(F) = \frac{\sum_{m=1}^k J_k^{(m)}(F)}{I_k(F)}$ for symmetric polynomials $F(t_1, \dots, t_k)$ on the standard simplex $\Delta_k$ using **exact rational arithmetic** (via the Dirichlet simplex integral identity).
   - Includes a baseline evolutionary / Rayleigh-quotient optimizer to search for sharper sieve weights $F$ and certify bounds on $M_k$.

5. **Unified Harness & Obstruction Ledger (`harness.py`, `cli.py`)**
   - Provides a JSON-in / JSON-out interface for Neon (or any agent) to submit proof claims, sieve weights, or exponent systems, and automatically records failed attempts as structured obstructions in `obstructions.jsonl`.

## Phase 2 Agent Loops

6. **Track A Evolutionary Loop (`polymath8b_sieve.py`, `track_a.py`)**
   - **Polymath8b Enlarged-Support $\mathcal{R}_k(\varepsilon)$ Certifier (`Polymath8bSieve`)**: Exact rational Weyl-chamber integration on $\mathcal{R}_k(\varepsilon) = \{t \ge 0 : \sum t_i \le 1 + \varepsilon,\ \forall m\,\sum_{i \ne m} t_i \le 1\}$ with optional independent piecewise-polynomial cap on $\mathcal{R}_k(\varepsilon) \setminus \Delta_k$ (certifies $M_3(\mathcal{R}_3) > 2$).
   - **Piecewise Radial-Shell Sieve (`PiecewiseRadialSieve`)**: Exact rational orbit-compressed piecewise polynomials on radial shells $r_{s-1} \le \sum t_i \le r_s$ scaling to arbitrary $k$ (including $k = 50, 105$).
   - **Narrow Admissible $k$-Tuple Evolver (`TupleEvolver`)**: Evolutionary + local-search optimizer minimizing diameter $H(k)$ and maximizing $\mathfrak{S}(\mathcal{H})$.
   - **Joint Loop (`TrackAEvolutionLoop`)**: Evolves sieve ansätze and admissible $k$-tuples together and cross-checks implied prime-gap bounds with Z3.

7. **Track B Obstruction-Driven Proof Loop (`track_b.py`)**
   - Connects a **Decomposer**, **Hostile Referee**, and **Cross-Domain Reframer** directly onto `obstructions.jsonl` and `hl1 check-claim` (both in-process and via real CLI subprocess).
   - Includes a deterministic analytic number theory backend (`HeuristicANTBackend`) and a pluggable `TrackBBackend` / `CallableTrackBBackend` protocol for wiring Neon or external LLM agents directly.

## Phase 3 Research Extensions

8. **High-Precision Sieve, Separable Product Ansatz & Engelsma Search (`high_precision_sieve.py`)**
   - **`HighPrecisionMaynardSieve`**: Arbitrary-precision `mpmath` Cholesky + `eigsy` generalized eigensolver with exact `Fraction` certification.
   - **`SeparableProductSieve`**: Maynard (2015) Section 7 non-polynomial product ansatz $g(t) = 1/(1 + At)$ with rigorous Chebyshev, Cantelli, and analytic Chernoff (`mpmath.ei`) lower bounds (certifies $M_{400} > 4.0$ unconditionally) + FFT simplex verification.
   - **`EngelsmaTupleSearcher`**: Hybrid prime-window + Engelsma residue-avoidance + simulated annealing searcher (recovers exact $H(50) = 246$ in ~0.2s).

9. **Formal Z3 Dispersion Axioms & Bilinear Oracle (`dispersion_axioms.py`, `bilinear_oracle.py`)**
   - Encodes `BFI_bilinear`, `Zhang_smooth_dispersion`, `Polymath8a_TypeI_II_III`, and `Maynard_trilinear_AP` in Z3 with `Optimize` ($\theta^*$), UNSAT core diagnostics, and binding-constraint detection.
   - Parameterized `WeightSpec` (`selberg`, `vaughan_type_ii`, `chen_switching`) evaluated against `AdversarialOracle`.

10. **Witness Registry, Frontier Dashboard & Live Track B Protocol (`witness_registry.py`, `track_b_live.py`)**
    - Append-only SHA-256 `witnesses.jsonl` registry with tamper verification and Markdown / interactive dark-mode SVG HTML frontier dashboards.
    - `WitnessEnforcedReferee` (blocks unbacked `claimed_M_k`), `TrackBStepper` (`hl1 track-b-context` / `hl1 track-b-step`), and `ExternalCommandBackend` with schema-validation retries.

## Phase 4 Twin-Primes Parity-Breaking Lab

11. **Harman Sieve & Buchstab Deficit Engine (`harman_sieve.py`)**: Exact/DDE Buchstab $\omega(u)$, Dickman $\rho(u)$, and linear sieve $f(s)/F(s)$ integrators; evaluates Chen's $p+2=P_2$ baseline (`net > 0`) vs. Twin Primes Buchstab deficits (`deficit = 3.624` shrinking as Type II bilinear ranges widen) while catching parity-barrier cheating.
12. **FFT Circle Method & Minor-Arc Lab (`circle_method.py`)**: Zero-padded exact Parseval FFT decomposition of $\sum \Lambda(n)\Lambda(n+2)$ into major vs. minor arcs across true primes, $1 \pm \lambda(n)$, and pretentious $\chi_q$ twists — quantifying the $L^2$ Parseval wall and $e(-2\alpha)$ phase cancellation.
13. **2-Point Chowla & Entropy-Decrement Lab (`chowla_lab.py`)**: Cesàro vs. logarithmic 2-point Chowla trajectories, Matomäki–Radziwiłł short-interval variance, Granville–Soundararajan pretentious distance scanner, and Tao's entropy-decrement diagnostic.
14. **Z3 Siegel-Zero / Pretentiousness Dichotomy Checker (`dichotomy_checker.py`)**: Formally verifies whether Case A (Siegel zero / Heath-Brown) $\cup$ Case B (non-pretentious) exhausts the domain with zero gap, returning concrete Z3 counterexample witnesses for any uncovered middle regime.

## Phase 5 Formalization, Symbolic Discovery & Autonomous Campaigns

15. **Lean 4 Certificate Exporter (`lean_export.py`)**: Emits `sorry`-free, zero-Mathlib core Lean 4 certificates (`decide` / `omega`) for admissible $k$-tuples, exact cross-multiplied sieve thresholds, `WitnessRecord` bundles, and linear dichotomies, with automatic `lean` binary verification when installed.
16. **Symbolic Search & Mollifier Evolver (`symbolic_search.py`)**: Evolves multi-region Harman Buchstab decomposition trees (`HarmanTreeEvolver`), Circle-Method Dirichlet mollifiers audited against `1 + λ` (`MollifierEvolver`), and Vaughan/Heath-Brown Z3 bilinear splits (`BilinearIdentitySearcher`).
17. **Persistent Obstruction Graph & Campaign Runner (`campaign_runner.py`)**: Orchestrates multi-route Twin Primes / HL1 campaigns across all 7 routes (`harman`, `dispersion`, `circle`, `chowla`, `dichotomy`, `sieve_frontier`, `track_b`) with canonical SHA-256 dead-end deduplication across sessions.

## Quick Start

```powershell
uv run pytest
uv run hl1 campaign --goal "twin primes" --output-dir campaign_out
uv run hl1 evolve-harman --target twin_primes --type-ii-min 0.25 --type-ii-max 0.35
uv run hl1 evolve-mollifier --x 8192 --shift-h 2
uv run hl1 search-identities --regime BFI_bilinear
uv run hl1 export-lean --tuple 0 2 6 --output twin_triple.lean
```
