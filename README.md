# First Hardy–Littlewood Verification Harness (`hl1-harness`)

[![Verify](https://github.com/hoodbroskillson/hl1-harness/actions/workflows/verify.yml/badge.svg)](https://github.com/hoodbroskillson/hl1-harness/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Verification kernel, evolutionary sieve/tuple search engine, and outward-rounded interval-arithmetic certifier for **First Hardy–Littlewood** and **bounded gaps between primes** research.

**Three primes within 30,634.** An enlarged-simplex sieve witness at $k=3{,}409$ clears the threshold of 8 using classical Bombieri–Vinogradov. The standalone Arb checker verifies the sieve bound and the admissibility of the tuple. [Certificate, proof, and reproduction command](results/classical-bv-30634/README.md)

> **Highlighted Computer-Verified Results (Phases 16–17 Operation Supernova & Omega — Classical Bombieri–Vinogradov $\theta < 1/2$):**
> Using Polymath8b Theorem 26(i) ($\varepsilon$-enlarged simplex), 2D/3-feature/4-feature periodized-DFT outward-rounded enclosures (`flint.arb` / `mpmath.iv`), exact rational primal/dual LP + Z3 certification, **41 zero-Mathlib Core Lean 4 proofs**, and zero-shared-code cold-start hostile referees verified in CI:
>
> - **Classical-BV Multi-Prime Gap Ladder ($\theta < 1/2$):**
>   - **$H_2 \le 30{,}582$** ($k = 3{,}404$, deep 3-feature $(M_1, M_2, S)$ `mpmath.iv` certificate; also **$H_2 \le 30{,}596$** at $k=3{,}407$ via 3-feature + DFT pair-penalty, and flagship FLINT/Arb + Core Lean 4 **$H_2 \le 30{,}634$** at $k=3{,}409$) — [results/phase16/h2_3feat_deep_report.md](results/phase16/h2_3feat_deep_report.md), [results/phase16/h2_3feat_pair_report.md](results/phase16/h2_3feat_pair_report.md), [results/classical-bv-30634/README.md](results/classical-bv-30634/README.md)
>   - **$H_3 \le 2{,}618{,}282$** ($k = 196{,}150$, 3-feature $(M_1, M_2, S)$ + asymmetric Sutherland & tabu polishing; **9.47× smaller** than Polymath8b's `24,797,814`) — [results/phase16/h3_3feat_report.md](results/phase16/h3_3feat_report.md)
>   - **$H_4 \le 201{,}826{,}492$** ($k = 11{,}015{,}000$), **$H_5 \le 13{,}756{,}865{,}914$** ($k = 611\text{M}$), **$H_6 \le 899{,}875{,}746{,}098$** ($k = 33.735\text{B}$, `< 900B`), and **first-ever classical-BV $H_7 \le 57{,}566{,}468{,}271{,}806$** ($k = 1.868\text{T}$) — [results/phase16/h7_3feat_ladder_report.md](results/phase16/h7_3feat_ladder_report.md)
> - **Conditional EH ($\theta < 1, \varepsilon = 0$) & Sub-10k Crossing:** **$H_2 \le 270$** ($k=54$), **$H_3 \le 3{,}198$** ($k=445$), **$H_4 \le 31{,}890$**, **$H_5 \le 297{,}160$**; sub-10k crossing **$H_2 \le 9{,}960$** ($k=1{,}223$, $\theta^* = 0.5714$) alongside the formal standard-simplex barrier $\theta_{\min}^{\text{std}}(10{,}000) \ge 0.546689$ — [results/phase15/eh_multi_prime_records.md](results/phase15/eh_multi_prime_records.md), [results/phase13/h2_10k_barrier_proof.md](results/phase13/h2_10k_barrier_proof.md)
> - **Analytic Number Theory, Certified LP & Formal Verification Suite (109 Modules):** 4-feature sieve (`sieve_4feat_order_stat.py`), exact-oracle 5D/6D Harman LP, 2-parameter Guth–Maynard energy pricing (`5/39`), Chen–Wu switching LP ($C_{\text{Chen}} \ge 0.7438 C_2$), Shifted-Prime GPF, Sophie Germain LP, Thin-Set Primes (Friedlander–Iwaniec $a^2+b^4$, Heath-Brown $x^3+2y^3$), Artin's primitive roots (Hooley GRH + Heath-Brown 3-prime), Carmichael AGP, Brun $B_2$ + 39-digit $C_2$, Zero-Free PNT, Small/Large Prime Gaps, Maynard Restricted Digits, **41 Core Lean 4 certificates**, interactive frontier dashboard ([docs/index.html](docs/index.html)), arXiv supplementary bundle ([results/bundle_v2/](results/bundle_v2/)), and zero-shared-code cold-start referees (`scripts/cold_start_referee.py`, `scripts/cold_start_referee_v3.py`) — [ARCHITECTURE.md](ARCHITECTURE.md), [RELEASE_v1.0.0.md](RELEASE_v1.0.0.md), [CITATION.cff](CITATION.cff), [paper/main.tex](paper/main.tex)
>
> Reproduce the flagship FLINT/Arb certificate, cold-start hostile referees, and Phase 16–17 suites with:
> ```bash
> uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py
> uv run python scripts/cold_start_referee.py
> uv run python scripts/cold_start_referee_v3.py
> uv run pytest -k "phase16 or phase17" -v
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
