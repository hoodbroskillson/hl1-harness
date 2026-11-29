# `hl1-harness` Architecture & Module Index

`hl1-harness` is a computer-verified analytic number theory research platform for **First Hardy–Littlewood prime $k$-tuples**, **bounded gaps between primes ($H_r$)**, **short-interval primes (Baker–Harman–Pintz / Guth–Maynard)**, **zero-density & exponent-pair deduction**, and **formal Core Lean 4 verification**.

Every module in `src/hl1_harness/` across Phases 1–17 (109 modules total) is indexed below by mathematical layer.

---

## High-Level System Architecture

```mermaid
flowchart TD
    CLI["Layer 6: Unified Harness, Campaigns, Witness Registry & CLI"]
    SIEVE["Layer 1: Sieve, Interval / FLINT-Arb Certifiers & Admissible Tuples"]
    HARMAN["Layer 2: Harman Sieve, Buchstab Quadrature & Certified LP"]
    ZD["Layer 3: Zero-Density, Exponent Pairs, Circle Method & Chowla"]
    Z3["Layer 4: Z3 Feasibility, Dispersion Axioms, Adversarial Oracles & Synthesis"]
    LEAN["Layer 5: Core Lean 4 Formalization & Parallel Verification"]

    CLI --> SIEVE
    CLI --> HARMAN
    CLI --> ZD
    CLI --> Z3
    CLI --> LEAN

    ZD --> HARMAN
    Z3 --> HARMAN
    Z3 --> SIEVE
    SIEVE --> LEAN
    HARMAN --> LEAN
    ZD --> LEAN
```

### Verification-Trust Hierarchy

| Tier | Engine | Soundness Guarantee |
| :--- | :--- | :--- |
| **Tier 1 (Kernel-Checked)** | Core Lean 4 (`Init`-only, zero Mathlib, zero `sorry`/`axiom`/`native_decide`) | Kernel-checked combinatorial admissibility, LP weak duality, Farkas infeasibility, Buchstab packing soundness, and exact rational identities. |
| **Tier 2 (Exact Rational / Certified Interval)** | Python `fractions.Fraction`, `flint.arb` ball arithmetic, `mpmath.iv` outward-rounded interval arithmetic | Guaranteed two-sided enclosures (`lo <= true_value <= hi`) for Maynard–Tao $M_{k,\varepsilon}(F)$, Berry–Esseen layer-cake bounds, and Harman LP primal/dual certificates. |
| **Tier 3 (Formal SMT)** | `z3-solver` (`Optimize`, UNSAT cores, exact real/rational arithmetic) | Formal feasibility checking of dispersion axioms, Siegel-zero dichotomies, and zero-density / exponent-pair constraints. |
| **Tier 4 (Discovery / Acceleration)** | NumPy, SciPy HiGHS LP, FFT/RFFT, Rust PyO3/rayon (`rust_sieve`) | Rapid search, evolutionary optimization, and bit-packed Sutherland sieving; all candidate witnesses are promoted to Tiers 1–2 before certification. |

---

## Layer 1: Sieve, Interval / FLINT-Arb Certifiers & Admissible Tuples

Multidimensional Maynard–Tao and Polymath8b $\varepsilon$-enlarged simplex sieve evaluators, outward-rounded interval/ball-arithmetic certifiers (`mpmath.iv` and `flint.arb`), pair-penalty sieves, and narrow admissible $k$-tuple searchers.

| Module | Phase | Role |
| :--- | :---: | :--- |
| `singular_series.py` | 1 | Admissibility checks, Hardy–Littlewood singular series $\mathfrak{S}(\mathcal{H})$, and empirical prime $k$-tuple counting. |
| `sieve_optimizer.py` | 1 | Exact rational Maynard–Tao multidimensional sieve functionals $I_k(F)$, $J_k^{(m)}(F)$, $M_k(F)$ on $\Delta_k$. |
| `polymath8b_sieve.py` | 2 | Exact rational Polymath8b enlarged-support $\mathcal{R}_k(\varepsilon)$ and piecewise radial-shell sieve certifiers. |
| `high_precision_sieve.py` | 3 | Arbitrary-precision `mpmath` Cholesky/eigensolver, Maynard separable product ansatz, and Engelsma tuple searcher. |
| `interval_certifier.py` | 6 | Rigorous outward-rounded `mpmath.iv` interval-arithmetic certifier for separable Maynard–Tao bounds. |
| `multi_prime_gaps.py` | 6 | Bounded prime gaps certifier for $m \ge 2$ consecutive primes ($H_1, H_2, \dots$). |
| `tuple_records.py` | 6 | High-performance narrow admissible $k$-tuple record optimizer and $H(k)$ benchmark suite. |
| `large_k_tuples.py` | 7 | Large-$k$ Sutherland/Engelsma admissible tuple compressor. |
| `multipole_interval_sieve.py` | 7 | Cubic-Taylor outward-rounded `mpmath.iv` certifier and generalized separable product sieve. |
| `h3_h4_records.py` | 8 | Certified $H_3$ ($m=4$ BV) and $H_4$ ($m=5$ BV) multi-prime gap records. |
| `piecewise_h2_pusher.py` | 8 | Layer-cake Chernoff outward-rounded pusher for $H_2 = \liminf (p_{n+2} - p_n)$. |
| `denom_tight_h2.py` | 9 | Denominator-tightened and tilted Berry–Esseen outward-rounded $H_2$ certifier ($H_2 \le 142{,}464$ on standard simplex). |
| `eh_geh_frontier.py` | 9 | Conditional Elliott–Halberstam ($\theta = 1$) multi-prime frontier ($H_2 \dots H_5$). |
| `layercake_h3_h4_h5.py` | 9 | Layer-cake outward-rounded `mpmath.iv` certificates for $H_3, H_4, H_5$ on the standard simplex. |
| `functional_sieve_evolver.py` | 10 | Functional-space and program-synthesis sieve evolution engine. |
| `fast_tuple_engine.py` | 11 | Bit-packed `uint64` vectorized Sutherland and Engelsma $H(k)$ tuple compression engine. |
| `radial_smooth_certifier.py` | 11 | Radial-tilted non-separable large-$k$ sieve certifier. |
| `arb_enlarged_simplex.py` | 12 | 2D $(\max t_i, \sum t_i)$ $\varepsilon$-enlarged simplex periodized-DFT certifier (`flint.arb` / `mpmath.iv`). |
| `arb_layercake_fast.py` | 13 | C-speed FLINT/Arb ball-arithmetic layer-cake certifier. |
| `batch_vectorized_engine.py` | 13 | Batch-vectorized sieve proxy and Real-FFT Circle Method accelerator. |
| `h2_10k_barrier.py` | 13 | Exact $H_2 < 10{,}000$ standard-simplex barrier proof ($k_{\max}=1{,}498$, $\theta_{\min}^{\text{std}} \ge 0.546689$) and $\theta \mapsto H_2(\theta)$ frontier. |
| `h2_kaioken_pusher.py` | 13 | Classical-BV $H_2 \le 30{,}628$ ($k=3{,}408$), conditional $H_2 \le 9{,}996$ ($\theta^*=0.571444$), and EH $H_2 \le 276$ ($k=54$) pusher. |
| `h3_sutherland_tighten.py` | 13 | Unconditional classical-BV $H_3 \le 2{,}652{,}034$ ($k=198{,}500$) asymmetric bit-packed Sutherland tightening. |
| `native_sieve_bridge.py` | 13 | Rust PyO3/rayon bridge (`rust_sieve/src/lib.rs`) and zero-allocation NumPy sieve fallback. |
| `pair_penalty_sieve.py` | 13 | Rigorous pair-penalty and short-subcluster sieve engine. |
| `h2_3407_pusher.py` | 15 | Classical-BV $H_2$ push targeting $k = 3{,}407$ (diameter $30{,}622$) with sharper 2D/3-feature enlarged-simplex trials. |
| `smooth_moduli_sieve.py` | 15 | Smooth-moduli-restricted Maynard–Tao / Stadlmann ($\theta = 21/40$) sieve with rigorous Dickman/Buchstab efficiency loss. |
| `dft_pair_penalty.py` | 15 | Periodized-DFT outward-rounded `mpmath.iv` pair-penalty integral $K_k(F)/I_k(F)$ for 2D enlarged-simplex trials. |
| `h3_sub_2500k.py` | 15 | Classical-BV $H_3$ record pusher targeting $< 2{,}500{,}000$ via sharper $(A, d, \varepsilon)$ and multi-offset Sutherland sieving. |
| `h6_and_higher_gaps.py` | 15 | Classical-BV 2D enlarged-simplex outward-rounded certificates for $H_6$ ($m=7$) and tightened $H_4, H_5$. |
| `eh_multi_prime_push.py` | 15 | Conditional Elliott–Halberstam ($\theta < 1$, $\varepsilon = 0$) multi-prime record push for $H_3, H_4, H_5$. |
| `h2_3feat_deep.py` | 16 | Deep 3-feature $(M_1, M_2, S)$ classical-BV $H_2 \le 30{,}582$ ($k = 3{,}404$) certifier. |
| `h2_3feat_dft_pair.py` | 16 | 3-feature $(M_1, M_2, S)$ + exact periodized-DFT pair-penalty engine ($H_2 \le 30{,}596$ at $k=3{,}407$). |
| `h3_3feat_pusher.py` | 16 | 3-feature $(M_1, M_2, S)$ classical-BV $H_3 \le 2{,}618{,}282$ ($k = 196{,}150$) pusher. |
| `h7_3feat_ladder.py` | 16 | Classical-BV 3-feature multi-prime gap ladder: $H_4 \le 201.8\text{M}$, $H_5 \le 13.76\text{B}$, $H_6 \le 899.9\text{B}$, first-ever $H_7 \le 57.57\text{T}$. |
| `deep_tuple_compress.py` | 16 | Deep bit-packed Sutherland + multi-pass exact-bincount tabu tuple compression (`H_3 <= 3,198` EH, `H_2 <= 9,960` sub-10k). |
| `sieve_4feat_order_stat.py` | 17 | 4-feature $(M_1, M_2, M_3, S)$ order-statistic enlarged-simplex sieve with exact 4-case telescoping. |
| `bounded_gaps_ap.py` | 17 | Bounded prime gaps in arithmetic progressions $H_m(q, a)$ certifier. |
| `brun_twin_upper_sieve.py` | 17 | Outward-rounded `mpmath.iv` Brun's constant $B_2$, 39-digit twin-prime constant $C_2$, and upper-bound sieve certifier. |
| `large_prime_gaps_fgkmt.py` | 17 | Large gaps between primes: Rankin (1938) & FGKMT (2016/2018) sieve lab. |
| `explicit_prime_counting_iv.py` | 17 | Outward-rounded `mpmath.iv` explicit prime-counting ($\pi(x), \theta(x), p_n$) and elementary bounds certifier. |

*Companion non-package artifacts:* standalone FLINT/Arb certificate suite in `results/classical-bv-30634/` (`certificate.py`, `selftest.py`, `barrier.py`, `tuple-3409.txt`) and Rust crate in `rust_sieve/src/lib.rs`.

---

## Layer 2: Harman Sieve, Buchstab Quadrature & Certified LP

High-precision Buchstab $\omega(u)$ and Dickman $\rho(u)$ integrators, multi-dimensional Harman sieve decompositions (2D–5D), adaptive boundary-refining octrees, and dual-guided column-generation LPs certified with outward-rounded `mpmath.iv` enclosures and exact `Fraction` Farkas duality.

| Module | Phase | Role |
| :--- | :---: | :--- |
| `harman_sieve.py` | 4 | High-precision Buchstab/Dickman/linear-sieve functions and Harman-sieve decomposition evaluator (Chen $P_2$ vs. Twin Primes). |
| `coupled_harman.py` | 7 | Coupled Z3-dispersion to Harman/Chen $P_2$ Buchstab optimizer. |
| `short_interval_primes.py` | 8 | Primes in short intervals $[x, x + x^\theta]$ Harman-sieve and Z3 mean-value engine (Baker–Harman–Pintz $0.525$). |
| `harman_3d_trees.py` | 9 | 3D Harman Buchstab decomposition trees and obstruction-driven discovery loop. |
| `harman_lp_4d.py` | 11 | Continuous HiGHS LP and 4D adaptive Harman Buchstab solver. |
| `certified_harman_lp.py` | 12 | Interval-certified and exact rational-dual-verified 4D Harman LP + exponent-pair coupling engine. |
| `fast_z3_buchstab_cache.py` | 13 | Incremental Z3 context pooling and precomputed Buchstab cell-mass cache. |
| `harman_5d_adaptive.py` | 14 | Vectorized 5D Buchstab quadrature and adaptive boundary-refining octree engine (774x cell savings). |
| `harman_colgen_lp.py` | 14 | Dual-price-guided column-generation and fractional-weight Harman sieve LP solver with Farkas certification. |
| `octree_colgen_5d.py` | 15 | 5D adaptive Buchstab octree coupled directly into dual-guided column-generation LP with rational Farkas verification. |
| `goldbach_chen_certified.py` | 15 | Coupled Guth–Maynard zero-density + certified 4D Harman LP for Goldbach exceptional sets and Chen's constant $C_{\text{Chen}}$. |
| `bhp_exact_octree_lp.py` | 16 | Exact non-rectangular Z3 BHP + Guth–Maynard large-value oracle wired into the 5D adaptive Buchstab octree LP. |
| `harman_6d_adaptive.py` | 16 | Vectorized 6D Buchstab quadrature and adaptive boundary-refining octree engine ($I_5 = I_{5,6p} + I_6$). |
| `gm_energy_pricing.py` | 16 | 2-parameter Guth–Maynard (2024, Thm 1.1) energy dual pricing (`5/39` saving) for Buchstab cells. |
| `chen_wu_switching_lp.py` | 16 | Certified Chen–Wu variable-weight switching LP for $p + 2 = P_2$ ($C_{\text{Chen}} \ge 0.7438 C_2$). |
| `shifted_prime_gpf.py` | 16 | Certified greatest prime factor of shifted primes $P^+(p + 2) > p^\delta$ via 4D Harman LP + dispersion axioms. |
| `artin_primitive_root_lp.py` | 17 | Artin's primitive root conjecture: outward-rounded Hooley (GRH) densities + Z3/Fraction Heath-Brown (1986) 3-prime sieve. |
| `sophie_germain_lp.py` | 17 | Sophie Germain primes ($p, 2p+1$) parity barrier and Chen $2p+1 = P_2$ certified Harman LP. |
| `thin_primes_fi_hb.py` | 17 | Thin-set primes asymptotic sieve and bilinear lab (Friedlander–Iwaniec $a^2+b^4$, Heath-Brown $x^3+2y^3$). |

---

## Layer 3: Zero-Density, Exponent Pairs, Circle Method & Chowla

Exact rational zero-density deduction cascades (Ingham, Huxley, Guth–Maynard 2024, Bourgain, Heath-Brown), symbolic exponent-pair & spectral/Kloosterman Pareto hulls, Dirichlet polynomial large-value oracles, Circle Method major/minor-arc FFT laboratories, and 2-point Chowla / Matomäki–Radziwiłł diagnostics.

| Module | Phase | Role |
| :--- | :---: | :--- |
| `circle_method.py` | 4 | Hardy–Littlewood Circle Method laboratory with zero-padded exact Parseval FFT major/minor-arc decomposition. |
| `chowla_lab.py` | 4 | 2-point Chowla correlations, Matomäki–Radziwiłł short-interval variance, pretentious distance, and Tao entropy-decrement lab. |
| `goldbach_exceptional.py` | 8 | Goldbach exceptional set $E(X) \ll X^\Delta$ Z3 zero-density checker and FFT Circle Method lab. |
| `exponent_pair_engine.py` | 11 | Symbolic exponent-pair ($A$/$B$ van der Corput, Bourgain, Watt) and spectral/Kloosterman deduction engine. |
| `dirichlet_large_values.py` | 14 | Pointwise Guth–Maynard (2024) + Watt (1995) Dirichlet polynomial large-value asymptotic-region oracle. |
| `zero_density_antedb.py` | 14 | Guth–Maynard (2024) zero-density ($A_{\max} = 30/13 \implies \theta_{\text{ZD}} = 17/30$, $\theta_{\text{aa}} = 2/15$) & ANTEDB+ exact rational deduction engine. |
| `bhp_exact_large_values.py` | 15 | Exact piecewise non-rectangular large-value inequalities (Halász–Montgomery, Huxley, Heath-Brown, Watt, BHP, Guth–Maynard) in `Fraction` + Z3. |
| `almost_all_short_intervals.py` | 15 | Primes in almost-all short intervals $[x, x + x^\theta]$ combining Guth–Maynard $\theta_{\text{aa}} = 2/15$ with Matomäki–Radziwiłł variance bounds. |
| `linnik_constant_lp.py` | 15 | Heath-Brown / Xylouris sieve weights and Deuring–Heilbronn log-free zero-density constraints for Linnik's constant in Z3 + rational LP. |
| `divisor_zeta_antedb.py` | 15 | Higher-dimensional exponent tuples and Z3 Pareto-hull discovery for Dirichlet/Piltz divisor problems $\Delta, \Delta_k$ and $\mu(1/2)$. |
| `deep_divisor_moments.py` | 16 | Deep higher-dimensional exponent-tuple Pareto-hull search for Dirichlet/Piltz divisor $\Delta_k$ and $k$-th moments of $\zeta(1/2 + it)$. |
| `goldbach_minor_arc_lv.py` | 16 | Unified Goldbach minor-arc FFT Parseval + exact large-value exceptional-set engine with $1 \pm \lambda$ parity audits. |
| `restricted_digits_maynard.py` | 17 | Maynard (2019) primes with missing digits ($b=10$ vs $b=2,3,4$ $L^1$/parity wall) and outward-rounded Fourier $L^1$ norms. |
| `zero_free_pnt_antedb.py` | 17 | Zero-free region & explicit PNT error ANTEDB+ exact rational deduction cascade. |
| `small_gaps_pair_corr.py` | 17 | Montgomery pair-correlation and small prime gaps below average ($\liminf (p_{n+1}-p_n)/\log p_n$) lab. |
| `carmichael_agp_lab.py` | 17 | Carmichael numbers $C(x) \ge x^\beta$ AGP/Harman/Lichtman exponent cascade, Z3 verification, and Korselt audit. |

---

## Layer 4: Z3 Feasibility, Dispersion Axioms, Adversarial Oracles & Synthesis

Formal SMT exponent-feasibility checking, bilinear/trilinear dispersion axioms, Siegel-zero/pretentious dichotomy verifiers, parity-barrier adversarial oracles ($1 \pm \lambda(n)$, pretentious twists), and counterexample-guided synthesis (CEGIS) / obstruction-mining planners.

| Module | Phase | Role |
| :--- | :---: | :--- |
| `adversarial_oracle.py` | 1 | Adversarial arithmetic models ($1 \pm \lambda(n)$, Dirichlet characters $\chi$, Archimedean $n^{it}$) exposing parity-barrier blindness. |
| `exponent_checker.py` | 1 | Z3-backed exponent-feasibility and analytic number theory hypothesis checker (`BV`, `EH`, `GRH`, `TypeI`, `TypeII`, `MaynardTao`). |
| `bilinear_oracle.py` | 3 | Parameterized custom sieve and bilinear Type II weights (`selberg`, `vaughan_type_ii`, `chen_switching`) audited by `AdversarialOracle`. |
| `dispersion_axioms.py` | 3 | Z3-backed bilinear/trilinear dispersion exponent axioms (`BFI_bilinear`, `Zhang_smooth_dispersion`, `Polymath8a_TypeI_II_III`, `Maynard_trilinear_AP`). |
| `dichotomy_checker.py` | 4 | Z3 formal two-case Siegel-zero / pretentiousness dichotomy exhaustiveness verifier with gap counterexamples. |
| `symbolic_search.py` | 5 | Symbolic evolutionary search over Harman sieve trees, Circle Method mollifiers, and Z3 bilinear identities. |
| `cegis_synthesizer.py` | 10 | Counterexample-Guided Synthesis (CEGIS) driven by Z3 UNSAT cores and adversarial parity models. |
| `cross_route_synthesizer.py` | 10 | Cross-route synthesizer composing insights across the 7 research campaign routes. |
| `lemma_planner.py` | 10 | Backward-chaining "Minimum Missing Lemma" planner over `ObstructionGraph`. |
| `meta_obstruction_miner.py` | 10 | Meta-obstruction miner and structurally safe operator synthesizer. |
| `dispersion_beyond_0525.py` | 16 | Z3 symbolic search for smooth-moduli dispersion exponents beyond $\theta = 21/40 = 0.525$. |
| `chowla_cegis_barrier.py` | 16 | 2-point logarithmic Chowla & Matomäki–Radziwiłł–Tao CEGIS barrier lab mapping the Log $\to$ Cesàro missing lemma. |
| `trace_function_dispersion.py` | 17 | Fouvry–Kowalski–Michel (FKM 2014/2015) algebraic trace-function dispersion axiom lab. |
| `sieve_parity_atlas.py` | 17 | Unified sieve-parity obstruction atlas across Twin Primes, Goldbach, Sophie Germain, and $P_2$ problems. |

---

## Layer 5: Core Lean 4 Formalization & Parallel Verification

Zero-Mathlib, `Init`-only, `sorry`-free, `axiom`-free, `native_decide`-free Core Lean 4 certificate exporters, parallel compilation runners, and formal soundness proofs verified in GitHub Actions Lean 4 CI.

| Module | Phase | Role |
| :--- | :---: | :--- |
| `lean_export.py` | 5 | Pure Core Lean 4 certificate exporter for admissible $k$-tuples, cross-multiplied sieve thresholds, `WitnessRecord` bundles, and dichotomies. |
| `alpha_evolve_lean.py` | 11 | Live AlphaEvolve orchestrator and Core Lean 4 layer-cake summation-by-parts theorem exporter. |
| `lean_formal_3409.py` | 12 | Core Lean 4 formalizations for flagship $k=3{,}409, d=30{,}634$ admissibility, `lp_weak_duality`, and `farkas_primal_infeasible`. |
| `lean_parallel_exporter.py` | 13 | Parallel Lean 4 verification runner and sharded / balanced-tree chunk exporter for large-$k$ certificates. |
| `lean_buchstab_audit.py` | 14 | Core Lean 4 Buchstab packing soundness proof (`buchstab_packing_soundness.lean`) and `HostileHarmanAuditor`. |
| `lean_gm_and_records.py` | 15 | Core Lean 4 proofs for Guth–Maynard exact rational identities (`30/13`, `17/30`, `2/15`) and EH/conditional admissible tuple certificates ($k=54$, $k=1{,}223$). |
| `lean_3feat_and_3406.py` | 16 | Core Lean 4 proofs for $k=3{,}406$ ($d=30{,}606$) admissibility and universal 3-feature telescoping over `List Int`. |
| `lean_4feat_and_dusart.py` | 17 | Core Lean 4 proofs for 4-feature telescoping (`four_feature_telescoping.lean`) and exponent-pair algebra (`exponent_pair_algebra.lean`). |
| `lean_eh445_and_bounds.py` | 17 | Core Lean 4 proofs for EH $k=445$ admissible tuple and Selberg parity barrier (`results/phase17/lean_omega/`). |

*Compiled `.lean` certificate directories verified in CI (41 files):* `results/phase6/lean_tuples/`, `results/phase6/lean_gaps/`, `results/phase12/lean_3409/`, `results/phase13/lean_h2_barrier/`, `results/phase14/lean_harman/`, `results/phase15/lean_records/`, `results/phase16/lean_3feat/`, and `results/phase17/lean_omega/`.

---

## Layer 6: Unified Harness, Agent Loops, Witness Registry & CLI

Package entry points, JSON-in/JSON-out verification harness, append-only SHA-256 witness registry, persistent obstruction graph, Track A/B autonomous research loops, and the `hl1` CLI (`pyproject.toml` script entry point `hl1 = "hl1_harness.cli:main"`).

| Module | Phase | Role |
| :--- | :---: | :--- |
| `__init__.py` | 1 | Package metadata and top-level re-exports for `hl1_harness`. |
| `harness.py` | 1 | Unified `HL1Harness` verification kernel and `obstructions.jsonl` ledger. |
| `cli.py` | 1–13 | Unified `hl1` command-line interface exposing 40+ subcommands (`tuple`, `sieve`, `parity`, `check-claim`, `track-a`, `track-b`, `campaign`, `evolve-harman`, `export-lean`, etc.). |
| `track_a.py` | 2 | Track A evolutionary loop jointly optimizing Polymath8b/piecewise sieve ansätze and narrow admissible $k$-tuples. |
| `track_b.py` | 2 | Track B obstruction-driven proof loop (Decomposer + Hostile Referee + Cross-Domain Reframer). |
| `track_b_live.py` | 3 | Live Track B protocol with `WitnessEnforcedReferee`, interactive `TrackBStepper`, and `ExternalCommandBackend`. |
| `witness_registry.py` | 3 | Append-only SHA-256 `witnesses.jsonl` registry with tamper verification and Markdown/SVG HTML frontier dashboards. |
| `campaign_runner.py` | 5 | Persistent `ObstructionGraph` (`campaign_graph.json`) and autonomous multi-route research campaign runner. |
| `frontier_dashboard.py` | 16B | Zero-external-CDN interactive dark-mode GitHub Pages frontier dashboard generator (`docs/index.html`). |
| `witness_bundle_v2.py` | 17 | Automated arXiv supplementary data bundle v2 builder (`results/bundle_v2/`) with SHA-256 manifest. |

---

## Phase Evolution Summary (Phases 1–14 + 15)

| Phases | Milestone Theme |
| :---: | :--- |
| **1–3** | Verification kernel, Z3 exponent & dispersion axioms, adversarial parity oracles, Polymath8b $\mathcal{R}_k(\varepsilon)$, high-precision separable sieve, Engelsma search, Track A/B loops, SHA-256 witness registry. |
| **4–5** | Twin-Primes parity-breaking lab (Harman Buchstab, FFT Circle Method, 2-point Chowla, Siegel-zero dichotomy), Core Lean 4 exporter, symbolic search, multi-route campaign runner. |
| **6–9** | Outward-rounded `mpmath.iv` interval certifiers, Sutherland large-$k$ compression, tilted Berry–Esseen layer-cake ($H_2 \le 142{,}464 \dots H_5 \le 75.5\text{B}$), EH frontier, Short Intervals BHP `0.525`, Goldbach exceptional set, 3D Harman trees, arXiv paper & GitHub Actions CI. |
| **10–11** | CEGIS, lemma planner, cross-route synthesizer, meta-obstruction miner, bit-packed `uint64` Sutherland engine, 4D Harman HiGHS LP, symbolic exponent-pair engine, AlphaEvolve + Lean 4 layer-cake proof. |
| **12–13** | 2D $(\max t_i, \sum t_i)$ FLINT/Arb enlarged-simplex certifier: flagship $H_2 \le 30{,}634$ ($k=3{,}409$) & $H_2 \le 30{,}628$ ($k=3{,}408$), $H_3 \le 2{,}652{,}034$, $H_4 \le 218{,}198{,}956$, $H_5 \le 14{,}732{,}257{,}215$, $H_2 < 10{,}000$ formal barrier, Rust PyO3 sieve, parallel Lean 4 CI. |
| **14** | KAIOKEN x500 BHP `0.525` assault: Guth–Maynard (2024) exact rational zero-density cascade ($30/13 \to 17/30$), pointwise Dirichlet large-value oracle, 5D adaptive Buchstab octree, dual-guided column-generation LP with Farkas certification, Core Lean 4 Buchstab soundness proof. |
| **15** | `v1.0.0` publication release: multi-prime record pushes ($H_2, H_3, H_4, H_5, H_6$, EH, smooth-moduli, DFT pair-penalty), exact piecewise large-value & 5D octree-colgen coupling, almost-all short intervals, Linnik constant LP, divisor/zeta ANTEDB+, cold-start zero-shared-code referee, and `v1.0.0` citation/release package. |
