"""Command-line interface for the First Hardy-Littlewood verification harness (Phase 1, 2 & 3)."""

from __future__ import annotations

import argparse
import json
import sys

from hl1_harness.alpha_evolve_lean import AlphaEvolveOrchestrator
from hl1_harness.arb_layercake_fast import (
    DEFAULT_K15707_PARAMS,
    benchmark_layercake_backends,
    certify_layercake_fast,
)
from hl1_harness.batch_vectorized_engine import (
    BatchSieveProxy,
    benchmark_rfft_vs_fft,
)
from hl1_harness.bilinear_oracle import WeightSpec
from hl1_harness.campaign_runner import CampaignConfig, ObstructionGraph, ResearchCampaignRunner
from hl1_harness.cegis_synthesizer import CEGISTrackBBackend
from hl1_harness.circle_method import CircleMethodConfig
from hl1_harness.cross_route_synthesizer import CrossRouteSynthesizer
from hl1_harness.dichotomy_checker import (
    DichotomyClaim,
    cheating_case_a_preset,
    closed_dichotomy_preset,
    heath_brown_gap_preset,
)
from hl1_harness.dispersion_axioms import DispersionClaim
from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.exponent_pair_engine import ExponentPairEngine
from hl1_harness.fast_tuple_engine import sweep_fast_tuples
from hl1_harness.fast_z3_buchstab_cache import benchmark_z3_and_buchstab_cache
from hl1_harness.functional_sieve_evolver import FunctionalSieveEvolver
from hl1_harness.harman_lp_4d import HarmanLPSolver
from hl1_harness.harman_sieve import HarmanSieveEvaluator
from hl1_harness.harness import HL1Harness
from hl1_harness.lean_export import (
    export_admissible_tuple_lean,
    export_witness_record_lean,
    verify_lean_certificate,
)
from hl1_harness.lean_parallel_exporter import (
    export_sharded_admissible_tuple_lean,
    verify_lean_files_parallel,
)
from hl1_harness.lemma_planner import BackwardChainingLemmaPlanner
from hl1_harness.meta_obstruction_miner import MetaObstructionMiner, benchmark_search_compression
from hl1_harness.native_sieve_bridge import benchmark_native_vs_baseline
from hl1_harness.radial_smooth_certifier import certify_stadlmann_h2_record
from hl1_harness.multi_prime_gaps import render_multi_prime_markdown
from hl1_harness.symbolic_search import (
    BilinearIdentitySearcher,
    HarmanTreeEvolver,
    MollifierEvolver,
)
from hl1_harness.track_a import SieveEvolver, TrackAEvolutionLoop, TupleEvolver
from hl1_harness.track_b import ObstructionDrivenProofLoop
from hl1_harness.track_b_live import TrackBStepper
from hl1_harness.tuple_records import render_tuple_records_markdown, sweep_admissible_records
from hl1_harness.witness_registry import render_frontier_html, render_frontier_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hl1",
        description="First Hardy-Littlewood (Prime k-Tuples) Verification Harness (Phase 1-5)",
    )
    parser.add_argument(
        "--ledger",
        default="obstructions.jsonl",
        help="Path to the obstruction ledger JSONL file.",
    )
    parser.add_argument(
        "--witnesses",
        default="witnesses.jsonl",
        help="Path to the certified witness registry JSONL file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- Phase 1 Kernel Commands ---
    p_tuple = sub.add_parser("tuple", help="Check admissibility, singular series, and empirical counts.")
    p_tuple.add_argument("h", nargs="+", type=int, help="Offsets h_1 h_2 ... h_k")
    p_tuple.add_argument("--x", type=int, default=1_000_000, help="Upper bound x for empirical count.")

    p_sieve = sub.add_parser("sieve", help="Compute certified exact Maynard-Tao M_k bound on Delta_k.")
    p_sieve.add_argument("--k", type=int, required=True, help="Tuple size k >= 2.")
    p_sieve.add_argument("--degree", type=int, default=3, help="Symmetric polynomial degree.")
    p_sieve.add_argument("--max-denom", type=int, default=10_000, help="Rationalization denominator cap.")

    p_parity = sub.add_parser("parity", help="Test default Selberg sieve weight against parity models.")
    p_parity.add_argument("h", nargs="+", type=int, help="Offsets h_1 h_2 ... h_k")
    p_parity.add_argument("--x", type=int, default=50_000, help="Upper bound x.")

    p_claim = sub.add_parser("check-claim", help="Check a JSON ProofStepClaim with Z3.")
    p_claim.add_argument("--file", type=str, default=None, help="JSON file path (defaults to stdin).")

    # --- Phase 2: Track A & Track B Commands ---
    p_p8b = sub.add_parser(
        "polymath8b",
        help="Compute certified exact Polymath8b enlarged-support R_k(eps) M_k bound.",
    )
    p_p8b.add_argument("--k", type=int, required=True, help="Tuple size 2 <= k <= 5.")
    p_p8b.add_argument("--degree", type=int, default=2, help="Symmetric polynomial degree.")
    p_p8b.add_argument(
        "--eps",
        type=str,
        default=None,
        help="Enlargement parameter eps in [0, 1/(k-1)] or 1 for full R_k.",
    )
    p_p8b.add_argument("--no-piecewise-cap", action="store_true")
    p_p8b.add_argument("--max-denom", type=int, default=10_000)
    p_p8b.add_argument("--record-witness", action="store_true", help="Record certified result in witnesses.jsonl.")

    p_esieve = sub.add_parser(
        "evolve-sieve",
        help="Track A: Evolve Polymath8b R_k or piecewise radial-shell sieve ansätze.",
    )
    p_esieve.add_argument("--k", type=int, required=True)
    p_esieve.add_argument("--mode", choices=["auto", "polymath8b", "piecewise_radial"], default="auto")
    p_esieve.add_argument("--generations", type=int, default=6)
    p_esieve.add_argument("--max-degree", type=int, default=2)
    p_esieve.add_argument("--max-shells", type=int, default=3)
    p_esieve.add_argument("--seed", type=int, default=42)

    p_etuple = sub.add_parser("evolve-tuple", help="Track A: Evolve narrow admissible k-tuples.")
    p_etuple.add_argument("--k", type=int, required=True)
    p_etuple.add_argument("--generations", type=int, default=40)
    p_etuple.add_argument("--seed", type=int, default=42)

    p_ta = sub.add_parser("track-a", help="Run full Track A evolutionary loop.")
    p_ta.add_argument("--k", type=int, required=True)
    p_ta.add_argument("--mode", choices=["auto", "polymath8b", "piecewise_radial"], default="auto")
    p_ta.add_argument("--sieve-generations", type=int, default=6)
    p_ta.add_argument("--tuple-generations", type=int, default=30)
    p_ta.add_argument("--max-degree", type=int, default=2)
    p_ta.add_argument("--max-shells", type=int, default=3)
    p_ta.add_argument("--seed", type=int, default=42)
    p_ta.add_argument("--output", type=str, default=None)

    p_tb = sub.add_parser("track-b", help="Run Track B Obstruction-Driven Proof Loop.")
    p_tb.add_argument("--goal", type=str, required=True)
    p_tb.add_argument("--max-rounds", type=int, default=5)
    p_tb.add_argument("--cli-subprocess", action="store_true")
    p_tb.add_argument("--strict-unconditional", action="store_true")
    p_tb.add_argument("--output", type=str, default=None)

    # --- Phase 3: High-Precision, Dispersion, Bilinear Oracle, Witness Frontier & Live Stepper ---
    p_hp = sub.add_parser(
        "hp-sieve",
        help="Phase 3: Arbitrary-precision mpmath Maynard-Tao sieve certification.",
    )
    p_hp.add_argument("--k", type=int, required=True)
    p_hp.add_argument("--degree", type=int, default=3)
    p_hp.add_argument("--dps", type=int, default=80)
    p_hp.add_argument("--max-denom", type=int, default=10**6)
    p_hp.add_argument("--record-witness", action="store_true")

    p_sep = sub.add_parser(
        "separable",
        help="Phase 3: Maynard separable product ansatz g(t)=1/(1+At) rigorous certification.",
    )
    p_sep.add_argument("--k", type=int, required=True)
    p_sep.add_argument("--objective", choices=["rigorous", "numerical"], default="rigorous")
    p_sep.add_argument("--dps", type=int, default=80)
    p_sep.add_argument("--record-witness", action="store_true")

    p_eng = sub.add_parser(
        "engelsma",
        help="Phase 3: Engelsma/Schinzel-Sierpinski narrow admissible k-tuple search.",
    )
    p_eng.add_argument("--k", type=int, required=True)
    p_eng.add_argument("--seed", type=int, default=42)

    p_disp = sub.add_parser(
        "dispersion",
        help="Phase 3: Check and optimize a Z3 bilinear/trilinear DispersionClaim JSON.",
    )
    p_disp.add_argument("--file", type=str, default=None, help="JSON file path (defaults to stdin).")

    p_bilin = sub.add_parser(
        "bilinear-parity",
        help="Phase 3: Evaluate a parameterized Selberg/Vaughan/Chen sieve weight against parity models.",
    )
    p_bilin.add_argument("h", nargs="+", type=int, help="Offsets h_1 ... h_k")
    p_bilin.add_argument(
        "--kind",
        choices=["selberg", "vaughan_type_ii", "chen_switching"],
        default="selberg",
    )
    p_bilin.add_argument("--x", type=int, default=30_000)

    p_front = sub.add_parser(
        "frontier",
        help="Phase 3: Render certified witness & obstruction frontier (json, markdown, or html).",
    )
    p_front.add_argument("--format", choices=["json", "markdown", "html"], default="json")
    p_front.add_argument("--output", type=str, default=None)

    p_tbc = sub.add_parser(
        "track-b-context",
        help="Phase 3: Emit live Track B JSON context (obstructions, witnesses, schema) for an external agent.",
    )
    p_tbc.add_argument("--goal", type=str, required=True)
    p_tbc.add_argument("--max-obstructions", type=int, default=20)

    p_tbs = sub.add_parser(
        "track-b-step",
        help="Phase 3: Submit a single ProofStepClaim JSON to the WitnessEnforcedReferee.",
    )
    p_tbs.add_argument("--file", type=str, default=None, help="JSON file path (defaults to stdin).")
    p_tbs.add_argument("--no-require-witness", action="store_true")
    p_tbs.add_argument("--cli-subprocess", action="store_true")
    p_tbs.add_argument("--strict-unconditional", action="store_true")

    # --- Phase 4: Twin-Primes Parity-Breaking Lab ---
    p_harman = sub.add_parser(
        "harman",
        help="Phase 4: Evaluate Chen / Twin Primes Harman-sieve Buchstab decomposition.",
    )
    p_harman.add_argument(
        "--preset",
        choices=["chen", "twin_naive", "twin_type_ii"],
        default="twin_naive",
    )
    p_harman.add_argument("--type-ii-min", type=float, default=0.25)
    p_harman.add_argument("--type-ii-max", type=float, default=0.35)

    p_circle = sub.add_parser(
        "circle",
        help="Phase 4: Run FFT Hardy-Littlewood circle method major/minor-arc parity lab.",
    )
    p_circle.add_argument("--x", type=int, default=32_768)
    p_circle.add_argument("--shift-h", type=int, default=2)
    p_circle.add_argument("--major-Q", type=int, default=12)

    p_chowla = sub.add_parser(
        "chowla",
        help="Phase 4: Run 2-point Chowla, Matomaki-Radziwill, pretentious distance, and entropy-decrement lab.",
    )
    p_chowla.add_argument("--max-n", type=int, default=50_000)
    p_chowla.add_argument("--shift-h", type=int, default=2)
    p_chowla.add_argument("--H", type=int, default=500)

    p_dich = sub.add_parser(
        "dichotomy",
        help="Phase 4: Verify a Z3 Siegel-zero / pretentiousness two-case dichotomy.",
    )
    p_dich.add_argument(
        "--preset",
        choices=["heath_brown_gap", "cheating_case_a", "closed"],
        default=None,
    )
    p_dich.add_argument("--file", type=str, default=None, help="JSON file path (defaults to stdin if no preset).")

    # --- Phase 5: Lean 4 Export, Symbolic Search & Research Campaign Runner ---
    p_lean = sub.add_parser(
        "export-lean",
        help="Phase 5: Export a standalone core Lean 4 certificate for a witness or admissible tuple.",
    )
    p_lean.add_argument("--witness-id", type=str, default=None, help="Witness ID from witnesses.jsonl.")
    p_lean.add_argument("--tuple", nargs="+", type=int, default=None, dest="h_tuple", help="Admissible k-tuple offsets.")
    p_lean.add_argument("--output", type=str, default=None, help="Optional .lean output file path.")

    p_eharman = sub.add_parser(
        "evolve-harman",
        help="Phase 5: Evolve symbolic Harman-sieve Buchstab decomposition trees.",
    )
    p_eharman.add_argument("--target", choices=["chen_P2", "twin_primes"], default="twin_primes")
    p_eharman.add_argument("--type-ii-min", type=float, default=0.25)
    p_eharman.add_argument("--type-ii-max", type=float, default=0.35)
    p_eharman.add_argument("--generations", type=int, default=8)
    p_eharman.add_argument("--seed", type=int, default=42)

    p_emoll = sub.add_parser(
        "evolve-mollifier",
        help="Phase 5: Evolve Circle Method Dirichlet mollifiers against true primes & 1+lambda.",
    )
    p_emoll.add_argument("--x", type=int, default=8192)
    p_emoll.add_argument("--shift-h", type=int, default=2)
    p_emoll.add_argument("--generations", type=int, default=6)
    p_emoll.add_argument("--seed", type=int, default=42)

    p_sid = sub.add_parser(
        "search-identities",
        help="Phase 5: Search Vaughan/Heath-Brown bilinear splits via Z3 DispersionChecker.",
    )
    p_sid.add_argument(
        "--regime",
        choices=["BFI_bilinear", "Zhang_smooth_dispersion", "Polymath8a_TypeI_II_III", "Maynard_trilinear_AP"],
        default="BFI_bilinear",
    )

    p_camp = sub.add_parser(
        "campaign",
        help="Phase 5: Run a multi-route Twin Primes / HL1 research campaign with ObstructionGraph.",
    )
    p_camp.add_argument("--goal", type=str, default="twin primes")
    p_camp.add_argument(
        "--routes",
        nargs="+",
        default=["harman", "dispersion", "circle", "chowla", "dichotomy", "sieve_frontier", "track_b"],
    )
    p_camp.add_argument("--graph", type=str, default="campaign_graph.json")
    p_camp.add_argument("--output-dir", type=str, default=None)
    p_camp.add_argument("--sieve-k", type=int, default=3)
    p_camp.add_argument("--circle-x", type=int, default=8192)
    p_camp.add_argument("--chowla-max-n", type=int, default=20_000)

    # --- Phase 6: Narrow Admissible k-Tuple Records & Multi-Prime Bounded Gaps ---
    p_nt = sub.add_parser(
        "narrow-tuple",
        help="Phase 6: High-performance narrow admissible k-tuple H(k) record sweep.",
    )
    p_nt.add_argument("--ks", nargs="+", type=int, required=True, help="List of tuple sizes k >= 2.")
    p_nt.add_argument("--seed", type=int, default=42)
    p_nt.add_argument("--prime-windows", type=int, default=2_000)
    p_nt.add_argument("--ils-kicks", type=int, default=12)
    p_nt.add_argument("--export-lean-dir", type=str, default=None)
    p_nt.add_argument("--format", choices=["json", "markdown"], default="json")

    p_mpg = sub.add_parser(
        "multi-prime-gaps",
        help="Phase 6: Certify (k, M_k, H(k)) bounded prime gap triples for m >= 2 consecutive primes.",
    )
    p_mpg.add_argument("--m-values", nargs="+", type=int, default=[2, 3, 4, 5])
    p_mpg.add_argument("--regimes", nargs="+", choices=["BV", "EH"], default=["BV", "EH"])
    p_mpg.add_argument("--dps", type=int, default=80)
    p_mpg.add_argument("--export-lean-dir", type=str, default=None)
    p_mpg.add_argument("--seed", type=int, default=42)
    p_mpg.add_argument("--format", choices=["json", "markdown"], default="json")

    # --- Phase 10: Novel Thought-Pattern Engines ---
    p_ef = sub.add_parser(
        "evolve-functional",
        help="Phase 10: AlphaEvolve-style functional-space sieve evolution with mpmath.iv certification.",
    )
    p_ef.add_argument("--k", type=int, required=True)
    p_ef.add_argument("--m", type=int, default=3)
    p_ef.add_argument("--theta", type=float, default=0.5)
    p_ef.add_argument("--generations", type=int, default=6)
    p_ef.add_argument("--seed", type=int, default=42)
    p_ef.add_argument("--format", choices=["json", "markdown"], default="json")

    p_cegis = sub.add_parser(
        "cegis-track-b",
        help="Phase 10: Run Track B with Z3 UNSAT-core & adversarial-counterexample CEGIS backend.",
    )
    p_cegis.add_argument("--goal", type=str, required=True)
    p_cegis.add_argument("--max-rounds", type=int, default=5)
    p_cegis.add_argument("--strict-unconditional", action="store_true")
    p_cegis.add_argument("--format", choices=["json", "markdown"], default="json")

    p_plan = sub.add_parser(
        "plan-lemmas",
        help="Phase 10: Backward-chaining beam search for minimum missing analytic lemmas.",
    )
    p_plan.add_argument(
        "--goal",
        choices=["twin_primes", "chen_P2", "short_interval_0525", "dichotomy_closure", "prime_gap_k"],
        required=True,
    )
    p_plan.add_argument("--beam-width", type=int, default=4)
    p_plan.add_argument("--max-depth", type=int, default=3)
    p_plan.add_argument("--graph", type=str, default=None)
    p_plan.add_argument("--format", choices=["json", "markdown"], default="json")

    p_cr = sub.add_parser(
        "cross-route",
        help="Phase 10: Cross-route synthesis (dispersion->Harman3D/dichotomy/Goldbach & Chowla->mollifier).",
    )
    p_cr.add_argument(
        "--regimes",
        nargs="+",
        default=["BFI_bilinear", "Polymath8a_TypeI_II_III", "Maynard_trilinear_AP"],
    )
    p_cr.add_argument("--chowla-x", type=int, default=2048)
    p_cr.add_argument("--graph", type=str, default=None)
    p_cr.add_argument("--format", choices=["json", "markdown"], default="json")

    p_mine = sub.add_parser(
        "mine-obstructions",
        help="Phase 10: Mine obstructions.jsonl / campaign_graph.json into dead-end invariants & safe operators.",
    )
    p_mine.add_argument("--graph", type=str, default="campaign_graph.json")
    p_mine.add_argument("--benchmark", action="store_true", help="Also run search-space compression benchmark.")
    p_mine.add_argument("--seed", type=int, default=42)
    p_mine.add_argument("--format", choices=["json", "markdown"], default="json")

    # --- Phase 11: KAIOKEN x100 (Tier 1 & Tier 2) Engines ---
    p_stad = sub.add_parser(
        "stadlmann-h2",
        help="Phase 11: Radial-tilted / smooth-moduli (theta=0.525) outward-rounded H_2 record certifier.",
    )
    p_stad.add_argument("--k", type=int, default=9150)
    p_stad.add_argument("--rho", type=float, default=0.0)
    p_stad.add_argument("--format", choices=["json", "markdown"], default="json")

    p_lp4 = sub.add_parser(
        "harman-lp-4d",
        help="Phase 11: Global 2D/3D/4D Harman Buchstab HiGHS LP solver for short intervals.",
    )
    p_lp4.add_argument("--format", choices=["json", "markdown"], default="json")

    p_ft = sub.add_parser(
        "fast-tuples",
        help="Phase 11: Bit-packed uint64 vectorized Sutherland sieve + incremental tabu polisher.",
    )
    p_ft.add_argument("--ks", nargs="+", type=int, default=[50, 100, 500, 2000])
    p_ft.add_argument("--seed", type=int, default=42)
    p_ft.add_argument("--format", choices=["json", "markdown"], default="json")

    p_ep = sub.add_parser(
        "exponent-pairs",
        help="Phase 11: Symbolic van der Corput A/B + Bourgain Pareto hull & Z3 spectral/Kloosterman engine.",
    )
    p_ep.add_argument("--max-depth", type=int, default=4)
    p_ep.add_argument("--spectral", choices=["kim_sarnak", "selberg"], default="kim_sarnak")
    p_ep.add_argument("--format", choices=["json", "markdown"], default="json")

    p_ae = sub.add_parser(
        "alpha-evolve",
        help="Phase 11: Closed-loop AlphaEvolve (Z3 + Adversarial + mpmath.iv + Core Lean 4 Layer-Cake).",
    )
    p_ae.add_argument("--k", type=int, default=105)
    p_ae.add_argument("--m", type=int, default=2)
    p_ae.add_argument("--theta", type=float, default=0.5)
    p_ae.add_argument("--rounds", type=int, default=3)
    p_ae.add_argument("--format", choices=["json", "markdown"], default="json")

    # --- Phase 13: Ultra Instinct Speedup Engines ---
    p_arb = sub.add_parser(
        "arb-certify",
        help="Phase 13: C-speed FLINT/Arb (with mpmath.iv fallback) layer-cake Chernoff certifier.",
    )
    p_arb.add_argument("--k", type=int, default=15707)
    p_arb.add_argument("--threshold", type=float, default=8.0)
    p_arb.add_argument("--n-layers", type=int, default=192)
    p_arb.add_argument("--n-subintervals", type=int, default=512)
    p_arb.add_argument("--prec-bits", type=int, default=128)
    p_arb.add_argument("--backend", choices=["auto", "flint_arb", "mpmath_iv"], default="auto")
    p_arb.add_argument("--benchmark", action="store_true", help="Benchmark fast backend vs baseline.")
    p_arb.add_argument("--format", choices=["json", "markdown"], default="json")

    p_ns = sub.add_parser(
        "native-sieve",
        help="Phase 13: Rust PyO3/rayon or preallocated zero-alloc NumPy Sutherland sieve benchmark.",
    )
    p_ns.add_argument("--ks", nargs="+", type=int, default=[100, 500, 2000])
    p_ns.add_argument("--seed", type=int, default=42)
    p_ns.add_argument("--format", choices=["json", "markdown"], default="json")

    p_lp = sub.add_parser(
        "lean-parallel",
        help="Phase 13: Parallel Lean 4 verifier and sharded Core Lean 4 admissible-tuple exporter.",
    )
    p_lp.add_argument("--paths", nargs="+", type=str, default=None, help="Existing .lean files to verify in parallel.")
    p_lp.add_argument("--tuple", nargs="+", type=int, default=None, dest="h_tuple", help="Admissible k-tuple offsets to shard.")
    p_lp.add_argument("--shard-size", type=int, default=64)
    p_lp.add_argument("--output-dir", type=str, default=None)
    p_lp.add_argument("--max-workers", type=int, default=None)
    p_lp.add_argument("--format", choices=["json", "markdown"], default="json")

    p_z3c = sub.add_parser(
        "z3-cache-bench",
        help="Phase 13: Incremental Z3 context pool & Buchstab 3D/4D cell-mass cache benchmark.",
    )
    p_z3c.add_argument("--n-z3-queries", type=int, default=40)
    p_z3c.add_argument("--n-buchstab-rounds", type=int, default=4)
    p_z3c.add_argument("--format", choices=["json", "markdown"], default="json")

    p_bt = sub.add_parser(
        "batch-turbo",
        help="Phase 13: Batch-vectorized sieve evolution proxy & Real-FFT Circle Method benchmark.",
    )
    p_bt.add_argument("--mode", choices=["evolve", "rfft", "both"], default="both")
    p_bt.add_argument("--k", type=int, default=10)
    p_bt.add_argument("--generations", type=int, default=10)
    p_bt.add_argument("--pop-size", type=int, default=32)
    p_bt.add_argument("--x", type=int, default=4096)
    p_bt.add_argument("--shift-h", type=int, default=2)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.add_argument("--format", choices=["json", "markdown"], default="json")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    harness = HL1Harness(ledger_path=args.ledger, witnesses_path=args.witnesses)

    if args.command == "tuple":
        res = harness.verify_tuple(args.h, x=args.x)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.admissible else 1

    if args.command == "sieve":
        res = harness.optimize_maynard_tao(
            k=args.k, degree=args.degree, max_denominator=args.max_denom
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "parity":
        res = harness.verify_sieve_weight_parity(args.h, x=args.x)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "check-claim":
        raw = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
        data = json.loads(raw)
        claim = ProofStepClaim(**data)
        res = harness.verify_proof_step(claim)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if (res.feasible and not res.parity_barrier_flag) else 1

    if args.command == "polymath8b":
        res = harness.optimize_polymath8b(
            k=args.k,
            degree=args.degree,
            eps=args.eps,
            piecewise_cap=not args.no_piecewise_cap,
            max_denominator=args.max_denom,
        )
        if args.record_witness:
            harness.witnesses.record(
                k=res.k,
                ansatz_type="polymath8b",
                M_k_exact=res.M_k_exact,
                M_k_float=res.M_k_float,
                basis_labels=res.basis_labels,
                coefficients_exact=res.coefficients_exact,
                regime="Generalized_EH" if res.beats_eh_threshold else None,
            )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "evolve-sieve":
        evolver = SieveEvolver(k=args.k, mode=args.mode, seed=args.seed)
        res = evolver.evolve(
            generations=args.generations,
            max_degree=args.max_degree,
            max_shells=args.max_shells,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "evolve-tuple":
        evolver = TupleEvolver(k=args.k, seed=args.seed)
        res = evolver.evolve(generations=args.generations)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "track-a":
        loop = TrackAEvolutionLoop(harness=harness, seed=args.seed)
        res = loop.run(
            k=args.k,
            mode=args.mode,
            sieve_generations=args.sieve_generations,
            tuple_generations=args.tuple_generations,
            max_degree=args.max_degree,
            max_shells=args.max_shells,
            output_path=args.output,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "track-b":
        loop = ObstructionDrivenProofLoop(
            harness=harness,
            use_cli_subprocess=args.cli_subprocess,
            allow_conditional=not args.strict_unconditional,
        )
        res = loop.run(goal=args.goal, max_rounds=args.max_rounds, output_path=args.output)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.accepted else 1

    if args.command == "hp-sieve":
        res = harness.optimize_high_precision(
            k=args.k, degree=args.degree, dps=args.dps, max_denominator=args.max_denom
        )
        if args.record_witness:
            harness.witnesses.record(
                k=res.k,
                ansatz_type="high_precision",
                M_k_exact=res.certified_M_k_exact,
                M_k_float=res.certified_M_k,
                basis_labels=[f"m_{p}" for p in res.basis_partitions],
                coefficients_exact=res.coefficients_exact,
                regime="unconditional_BV" if res.beats_bv_threshold else "Elliott_Halberstam",
            )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "separable":
        res = harness.optimize_separable(k=args.k, objective=args.objective, dps=args.dps)
        if args.record_witness:
            m_val = res.chernoff_lower_bound
            harness.witnesses.record(
                k=res.k,
                ansatz_type="separable_product",
                M_k_exact=f"{m_val:.12f}",
                M_k_float=m_val,
                basis_labels=[f"g(t)=1/(1+{res.A:.6f}*t) on [0,{res.T:.6f}]"],
                coefficients_exact=["1"],
                regime="unconditional_BV" if res.beats_bv_rigorous else "Elliott_Halberstam",
            )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "engelsma":
        res = harness.search_engelsma_tuple(k=args.k, seed=args.seed)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "dispersion":
        raw = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
        data = json.loads(raw)
        claim = DispersionClaim(**data)
        res = harness.verify_dispersion(claim)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.feasible else 1

    if args.command == "bilinear-parity":
        spec = WeightSpec(kind=args.kind, params={}, name=f"{args.kind}_cli")
        res = harness.evaluate_bilinear_weight(args.h, spec=spec, x=args.x)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "frontier":
        summary = harness.frontier_summary()
        if args.format == "json":
            text = json.dumps(summary, indent=2)
            if args.output:
                open(args.output, "w", encoding="utf-8").write(text)
            print(text)
        elif args.format == "markdown":
            md = render_frontier_markdown(summary)
            if args.output:
                open(args.output, "w", encoding="utf-8").write(md)
            print(md)
        else:
            html = render_frontier_html(summary, output_path=args.output)
            if not args.output:
                print(html)
        return 0

    if args.command == "track-b-context":
        ctx = TrackBStepper.get_context(
            goal=args.goal,
            ledger_path=args.ledger,
            witnesses_path=args.witnesses,
            max_obstructions=args.max_obstructions,
        )
        print(json.dumps(ctx, indent=2))
        return 0

    if args.command == "track-b-step":
        raw = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
        claim_data = json.loads(raw)
        out = TrackBStepper.submit_step(
            claim_data=claim_data,
            ledger_path=args.ledger,
            witnesses_path=args.witnesses,
            require_witness=not args.no_require_witness,
            use_cli_subprocess=args.cli_subprocess,
            allow_conditional=not args.strict_unconditional,
        )
        print(json.dumps(out, indent=2))
        return 0 if out["next_action"] == "DONE" else 1

    if args.command == "harman":
        if args.preset == "chen":
            spec = HarmanSieveEvaluator.chen_baseline_spec()
        elif args.preset == "twin_type_ii":
            spec = HarmanSieveEvaluator.twin_primes_hypothetical_type_ii_spec(
                args.type_ii_min, args.type_ii_max
            )
        else:
            spec = HarmanSieveEvaluator.twin_primes_naive_spec()
        res = harness.evaluate_harman(spec)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if (res.legal and res.deficit_to_zero == 0.0) else 1

    if args.command == "circle":
        cfg = CircleMethodConfig(x=args.x, shift_h=args.shift_h, major_Q=args.major_Q)
        res = harness.run_circle_method(cfg)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "chowla":
        res = harness.run_chowla_suite(max_n=args.max_n, shift_h=args.shift_h, H=args.H)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "dichotomy":
        if args.preset == "heath_brown_gap":
            claim = heath_brown_gap_preset()
        elif args.preset == "cheating_case_a":
            claim = cheating_case_a_preset()
        elif args.preset == "closed":
            claim = closed_dichotomy_preset()
        else:
            raw = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
            claim = DichotomyClaim(**json.loads(raw))
        res = harness.verify_dichotomy(claim)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.dichotomy_valid else 1

    if args.command == "export-lean":
        if args.witness_id:
            rec = harness.witnesses.get(args.witness_id)
            if rec is None:
                print(json.dumps({"error": f"Witness {args.witness_id!r} not found."}))
                return 1
            cert = export_witness_record_lean(rec)
        elif args.h_tuple:
            cert = export_admissible_tuple_lean(args.h_tuple)
        else:
            print(json.dumps({"error": "Provide either --witness-id or --tuple."}))
            return 1
        cert = verify_lean_certificate(cert, output_path=args.output)
        print(json.dumps(cert.to_dict(), indent=2))
        return 0 if cert.verified_by_lean is not False else 1

    if args.command == "evolve-harman":
        evolver = HarmanTreeEvolver(seed=args.seed)
        res = evolver.evolve(
            target=args.target,
            type_ii_min=args.type_ii_min,
            type_ii_max=args.type_ii_max,
            generations=args.generations,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "evolve-mollifier":
        evolver = MollifierEvolver(
            config=CircleMethodConfig(x=args.x, shift_h=args.shift_h),
            seed=args.seed,
        )
        res = evolver.evolve(generations=args.generations)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "search-identities":
        searcher = BilinearIdentitySearcher()
        res = searcher.search(regime=args.regime)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "campaign":
        cfg = CampaignConfig(
            goal=args.goal,
            routes=args.routes,
            sieve_k=args.sieve_k,
            circle_x=args.circle_x,
            chowla_max_n=args.chowla_max_n,
        )
        if args.output_dir:
            runner = ResearchCampaignRunner(
                output_dir=args.output_dir,
                graph_path=args.graph if args.graph != "campaign_graph.json" else None,
            )
        else:
            runner = ResearchCampaignRunner(
                harness=harness,
                output_dir=".",
                graph_path=args.graph,
            )
        report = runner.run(cfg)
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "narrow-tuple":
        res = sweep_admissible_records(
            ks=args.ks,
            seed=args.seed,
            prime_windows=args.prime_windows,
            ils_kicks=args.ils_kicks,
            export_lean_dir=args.export_lean_dir,
        )
        if args.format == "markdown":
            print(render_tuple_records_markdown(res))
        else:
            print(json.dumps(res, indent=2))
        return 0

    if args.command == "multi-prime-gaps":
        res = harness.run_multi_prime_campaign(
            m_values=args.m_values,
            regimes=args.regimes,
            export_lean_dir=args.export_lean_dir,
            dps=args.dps,
            seed=args.seed,
        )
        if args.format == "markdown":
            print(render_multi_prime_markdown(res))
        else:
            print(json.dumps(res, indent=2))
        return 0

    if args.command == "evolve-functional":
        evolver = FunctionalSieveEvolver()
        report = evolver.evolve(
            k=args.k,
            m=args.m,
            theta=args.theta,
            generations=args.generations,
            seed=args.seed,
        )
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "cegis-track-b":
        backend = CEGISTrackBBackend()
        loop = ObstructionDrivenProofLoop(
            harness=harness,
            backend=backend,
            strict_unconditional=args.strict_unconditional,
        )
        run_res = loop.run(goal=args.goal, max_rounds=args.max_rounds)
        if args.format == "markdown":
            print(backend.render_markdown())
        else:
            print(
                json.dumps(
                    {"track_b": run_res.to_dict(), "cegis": backend.to_dict()},
                    indent=2,
                )
            )
        return 0 if run_res.accepted else 1

    if args.command == "plan-lemmas":
        graph = ObstructionGraph(args.graph) if args.graph else ObstructionGraph()
        planner = BackwardChainingLemmaPlanner(
            graph=graph,
            beam_width=args.beam_width,
            max_depth=args.max_depth,
        )
        plan_res = planner.plan(args.goal)
        if args.graph:
            graph.save()
        if args.format == "markdown":
            print(plan_res.render_markdown())
        else:
            print(json.dumps(plan_res.to_dict(), indent=2))
        return 0

    if args.command == "cross-route":
        graph = ObstructionGraph(args.graph) if args.graph else ObstructionGraph()
        synth = CrossRouteSynthesizer(graph=graph)
        report = synth.run(regimes=args.regimes, chowla_x=args.chowla_x)
        if args.graph:
            graph.save()
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "mine-obstructions":
        miner = MetaObstructionMiner()
        if args.ledger:
            from pathlib import Path

            if Path(args.ledger).exists():
                miner.ingest_ledger(args.ledger)
        if args.graph:
            from pathlib import Path

            if Path(args.graph).exists():
                miner.ingest_graph_file(args.graph)
        report = miner.mine()
        bench = (
            benchmark_search_compression(report.invariants, seed=args.seed)
            if args.benchmark
            else None
        )
        if args.format == "markdown":
            print(report.render_markdown())
            if bench is not None:
                print("\n" + bench.render_markdown())
        else:
            payload = {"mining": report.to_dict()}
            if bench is not None:
                payload["benchmark"] = bench.to_dict()
            print(json.dumps(payload, indent=2))
        return 0

    if args.command == "stadlmann-h2":
        report = certify_stadlmann_h2_record(k=args.k, rho=args.rho)
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "harman-lp-4d":
        solver = HarmanLPSolver()
        res = solver.run_short_interval_benchmark()
        if args.format == "markdown":
            print(res.get("markdown", json.dumps(res, indent=2)))
        else:
            print(json.dumps(res, indent=2))
        return 0

    if args.command == "fast-tuples":
        bench = sweep_fast_tuples(k_values=args.ks, seed=args.seed)
        if args.format == "markdown":
            print(bench.render_markdown())
        else:
            print(json.dumps(bench.to_dict(), indent=2))
        return 0

    if args.command == "exponent-pairs":
        engine = ExponentPairEngine()
        report = engine.run_deduction(
            max_depth=args.max_depth,
            spectral_assumption=args.spectral,
        )
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "alpha-evolve":
        orch = AlphaEvolveOrchestrator()
        report = orch.run(
            k=args.k,
            m=args.m,
            theta=args.theta,
            rounds=args.rounds,
        )
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "arb-certify":
        if args.benchmark:
            bench = benchmark_layercake_backends(
                k=args.k,
                threshold=args.threshold,
                n_layers=args.n_layers,
                n_subintervals=args.n_subintervals,
                prec_bits=args.prec_bits,
                backend=args.backend,
            )
            if args.format == "markdown":
                print(bench.render_markdown())
            else:
                print(json.dumps(bench.to_dict(), indent=2))
            return 0 if bench.both_certified else 1
        res = certify_layercake_fast(
            k=args.k,
            A1=DEFAULT_K15707_PARAMS["A1"],
            B1=DEFAULT_K15707_PARAMS["B1"],
            beta1=DEFAULT_K15707_PARAMS["beta1"],
            T=DEFAULT_K15707_PARAMS["T"],
            threshold=args.threshold,
            n_layers=args.n_layers,
            n_subintervals=args.n_subintervals,
            prec_bits=args.prec_bits,
            backend=args.backend,
        )
        if args.format == "markdown":
            print(res.render_markdown())
        else:
            print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.certified_above_threshold else 1

    if args.command == "native-sieve":
        bench = benchmark_native_vs_baseline(k_values=tuple(args.ks), seed=args.seed)
        if args.format == "markdown":
            print(bench.render_markdown())
        else:
            print(json.dumps(bench.to_dict(), indent=2))
        return 0 if bench.all_admissible else 1

    if args.command == "lean-parallel":
        if args.h_tuple:
            manifest = export_sharded_admissible_tuple_lean(
                args.h_tuple,
                shard_size=args.shard_size,
                output_dir=args.output_dir,
            )
            verify_report = (
                verify_lean_files_parallel(
                    manifest.shard_paths,
                    max_workers=args.max_workers,
                )
                if manifest.shard_paths
                else None
            )
            if args.format == "markdown":
                print(manifest.render_markdown())
                if verify_report is not None:
                    print("\n" + verify_report.render_markdown())
            else:
                payload: dict[str, object] = {"manifest": manifest.to_dict()}
                if verify_report is not None:
                    payload["verification"] = verify_report.to_dict()
                print(json.dumps(payload, indent=2))
            return 0 if (verify_report is None or verify_report.failed == 0) else 1
        if args.paths:
            report = verify_lean_files_parallel(args.paths, max_workers=args.max_workers)
            if args.format == "markdown":
                print(report.render_markdown())
            else:
                print(json.dumps(report.to_dict(), indent=2))
            return 0 if report.failed == 0 else 1
        print(json.dumps({"error": "Provide either --paths or --tuple."}))
        return 1

    if args.command == "z3-cache-bench":
        report = benchmark_z3_and_buchstab_cache(
            n_z3_queries=args.n_z3_queries,
            n_buchstab_rounds=args.n_buchstab_rounds,
        )
        if args.format == "markdown":
            print(report.render_markdown())
        else:
            print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.command == "batch-turbo":
        evolve_res = None
        rfft_res = None
        if args.mode in ("evolve", "both"):
            evolve_res = BatchSieveProxy().evolve_batch(
                k=args.k,
                generations=args.generations,
                pop_size=args.pop_size,
                seed=args.seed,
            )
        if args.mode in ("rfft", "both"):
            rfft_res = benchmark_rfft_vs_fft(x=args.x, shift_h=args.shift_h)
        if args.format == "markdown":
            parts = []
            if evolve_res is not None:
                parts.append(evolve_res.render_markdown())
            if rfft_res is not None:
                parts.append(rfft_res.render_markdown())
            print("\n\n".join(parts))
        else:
            payload = {}
            if evolve_res is not None:
                payload["evolve"] = evolve_res.to_dict()
            if rfft_res is not None:
                payload["rfft"] = rfft_res.to_dict()
            print(json.dumps(payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
