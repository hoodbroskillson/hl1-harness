"""Verification tests for Phase 2: Polymath8b R_k, Piecewise Radial Sieve, Track A, and Track B."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness import (
    CallableTrackBBackend,
    HL1Harness,
    HostileReferee,
    MaynardTaoSieve,
    ObstructionDrivenProofLoop,
    PiecewiseRadialSieve,
    Polymath8bSieve,
    ProofStepClaim,
    ReframingProposal,
    SieveEvolver,
    TrackAEvolutionLoop,
    TupleEvolver,
)


class TestPolymath8bSieve:
    def test_eps_zero_matches_standard_simplex_exact(self):
        mt = MaynardTaoSieve(k=3, degree=2)
        p8 = Polymath8bSieve(k=3, degree=2, eps=Fraction(0), piecewise_cap=False)
        A_mt, B_mt = mt.build_gram_matrices()
        A_p8, B_p8 = p8.build_gram_matrices()
        assert A_p8 == A_mt
        assert B_p8 == B_mt

    def test_exact_analytic_identities_R2_and_R3(self):
        # On R_2 (eps=1, unit square [0,1]^2): F=1 => I_2 = 1, J_2 = 2, M_2 = 2.
        s2 = Polymath8bSieve(k=2, degree=0, eps=Fraction(1), piecewise_cap=False)
        ev2 = s2.evaluate_exact([Fraction(1)])
        assert ev2.I_k_exact == "1"
        assert ev2.J_k_exact == "2"
        assert ev2.M_k_exact == "2"

        # Even higher-degree piecewise optimization on R_2 obeys Cauchy-Schwarz M_2 <= 2.
        s2_opt = Polymath8bSieve(k=2, degree=2, eps=Fraction(1), piecewise_cap=True).optimize_certified()
        assert s2_opt.M_k_float <= 2.0 + 1e-12
        assert s2_opt.beats_eh_threshold is False

        # On R_3^{min} (eps=1/2): F=1 => I_3 = 1/4, J_3 = 7/16, M_3 = 7/4.
        s3_min = Polymath8bSieve(k=3, degree=0, eps=Fraction(1, 2), piecewise_cap=False, support="Rk_min")
        ev3_min = s3_min.evaluate_exact([Fraction(1)])
        assert ev3_min.I_k_exact == "1/4"
        assert ev3_min.J_k_exact == "7/16"
        assert ev3_min.M_k_exact == "7/4"

        # On full Polymath8b R_3 (sum - max <= 1): F=1 => I_3 = 3/4, J_3 = 3/2, M_3 = 2.
        s3_full = Polymath8bSieve(k=3, degree=0, eps=None, piecewise_cap=False, support="Rk")
        ev3_full = s3_full.evaluate_exact([Fraction(1)])
        assert ev3_full.I_k_exact == "3/4"
        assert ev3_full.J_k_exact == "3/2"
        assert ev3_full.M_k_exact == "2"

    def test_R3_piecewise_cap_certifies_M3_gt_2(self):
        # Polymath8b breakthrough: enlarged support R_3 pushes M_3 strictly above 2.0,
        # implying liminf (p_{n+1} - p_n) <= 6 under Generalized Elliott-Halberstam.
        s3 = Polymath8bSieve(k=3, degree=2, eps=None, piecewise_cap=True, support="Rk")
        opt = s3.optimize_certified()
        assert opt.M_k_float > 2.0
        assert opt.beats_eh_threshold is True
        assert opt.beats_bv_threshold is False


class TestPiecewiseRadialSieve:
    def test_single_shell_and_constant_extension_match_maynard_tao_exact(self):
        mt = MaynardTaoSieve(k=5, degree=2)
        pw1 = PiecewiseRadialSieve(k=5, degree=2, knots=(Fraction(0), Fraction(1)))
        A_mt, B_mt = mt.build_gram_matrices()
        A_pw, B_pw = pw1.build_gram_matrices()
        assert A_pw == A_mt
        assert B_pw == B_mt

        # Replicating the exact same polynomial coefficients across two shells [0, 1/2] and [1/2, 1]
        # must reproduce the exact same I_k, J_k, M_k!
        pw2 = PiecewiseRadialSieve(k=5, degree=2, knots=(Fraction(0), Fraction(1, 2), Fraction(1)))
        coeffs = [Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(1, 3)]
        ev_mt = mt.evaluate_exact(coeffs)
        ev_pw2 = pw2.evaluate_exact(coeffs + coeffs)
        assert ev_pw2.I_k_exact == ev_mt.I_k_exact
        assert ev_pw2.J_k_exact == ev_mt.J_k_exact
        assert ev_pw2.M_k_exact == ev_mt.M_k_exact

    def test_piecewise_radial_scales_to_k50_and_improves_over_single_shell(self):
        single = PiecewiseRadialSieve(k=5, degree=1, knots=(Fraction(0), Fraction(1))).optimize_certified()
        multi = PiecewiseRadialSieve(
            k=5, degree=1, knots=(Fraction(0), Fraction(1, 2), Fraction(1))
        ).optimize_certified()
        assert multi.M_k_float > single.M_k_float

        # Fast orbit-compressed exact certification at k=50.
        big = PiecewiseRadialSieve(
            k=50, degree=2, knots=(Fraction(0), Fraction(1, 2), Fraction(1))
        ).optimize_certified()
        assert big.M_k_float > 3.1
        assert big.beats_eh_threshold is True


class TestTrackAEvolutionLoop:
    def test_tuple_evolver_finds_optimal_small_k_diameters(self):
        res3 = TupleEvolver(k=3, seed=7).evolve(generations=20)
        assert res3.admissible is True
        assert res3.diameter == 6  # Optimal H(3) = 6 (e.g., [0, 2, 6] or [0, 4, 6])

        res5 = TupleEvolver(k=5, seed=7).evolve(generations=30)
        assert res5.admissible is True
        assert res5.diameter == 12  # Optimal H(5) = 12

        res10 = TupleEvolver(k=10, seed=7).evolve(generations=30)
        assert res10.admissible is True
        assert res10.diameter <= 36

    def test_sieve_evolver_polymath8b_and_piecewise_radial(self):
        ev3 = SieveEvolver(k=3, mode="polymath8b", seed=11).evolve(generations=3, max_degree=2)
        assert ev3.best_M_k > 2.0
        assert ev3.beats_eh_threshold is True

        ev5 = SieveEvolver(k=5, mode="piecewise_radial", seed=11).evolve(
            generations=3, max_degree=3, max_shells=3
        )
        assert ev5.best_M_k > 2.0
        assert ev5.beats_eh_threshold is True

    def test_joint_track_a_loop_k3_certifies_gap_6_under_geh(self, tmp_path: Path):
        ledger = tmp_path / "obstructions.jsonl"
        report = tmp_path / "track_a_k3.json"
        harness = HL1Harness(ledger_path=ledger)
        res = TrackAEvolutionLoop(harness=harness, seed=42).run(
            k=3,
            mode="polymath8b",
            sieve_generations=3,
            tuple_generations=20,
            max_degree=2,
            output_path=report,
        )
        assert res.implied_eh_gap_bound == 6
        assert res.implied_bv_gap_bound is None
        assert report.exists()
        # The BV attempt fails (M_3 < 4) and is logged to obstructions.jsonl.
        entries = harness.ledger.load_all()
        assert any(e["category"] == "exponent_infeasible" for e in entries)


class TestTrackBObstructionLoop:
    def test_twin_primes_hits_parity_then_reframes_to_polymath8b_via_cli(self, tmp_path: Path):
        ledger = tmp_path / "obstructions.jsonl"
        harness = HL1Harness(ledger_path=ledger)
        loop = ObstructionDrivenProofLoop(
            harness=harness,
            use_cli_subprocess=True,  # Exercises real `hl1 check-claim` CLI!
            allow_conditional=True,
        )
        res = loop.run(goal="Prove twin primes via Maynard-Tao sieve", max_rounds=4)
        assert res.accepted is True
        assert res.accepted_conditional is True
        assert res.rounds_executed == 2
        assert res.rounds[0].verdict["status"] == "REJECTED_PARITY"
        assert res.rounds[0].reframing is not None
        assert res.rounds[0].reframing["strategy_name"] == "polymath8b_enlarged_R3_k3"
        assert res.rounds[1].verdict["status"] == "ACCEPTED_CONDITIONAL"
        assert res.ledger_entries_after > res.ledger_entries_before

    def test_unconditional_bv_goal_reframes_to_certified_k105(self, tmp_path: Path):
        ledger = tmp_path / "obstructions.jsonl"
        harness = HL1Harness(ledger_path=ledger)
        loop = ObstructionDrivenProofLoop(
            harness=harness,
            use_cli_subprocess=False,
            allow_conditional=False,
        )
        res = loop.run(goal="Unconditional bounded prime gaps under BV", max_rounds=4)
        assert res.accepted is True
        assert res.accepted_conditional is False
        assert res.final_status == "ACCEPTED"
        assert res.rounds_executed == 2
        assert res.rounds[1].claim["sieve_k"] == 105
        assert res.rounds[1].claim["claimed_M_k"] > 4.0

    def test_hostile_referee_blocks_unjustified_parity_breaking_claim(self, tmp_path: Path):
        harness = HL1Harness(ledger_path=tmp_path / "obstructions.jsonl")
        referee = HostileReferee(harness=harness)
        bogus = ProofStepClaim(
            name="handwaved_parity_breaker",
            regime="unconditional_BV",
            sieve_k=2,
            target_primes_m=2,
            uses_parity_breaking_input=True,
            variables=["theta"],
            constraints=[],
        )
        verdict = referee.review(bogus)
        assert verdict.status == "REJECTED_STATIC"
        assert verdict.obstruction_category == "referee_static_rejection"
        assert len(harness.ledger.load_all()) == 1

    def test_callable_backend_hook_for_neon_integration(self, tmp_path: Path):
        harness = HL1Harness(ledger_path=tmp_path / "obstructions.jsonl")

        def neon_decompose(goal, obstructions, history, last_reframing):
            if not history:
                return ProofStepClaim(
                    name="neon_r1",
                    regime="unconditional_BV",
                    sieve_k=2,
                    target_primes_m=2,
                )
            return ProofStepClaim(
                name="neon_r2",
                regime="unconditional_BV",
                sieve_k=105,
                target_primes_m=2,
                claimed_M_k=4.1,
            )

        def neon_reframe(goal, failed_claim, verdict, obstructions):
            return ReframingProposal(
                source_obstruction_category=verdict.obstruction_category or "parity_barrier",
                diagnosis="Lift k to 105.",
                strategy_name="neon_lift_k105",
                domain_analogy="High-dimensional sieve",
                next_goal_hint="Use k=105",
            )

        backend = CallableTrackBBackend(decompose_fn=neon_decompose, reframe_fn=neon_reframe)
        res = ObstructionDrivenProofLoop(harness=harness, backend=backend).run(
            goal="Neon custom loop", max_rounds=3
        )
        assert res.accepted is True
        assert res.rounds_executed == 2
