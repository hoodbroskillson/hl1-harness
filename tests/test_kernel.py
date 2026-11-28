"""Verification tests for the Phase 1 First Hardy-Littlewood harness."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from hl1_harness import (
    AdversarialOracle,
    ExponentFeasibilityChecker,
    HL1Harness,
    MaynardTaoSieve,
    ProofStepClaim,
    analyze_tuple,
    is_admissible,
    singular_series,
)


class TestSingularSeries:
    def test_twin_primes_admissible_and_constant(self):
        admissible, blocking = is_admissible([0, 2])
        assert admissible is True
        assert blocking == []
        # 2 * C_2 = 1.320323631693739...
        s = singular_series([0, 2], prime_bound=50_000)
        assert s == pytest.approx(1.3203236, rel=1e-4)

    def test_inadmissible_triplet_blocked_by_3(self):
        admissible, blocking = is_admissible([0, 2, 4])
        assert admissible is False
        assert blocking == [3]
        assert singular_series([0, 2, 4]) == 0.0

    def test_empirical_twin_primes_up_to_100k(self):
        analysis = analyze_tuple([0, 2], x=100_000, prime_bound=20_000)
        assert analysis.admissible is True
        assert analysis.empirical_count == 1224
        assert analysis.empirical_to_li_ratio is not None
        assert 0.95 < analysis.empirical_to_li_ratio < 1.05


class TestExponentFeasibilityChecker:
    def test_catches_flawed_twin_prime_sieve_proof_parity_barrier(self):
        checker = ExponentFeasibilityChecker()
        claim = ProofStepClaim(
            name="flawed_twin_prime_maynard_sieve",
            regime="Elliott_Halberstam",
            sieve_k=2,
            target_primes_m=2,
            uses_parity_breaking_input=False,
        )
        res = checker.check(claim)
        assert res.feasible is False
        assert res.parity_barrier_flag is True

    def test_catches_impossible_M_k_above_k(self):
        checker = ExponentFeasibilityChecker()
        claim = ProofStepClaim(
            name="impossible_weight_M2_gt_2",
            regime="Elliott_Halberstam",
            sieve_k=2,
            target_primes_m=2,
            claimed_M_k=2.05,
        )
        res = checker.check(claim)
        assert res.feasible is False
        assert any("IMPOSSIBLE SIEVE WEIGHT" in d for d in res.diagnostics)

    def test_detects_conditional_gap_for_k3_under_eh(self):
        checker = ExponentFeasibilityChecker()
        claim = ProofStepClaim(
            name="maynard_k3_gap_6_under_EH",
            regime="Elliott_Halberstam",
            sieve_k=3,
            target_primes_m=2,
            claimed_M_k=2.05,
        )
        res = checker.check(claim)
        assert res.feasible is True
        assert res.parity_barrier_flag is False
        assert res.conditional_gap is not None
        assert "unconditional_BV" in res.conditional_gap

    def test_unconditional_bv_feasible_when_M_k_gt_4(self):
        checker = ExponentFeasibilityChecker()
        claim = ProofStepClaim(
            name="maynard_k50_unconditional",
            regime="unconditional_BV",
            sieve_k=50,
            target_primes_m=2,
            claimed_M_k=4.05,
        )
        res = checker.check(claim)
        assert res.feasible is True
        assert res.conditional_gap is None

    def test_custom_type_ii_exponent_region_unsat_under_bv_but_sat_under_eh(self):
        checker = ExponentFeasibilityChecker()
        claim = ProofStepClaim(
            name="custom_bilinear_range",
            regime="unconditional_BV",
            variables=["theta", "alpha", "beta"],
            constraints=["alpha + beta == 1", "alpha >= 1/3", "theta > 0.6"],
        )
        res = checker.check(claim)
        assert res.feasible is False
        assert res.conditional_gap is not None
        assert "Elliott_Halberstam" in res.conditional_gap


class TestAdversarialOracle:
    def test_selberg_sieve_weight_is_parity_blind(self):
        oracle = AdversarialOracle(max_n=40_050, z_rough=13)
        res = oracle.evaluate_weight([0, 2], x=40_000)
        assert res.parity_blind is True
        assert 0.75 <= res.even_to_odd_ratio <= 1.25

    def test_prime_oracle_weight_breaks_parity(self):
        oracle = AdversarialOracle(max_n=10_050, z_rough=11)

        def cheating_weight(h_tuple, x):
            w = np.zeros(x + 1, dtype=np.float64)
            w[1 : x + 1] = oracle.is_prime[1 : x + 1] * oracle.is_prime[3 : x + 3]
            return w

        res = oracle.evaluate_weight(
            [0, 2], x=10_000, weight_fn=cheating_weight, weight_name="cheating_twin_indicator"
        )
        assert res.parity_blind is False
        assert res.even_to_odd_ratio == 0.0


class TestMaynardTaoSieve:
    def test_exact_analytic_identities_k2(self):
        sieve = MaynardTaoSieve(k=2, degree=1)
        # Basis for k=2, degree=1: [(), (1,)] => m_() = 1, m_(1,) = t_1 + t_2.
        assert sieve.basis == [(), (1,)]

        # F(t1, t2) = 1 => I_2 = 1/2, J_2 = 2/3, M_2 = 4/3.
        ev_const = sieve.evaluate_exact([Fraction(1), Fraction(0)])
        assert ev_const.I_k_exact == "1/2"
        assert ev_const.J_k_exact == "2/3"
        assert ev_const.M_k_exact == "4/3"

        # F(t1, t2) = 1 - t_1 - t_2 => I_2 = 1/12, J_2 = 1/10, M_2 = 6/5.
        ev_lin = sieve.evaluate_exact([Fraction(1), Fraction(-1)])
        assert ev_lin.I_k_exact == "1/12"
        assert ev_lin.J_k_exact == "1/10"
        assert ev_lin.M_k_exact == "6/5"

    def test_k2_respects_parity_barrier_M2_lt_2(self):
        sieve = MaynardTaoSieve(k=2, degree=4)
        opt = sieve.optimize_certified()
        assert 1.33 < opt.certified_M_k < 2.0
        assert opt.beats_eh_threshold is False

    def test_k5_beats_eh_threshold_M5_gt_2(self):
        # Maynard (2015) Theorem 1.2: on the standard simplex, M_5 > 2 is achievable,
        # yielding liminf (p_{n+1} - p_n) <= 12 under Elliott-Halberstam.
        sieve = MaynardTaoSieve(k=5, degree=4)
        opt = sieve.optimize_certified()
        assert opt.certified_M_k > 2.0
        assert opt.beats_eh_threshold is True
        assert opt.beats_bv_threshold is False

    def test_large_k_orbit_compression_fast_and_certified(self):
        # k = 50 with degree 3 has only 7 symmetric basis functions thanks to orbit compression!
        sieve = MaynardTaoSieve(k=50, degree=3)
        assert sieve.n_basis == 7
        opt = sieve.optimize_certified()
        assert opt.certified_M_k > 3.3
        assert opt.beats_eh_threshold is True


class TestUnifiedHarnessAndLedger:
    def test_failed_claims_logged_to_obstruction_ledger(self, tmp_path: Path):
        ledger_file = tmp_path / "obstructions.jsonl"
        harness = HL1Harness(ledger_path=ledger_file)

        harness.verify_tuple([0, 2, 4], x=1000)
        harness.verify_proof_step(
            ProofStepClaim(
                name="bad_twin_sieve",
                regime="unconditional_BV",
                sieve_k=2,
                target_primes_m=2,
            )
        )

        entries = harness.ledger.load_all()
        assert len(entries) == 2
        categories = {e["category"] for e in entries}
        assert "inadmissible_tuple" in categories
        assert "parity_barrier" in categories
