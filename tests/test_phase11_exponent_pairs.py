"""Tests for Phase 11 Workstream 4: Symbolic Exponent-Pair & Spectral/Kloosterman Deduction Engine."""

from __future__ import annotations

from fractions import Fraction
import json

import pytest

from hl1_harness.exponent_pair_engine import (
    BASE_EXPONENT_PAIRS,
    DerivationStep,
    ExponentPair,
    ExponentPairEngine,
    _cross_2d,
    apply_A,
    apply_B,
    convex_combine,
    verify_derivation,
)


class TestExactExponentPairAlgebra:
    def test_van_der_corput_classical_identities(self) -> None:
        trivial = BASE_EXPONENT_PAIRS["trivial"]
        assert trivial.coords == (Fraction(0), Fraction(1))

        # B(0, 1) = (1/2, 1/2)
        b_triv = apply_B(trivial)
        assert b_triv.coords == (Fraction(1, 2), Fraction(1, 2))
        assert verify_derivation(b_triv)

        # A(1/2, 1/2) = (1/6, 2/3)
        ab_triv = apply_A(b_triv)
        assert ab_triv.coords == (Fraction(1, 6), Fraction(2, 3))
        assert verify_derivation(ab_triv)

        # A(1/6, 2/3) = (1/14, 11/14)
        aab_triv = apply_A(ab_triv)
        assert aab_triv.coords == (Fraction(1, 14), Fraction(11, 14))
        assert verify_derivation(aab_triv)

        # A(0, 1) = (0, 1) fixed point
        a_triv = apply_A(trivial)
        assert a_triv.coords == (Fraction(0), Fraction(1))

    def test_B_process_is_exact_involution(self) -> None:
        for pair in BASE_EXPONENT_PAIRS.values():
            bb = apply_B(apply_B(pair))
            assert bb.coords == pair.coords
            assert verify_derivation(bb)

        # Also test on an off-diagonal derived pair (1/14, 11/14)
        aab = apply_A(apply_A(BASE_EXPONENT_PAIRS["van_der_corput_B"]))
        assert aab.coords == (Fraction(1, 14), Fraction(11, 14))
        b_aab = apply_B(aab)
        assert b_aab.coords == (Fraction(2, 7), Fraction(4, 7))
        assert apply_B(b_aab).coords == aab.coords

    def test_convex_combination_and_validation(self) -> None:
        p1 = BASE_EXPONENT_PAIRS["trivial"]  # (0, 1)
        p2 = BASE_EXPONENT_PAIRS["van_der_corput_B"]  # (1/2, 1/2)

        mid = convex_combine(p1, p2, Fraction(1, 2))
        assert mid.coords == (Fraction(1, 4), Fraction(3, 4))
        assert verify_derivation(mid)

        weighted = convex_combine(p1, p2, Fraction(1, 3))
        assert weighted.coords == (Fraction(1, 3), Fraction(2, 3))
        assert verify_derivation(weighted)

        with pytest.raises(ValueError):
            convex_combine(p1, p2, Fraction(3, 2))

        with pytest.raises(ValueError):
            ExponentPair(k=Fraction(-1, 10), l=Fraction(3, 4), name="bad_k")

        with pytest.raises(ValueError):
            ExponentPair(k=Fraction(1, 4), l=Fraction(1, 3), name="bad_l")


class TestLiteratureImpliedBounds:
    def test_bourgain_2017_exact_mu_half(self) -> None:
        bourgain = BASE_EXPONENT_PAIRS["Bourgain_2017"]
        assert bourgain.coords == (Fraction(13, 84), Fraction(55, 84))
        # Exact Bourgain (2017) Lindelof bound: mu(1/2) <= 13/84
        assert bourgain.mu_half_bound == Fraction(13, 84)
        assert bourgain.mu_sigma_bound(Fraction(1, 2)) == Fraction(13, 84)
        assert bourgain.mu_sigma_bound(Fraction(1, 1)) == Fraction(0)
        # Ingham zero-density bridge: A = 2 + 4*(13/84) = 55/21
        assert bourgain.zero_density_A_bound == Fraction(55, 21)
        assert bourgain.short_interval_theta_bound == Fraction(34, 55)

    def test_huxley_bombieri_iwaniec_weyl_bounds(self) -> None:
        huxley = BASE_EXPONENT_PAIRS["Huxley_2005"]
        assert huxley.coords == (Fraction(32, 205), Fraction(269, 410))
        assert huxley.mu_half_bound == Fraction(32, 205)

        bi = BASE_EXPONENT_PAIRS["Bombieri_Iwaniec_1986"]
        assert bi.coords == (Fraction(9, 56), Fraction(37, 56))
        assert bi.mu_half_bound == Fraction(9, 56)

        weyl = apply_A(BASE_EXPONENT_PAIRS["van_der_corput_B"])
        assert weyl.coords == (Fraction(1, 6), Fraction(2, 3))
        assert weyl.mu_half_bound == Fraction(1, 6)
        assert weyl.zero_density_A_bound == Fraction(8, 3)
        assert weyl.short_interval_theta_bound == Fraction(5, 8)

        # Strict historical progression: Bourgain < Huxley < Bombieri-Iwaniec < Weyl < Convexity
        assert (
            BASE_EXPONENT_PAIRS["Bourgain_2017"].mu_half_bound
            < huxley.mu_half_bound
            < bi.mu_half_bound
            < weyl.mu_half_bound
            < BASE_EXPONENT_PAIRS["trivial"].mu_half_bound
        )

    def test_dirichlet_divisor_bounds(self) -> None:
        assert BASE_EXPONENT_PAIRS["trivial"].divisor_delta_bound == Fraction(1, 2)
        assert BASE_EXPONENT_PAIRS["van_der_corput_B"].divisor_delta_bound == Fraction(1, 3)

        # BA(Bourgain_2017) beats Voronoi's 1/3!
        ba_bourgain = apply_B(apply_A(BASE_EXPONENT_PAIRS["Bourgain_2017"]))
        assert ba_bourgain.coords == (Fraction(55, 194), Fraction(55, 97))
        assert ba_bourgain.divisor_delta_bound == Fraction(55, 166)
        assert ba_bourgain.divisor_delta_bound < Fraction(1, 3)


class TestParetoHullDeduction:
    def test_classical_bfs_discovers_better_pairs(self) -> None:
        classical_base = {
            "trivial": BASE_EXPONENT_PAIRS["trivial"],
            "van_der_corput_B": BASE_EXPONENT_PAIRS["van_der_corput_B"],
        }
        engine = ExponentPairEngine(base_pairs=classical_base)
        hull = engine.generate_pareto_hull(max_depth=4)

        coords = [p.coords for p in hull]
        # Must include trivial endpoints and strictly better intermediate pairs
        assert (Fraction(0), Fraction(1)) in coords
        assert (Fraction(1, 2), Fraction(1, 2)) in coords
        assert (Fraction(1, 6), Fraction(2, 3)) in coords
        assert (Fraction(1, 14), Fraction(11, 14)) in coords
        assert len(hull) >= 5

        # Every hull point must replay-verify from base axioms
        for p in hull:
            assert engine.verify_derivation(p), f"Failed replay for {p.word}"

        # Hull must be strictly increasing in k, strictly decreasing in l, and strictly convex
        for i in range(len(hull) - 1):
            assert hull[i].k < hull[i + 1].k
            assert hull[i].l > hull[i + 1].l
        for i in range(len(hull) - 2):
            assert _cross_2d(hull[i].coords, hull[i + 1].coords, hull[i + 2].coords) > 0

    def test_full_literature_hull_and_tamper_detection(self) -> None:
        engine = ExponentPairEngine()
        hull = engine.generate_pareto_hull(max_depth=4)

        coords = [p.coords for p in hull]
        assert BASE_EXPONENT_PAIRS["Bourgain_2017"].coords in coords
        # Bourgain strictly dominates Huxley_2005 and Bombieri_Iwaniec_1986 on the diagonal l = k + 1/2
        assert BASE_EXPONENT_PAIRS["Huxley_2005"].coords not in coords
        assert BASE_EXPONENT_PAIRS["Bombieri_Iwaniec_1986"].coords not in coords

        for p in hull:
            assert engine.verify_derivation(p)

        # Tampered derivation must fail replay verification
        bourgain = BASE_EXPONENT_PAIRS["Bourgain_2017"]
        tampered = ExponentPair(
            k=Fraction(1, 10),
            l=Fraction(6, 10),
            name="forged",
            derivation=[
                bourgain.derivation[0],
                DerivationStep(
                    op="A",
                    label="A",
                    inputs=(bourgain.coords,),
                    output=(Fraction(1, 10), Fraction(6, 10)),
                ),
            ],
        )
        assert not engine.verify_derivation(tampered)


class TestZ3CompositeSpectralKloostermanDeduction:
    def test_valid_spectral_regimes_sat_with_exact_optima(self) -> None:
        engine = ExponentPairEngine()
        bourgain = BASE_EXPONENT_PAIRS["Bourgain_2017"]

        res_ks = engine.verify_composite_regime(bourgain, spectral_assumption="kim_sarnak")
        assert res_ks.feasible is True
        assert res_ks.status == "sat"
        assert res_ks.proved_mu_half == Fraction(13, 84)
        # 7*theta + 7/64 <= 4 => theta <= (4 - 7/64)/7 = 249/448
        assert res_ks.optimal_theta_ap == Fraction(249, 448)
        assert res_ks.witness is not None

        res_selberg = engine.verify_composite_regime(bourgain, spectral_assumption="selberg")
        assert res_selberg.feasible is True
        assert res_selberg.status == "sat"
        # 7*theta <= 4 => theta <= 4/7 (BFI well-factorable limit)
        assert res_selberg.optimal_theta_ap == Fraction(4, 7)

    def test_impossible_claims_are_unsat(self) -> None:
        engine = ExponentPairEngine()
        bourgain = BASE_EXPONENT_PAIRS["Bourgain_2017"]

        # 1. Negative mu(1/2) < 0 is ALWAYS UNSAT
        res_neg_direct = engine.verify_composite_regime(
            bourgain, extra_constraints=["mu_half < 0"]
        )
        assert res_neg_direct.feasible is False
        assert res_neg_direct.status == "unsat"

        res_neg_claim = engine.check_bound_claim(bourgain, Fraction(-1, 100), assume_rh=True)
        assert res_neg_claim.feasible is False
        assert res_neg_claim.status == "unsat"

        # 2. Lindelof (mu(1/2) == 0) WITHOUT RH is UNSAT
        res_lindelof_uncond = engine.check_bound_claim(bourgain, Fraction(0), assume_rh=False)
        assert res_lindelof_uncond.feasible is False
        assert res_lindelof_uncond.status == "unsat"

        # 3. Stronger-than-Bourgain claim (1/10 < 13/84) without RH is UNSAT
        res_too_strong = engine.check_bound_claim(bourgain, Fraction(1, 10), assume_rh=False)
        assert res_too_strong.feasible is False
        assert res_too_strong.status == "unsat"

        # 4. Lindelof WITH RH is SAT
        res_lindelof_rh = engine.check_bound_claim(bourgain, Fraction(0), assume_rh=True)
        assert res_lindelof_rh.feasible is True
        assert res_lindelof_rh.status == "sat"

        # 5. Exact Bourgain bound (13/84) and weaker Weyl bound (1/6) are SAT
        assert engine.check_bound_claim(bourgain, Fraction(13, 84)).feasible is True
        assert engine.check_bound_claim(bourgain, Fraction(1, 6)).feasible is True

    def test_full_deduction_report_serialization_and_markdown(self) -> None:
        engine = ExponentPairEngine()
        report = engine.run_deduction(max_depth=4, spectral_assumption="kim_sarnak")

        assert report.all_derivations_verified is True
        assert report.best_mu_half_pair.mu_half_bound == Fraction(13, 84)
        assert report.best_divisor_pair.divisor_delta_bound < Fraction(1, 3)
        assert report.z3_verification.feasible is True

        # JSON-serializable dict
        payload = report.to_dict()
        serialized = json.dumps(payload)
        assert "Bourgain_2017" in serialized
        assert "13/84" in serialized

        # Clean Markdown rendering
        md = report.render_markdown()
        assert "# Symbolic Exponent-Pair & Spectral/Kloosterman Deduction Report" in md
        assert "## Pareto-Optimal Lower Convex Hull" in md
        assert "## Z3 Composite Spectral / Kloosterman Verification" in md
        assert "13/84" in md
        assert "PASS" in md
