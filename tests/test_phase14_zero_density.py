"""Tests for Phase 14 Workstream 4: Guth-Maynard (2024) Zero-Density & ANTEDB+ Engine."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.zero_density_antedb import (
    LITERATURE_ZD_BOUNDS,
    ZeroDensityBound,
    ZeroDensityEnvelope,
    build_standard_envelope,
    compute_zero_density_cascade,
    solve_goldbach_exceptional_bridge,
    solve_inscribed_type2_range,
)


def test_exact_rational_intersection_identities() -> None:
    """Verify exact published rational identities between Ingham, Huxley, Guth-Maynard, and high-sigma bounds."""
    ing = LITERATURE_ZD_BOUNDS["Ingham_1940"]
    hux = LITERATURE_ZD_BOUNDS["Huxley_1972"]
    gm = LITERATURE_ZD_BOUNDS["Guth_Maynard_2024"]
    jut = LITERATURE_ZD_BOUNDS["Jutila_1977"]
    hb = LITERATURE_ZD_BOUNDS["HeathBrown_1979"]
    brg = LITERATURE_ZD_BOUNDS["Bourgain_2000"]

    # Classical Ingham-Huxley intersection at sigma = 3/4 -> A = 12/5.
    assert ing.evaluate(Fraction(3, 4)) == Fraction(12, 5)
    assert hux.evaluate(Fraction(3, 4)) == Fraction(12, 5)
    assert ing.intersect_with(hux) == [Fraction(3, 4)]

    # Guth-Maynard (2024) exact meeting with Ingham at sigma = 7/10 -> A = 30/13.
    assert gm.evaluate(Fraction(7, 10)) == Fraction(30, 13)
    assert ing.evaluate(Fraction(7, 10)) == Fraction(30, 13)

    # Guth-Maynard (2024) exact meeting with Huxley at sigma = 4/5 -> A = 15/7.
    assert gm.evaluate(Fraction(4, 5)) == Fraction(15, 7)
    assert hux.evaluate(Fraction(4, 5)) == Fraction(15, 7)
    assert gm.intersect_with(hux) == [Fraction(4, 5)]

    # High-sigma intersections.
    assert gm.evaluate(Fraction(9, 10)) == Fraction(2, 1)
    assert gm.intersect_with(brg) == [Fraction(9, 10)]
    assert hux.evaluate(Fraction(5, 6)) == Fraction(2, 1)
    assert hux.intersect_with(brg) == [Fraction(5, 6)]
    assert hb.evaluate(Fraction(11, 14)) == jut.evaluate(Fraction(11, 14)) == Fraction(2, 1)
    assert hb.evaluate(Fraction(1, 1)) == hux.evaluate(Fraction(1, 1)) == Fraction(3, 2)


def test_envelope_breakpoints_and_global_suprema() -> None:
    """Verify exact piecewise breakpoints and global supremum A_max for every canonical envelope."""
    env_hux = build_standard_envelope("Ingham+Huxley")
    assert env_hux.breakpoints == [Fraction(1, 2), Fraction(3, 4), Fraction(1, 1)]
    assert [s.bound.name for s in env_hux.segments] == ["Ingham_1940", "Huxley_1972"]
    assert env_hux.a_max == Fraction(12, 5)
    assert env_hux.sigma_star == Fraction(3, 4)

    env_gm = build_standard_envelope("Ingham+Guth_Maynard+Huxley")
    assert env_gm.breakpoints == [
        Fraction(1, 2),
        Fraction(7, 10),
        Fraction(4, 5),
        Fraction(1, 1),
    ]
    assert [s.bound.name for s in env_gm.segments] == [
        "Ingham_1940",
        "Guth_Maynard_2024",
        "Huxley_1972",
    ]
    assert env_gm.a_max == Fraction(30, 13)
    assert env_gm.sigma_star == Fraction(7, 10)

    env_brg = build_standard_envelope("Ingham+Guth_Maynard+Bourgain")
    assert env_brg.breakpoints == [
        Fraction(1, 2),
        Fraction(7, 10),
        Fraction(25, 32),
        Fraction(9, 10),
        Fraction(1, 1),
    ]
    assert [s.bound.name for s in env_brg.segments] == [
        "Ingham_1940",
        "Guth_Maynard_2024",
        "Bourgain_2000",
        "Guth_Maynard_2024",
    ]
    assert env_brg.a_max == Fraction(30, 13)
    assert env_brg.sigma_star == Fraction(7, 10)
    assert env_brg.sup_on(Fraction(25, 32), Fraction(1, 1)) == Fraction(2, 1)
    assert env_gm.sup_on(Fraction(25, 32), Fraction(1, 1)) == Fraction(480, 221)

    env_mod = build_standard_envelope("Modern_Unconditional")
    assert env_mod.breakpoints == [
        Fraction(1, 2),
        Fraction(7, 10),
        Fraction(25, 32),
        Fraction(11, 14),
        Fraction(1, 1),
    ]
    assert [s.bound.name for s in env_mod.segments] == [
        "Ingham_1940",
        "Guth_Maynard_2024",
        "Bourgain_2000",
        "HeathBrown_1979",
    ]
    assert env_mod.a_max == Fraction(30, 13)

    env_dh = build_standard_envelope("Density_Hypothesis")
    assert env_dh.breakpoints == [Fraction(1, 2), Fraction(1, 1)]
    assert env_dh.a_max == Fraction(2, 1)


def test_downward_cascade_exact_fractions_and_z3_verification() -> None:
    """Verify exact Fraction consequences and Z3 verification across the full cascade."""
    report = compute_zero_density_cascade()

    hux = report.entries["Ingham+Huxley"]
    gm = report.entries["Ingham+Guth_Maynard+Huxley"]
    brg = report.entries["Ingham+Guth_Maynard+Bourgain"]
    dh = report.entries["Density_Hypothesis"]

    # Short-interval prime gap exponent theta_ZD = 1 - 1 / A_max.
    assert hux.theta_zd == Fraction(7, 12)
    assert gm.theta_zd == Fraction(17, 30)
    assert brg.theta_zd == Fraction(17, 30)
    assert dh.theta_zd == Fraction(1, 2)
    assert report.delta_theta_zd_gm_vs_huxley == Fraction(-1, 60)

    # Almost-all short intervals theta_almost_all = 1 - 2 / A_max.
    assert hux.theta_almost_all == Fraction(1, 6)
    assert gm.theta_almost_all == Fraction(2, 15)
    assert brg.theta_almost_all == Fraction(2, 15)
    assert dh.theta_almost_all == Fraction(0, 1)
    assert report.delta_theta_aa_gm_vs_huxley == Fraction(-1, 30)

    # Inscribed Type II bilinear range at Baker-Harman-Pintz theta = 21/40, Z3-verified.
    assert hux.type2_bhp.z3_verified
    assert gm.type2_bhp.z3_verified
    assert dh.type2_bhp.z3_verified
    assert hux.type2_bhp.delta_type2 == Fraction(43, 200)
    assert gm.type2_bhp.delta_type2 == Fraction(47, 208)
    assert dh.type2_bhp.delta_type2 == Fraction(21, 80)
    assert report.delta_type2_bhp_gm_vs_huxley == Fraction(57, 5200)

    # Type II bilinear range opens exactly at theta = theta_almost_all.
    t2_boundary = solve_inscribed_type2_range(a_max=Fraction(30, 13), theta=Fraction(2, 15))
    assert t2_boundary.delta_type2 == Fraction(0, 1)
    assert t2_boundary.z3_verified

    # Goldbach exceptional set bridge, Z3-verified.
    assert hux.goldbach.z3_verified
    assert gm.goldbach.z3_verified
    assert dh.goldbach.z3_verified
    assert hux.goldbach.delta_goldbach == Fraction(18, 25)
    assert gm.goldbach.delta_goldbach == Fraction(87, 130)
    assert dh.goldbach.delta_goldbach == Fraction(1, 2)
    assert report.delta_goldbach_gm_vs_huxley == Fraction(-33, 650)

    # Direct check of Goldbach bridge at A = 3 (Ingham-only ceiling).
    gb_3 = solve_goldbach_exceptional_bridge(Fraction(3, 1))
    assert gb_3.z3_verified
    assert gb_3.delta_goldbach == Fraction(1, 1)


def test_monotone_dominance_and_serialization() -> None:
    """Verify exact universal pointwise dominance and monotone cascade ordering."""
    report = compute_zero_density_cascade()
    dom = report.dominance_matrix

    # Exact universal pointwise dominance on [1/2, 1].
    assert dom["Ingham+Guth_Maynard+Huxley"]["Ingham+Huxley"] is True
    assert dom["Ingham+Huxley"]["Ingham+Guth_Maynard+Huxley"] is False

    # Modern_Unconditional dominates every unconditional sub-envelope everywhere on [1/2, 1].
    assert dom["Modern_Unconditional"]["Ingham+Huxley"] is True
    assert dom["Modern_Unconditional"]["Ingham+Guth_Maynard+Huxley"] is True
    assert dom["Modern_Unconditional"]["Ingham+Guth_Maynard+Bourgain"] is True

    # Mean A*(sigma) strictly improves along the pointwise-dominating refinement chains.
    assert (
        report.entries["Modern_Unconditional"].average_a_float
        < report.entries["Ingham+Guth_Maynard+Huxley"].average_a_float
        < report.entries["Ingham+Huxley"].average_a_float
    )
    assert (
        report.entries["Modern_Unconditional"].average_a_float
        < report.entries["Ingham+Guth_Maynard+Bourgain"].average_a_float
    )

    # Monotone cascade ordering: Ingham+Huxley >= Ingham+Guth_Maynard+Huxley >= Density_Hypothesis.
    chain = ["Ingham+Huxley", "Ingham+Guth_Maynard+Huxley", "Density_Hypothesis"]
    for i in range(len(chain) - 1):
        a = report.entries[chain[i]]
        b = report.entries[chain[i + 1]]
        assert a.a_max > b.a_max
        assert a.theta_zd > b.theta_zd
        assert a.theta_almost_all > b.theta_almost_all
        assert a.goldbach.delta_goldbach > b.goldbach.delta_goldbach
        assert a.type2_bhp.delta_type2 < b.type2_bhp.delta_type2

    # Serialization and Markdown rendering sanity checks.
    payload = report.to_dict()
    assert payload["improvements_gm_vs_huxley"]["theta_zd"] == "-1/60"
    assert payload["improvements_gm_vs_huxley"]["theta_almost_all"] == "-1/30"
    md = report.render_markdown()
    assert "30/13" in md
    assert "17/30" in md
    assert "2/15" in md
    assert "15/7" in md


def test_validation_guards() -> None:
    """Verify domain and coverage validation errors."""
    with pytest.raises(ValueError, match="subinterval"):
        ZeroDensityBound(
            name="bad_domain",
            p0=Fraction(2, 1),
            p1=Fraction(0, 1),
            q0=Fraction(1, 1),
            q1=Fraction(0, 1),
            sigma_min=Fraction(1, 3),
            sigma_max=Fraction(1, 1),
            year=2024,
            citation="invalid",
            formula_str="2",
        )

    with pytest.raises(ValueError, match="does not cover"):
        ZeroDensityEnvelope(
            name="incomplete",
            bounds=[LITERATURE_ZD_BOUNDS["Huxley_1972"]],
        )
