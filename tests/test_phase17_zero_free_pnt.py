"""Tests for Phase 17 Track 27 (Operation Omega): Zero-Free Region & Explicit PNT ANTEDB+ Cascade."""

from __future__ import annotations

from fractions import Fraction

from mpmath import iv
import pytest

from hl1_harness.zero_free_pnt_antedb import (
    LITERATURE_ZFR,
    ZeroFreeRegionAxiom,
    compute_kv_vp_crossover_iv,
    compute_pnt_error_point_iv,
    run_zero_free_pnt_cascade,
    solve_kv_saddle_point_iv,
)


def test_exact_literature_zfr_axioms_and_ordering() -> None:
    """Verify exact rational constants and strict historical improvement orderings."""
    rs62 = LITERATURE_ZFR["Rosser_Schoenfeld_1962_VP"]
    kad05 = LITERATURE_ZFR["Kadiri_2005_VP"]
    mt15 = LITERATURE_ZFR["Mossinghoff_Trudgian_2015_VP"]
    mty24 = LITERATURE_ZFR["Mossinghoff_Trudgian_Yang_2024_VP"]
    f02 = LITERATURE_ZFR["Ford_2002_KV"]
    f22 = LITERATURE_ZFR["Ford_2022_KV"]
    rh = LITERATURE_ZFR["Riemann_Hypothesis"]

    assert rs62.constant == Fraction(9645908801, 10**9)
    assert kad05.constant == Fraction(569693, 100000)
    assert mt15.constant == Fraction(5573412, 1000000)
    assert mty24.constant == Fraction(5558691, 1000000)
    assert mty24.constant < mt15.constant < kad05.constant < rs62.constant

    assert f02.constant == Fraction(5754, 100)
    assert f22.constant == Fraction(55241, 1000)
    assert f22.constant < f02.constant

    assert rh.constant == Fraction(1, 2)
    assert rh.conditional is True

    # Pointwise outward-rounded mpmath.iv evaluation at t = e^100
    iv.dps = 50
    u = iv.mpf(100)
    assert float(mty24.eval_eta_iv(u).a) > float(mt15.eval_eta_iv(u).b)
    assert float(f22.eval_eta_iv(u).a) > float(f02.eval_eta_iv(u).b)
    assert float(rh.eval_eta_iv(u).a) == 0.5


def test_outward_rounded_kv_vp_crossovers() -> None:
    """Verify 50-dps outward-rounded mpmath.iv crossover heights T* and PNT crossovers x*."""
    mty24 = LITERATURE_ZFR["Mossinghoff_Trudgian_Yang_2024_VP"]
    mt15 = LITERATURE_ZFR["Mossinghoff_Trudgian_2015_VP"]
    f02 = LITERATURE_ZFR["Ford_2002_KV"]
    f22 = LITERATURE_ZFR["Ford_2022_KV"]

    c_best = compute_kv_vp_crossover_iv(mty24, f22)
    assert c_best.verified_below_vp_wins is True
    assert c_best.verified_above_kv_wins is True
    assert c_best.log_t_lo <= c_best.log_t_hi
    assert 8928.19 < c_best.log_t_lo <= c_best.log_t_hi < 8928.20
    assert 3877.46 < c_best.log10_t_lo <= c_best.log10_t_hi < 3877.47
    # PNT saddle-point crossover log10(x*) ~ 1.924e8
    assert 1.92e8 < c_best.pnt_crossover_log10_x_lo <= c_best.pnt_crossover_log10_x_hi < 1.93e8

    # Tighter VP or looser KV pushes crossover T* strictly higher
    c_mty_f02 = compute_kv_vp_crossover_iv(mty24, f02)
    c_mt15_f02 = compute_kv_vp_crossover_iv(mt15, f02)
    assert c_mty_f02.log_t_lo > c_mt15_f02.log_t_hi > c_best.log_t_hi


def test_outward_rounded_pnt_error_envelopes_and_kv_overtake() -> None:
    """Verify outward-rounded explicit PNT envelopes across 10^10..10^100 and above x*."""
    mty24 = LITERATURE_ZFR["Mossinghoff_Trudgian_Yang_2024_VP"]
    f22 = LITERATURE_ZFR["Ford_2022_KV"]

    # Across 10^10 .. 10^100, VP strictly beats KV, and RH strictly beats both
    prev_rh = 0.0
    for lx in (10, 20, 30, 50, 75, 100):
        pt = compute_pnt_error_point_iv(lx, mty24, f22)
        assert pt.vp_decay_lo <= pt.vp_decay_hi
        assert pt.kv_decay_lo <= pt.kv_decay_hi
        assert pt.best_unconditional_family == "VP"
        assert pt.rh_log10_err_hi < pt.vp_log10_err_hi < pt.kv_log10_err_hi
        assert pt.rh_log10_err_hi < prev_rh
        prev_rh = pt.rh_log10_err_hi

    # Well above PNT crossover x* (~10^{1.924e8}), KV strictly beats VP!
    pt_asym = compute_pnt_error_point_iv(250_000_000, mty24, f22)
    assert pt_asym.kv_decay_lo > pt_asym.vp_decay_hi
    assert pt_asym.best_unconditional_family == "KV"
    assert pt_asym.kv_log10_err_hi < pt_asym.vp_log10_err_hi

    # Direct check of KV saddle-point residual at log10(x) = 100
    iv.dps = 50
    log_x = iv.mpf(100) * iv.log(iv.mpf(10))
    u_iv = solve_kv_saddle_point_iv(log_x, f22.constant)
    lu = iv.log(u_iv)
    lhs = iv.exp((iv.mpf(5) * lu + iv.log(lu)) / iv.mpf(3))
    rhs = log_x / (iv.mpf(f22.constant.numerator) / iv.mpf(f22.constant.denominator))
    # Interval enclosure of lhs must overlap rhs!
    assert float(lhs.a) <= float(rhs.b) and float(rhs.a) <= float(lhs.b)


def test_z3_monotonicity_optimality_audit_and_serialization() -> None:
    """Verify full Z3 monotonicity/optimality audit, validation guards, and report rendering."""
    report = run_zero_free_pnt_cascade()
    z = report.z3_audit

    assert z.vp_monotonicity_proved is True
    assert z.kv_monotonicity_proved is True
    assert z.best_vp_name == "Mossinghoff_Trudgian_Yang_2024_VP"
    assert z.best_vp_unique_minimal_proved is True
    assert z.best_kv_name == "Ford_2022_KV"
    assert z.best_kv_unique_minimal_proved is True
    assert z.impossible_r_le_0_unsat is True
    assert z.impossible_eta_gt_half_unsat is True
    assert z.sub_crossover_kv_claim_unsat is True

    # Validation guards
    with pytest.raises(ValueError, match="must be > 0"):
        ZeroFreeRegionAxiom("bad", "VP", Fraction(0), Fraction(2), 2024, "bad")
    with pytest.raises(ValueError, match="requires a VP axiom"):
        compute_kv_vp_crossover_iv(LITERATURE_ZFR["Ford_2022_KV"], LITERATURE_ZFR["Ford_2002_KV"])

    payload = report.to_dict()
    assert payload["z3_audit"]["best_vp_name"] == "Mossinghoff_Trudgian_Yang_2024_VP"
    md = report.render_markdown()
    assert "5.558691" in md
    assert "55.241000" in md
    assert "3877.4665" in md
    assert "PASS" in md
