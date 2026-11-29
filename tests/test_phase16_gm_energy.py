"""Phase 16 Track 8 pytest suite: 2-Parameter Guth-Maynard (2024, Thm 1.1) Energy Dual Pricing."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from hl1_harness.gm_energy_pricing import (
    analyze_gm_2param_vs_global_30_13,
    check_cell_regime,
    compute_cell_energy_margin_z3,
    eval_global_30_13_log_t,
    eval_gm_2param_log_t,
    run_gm_energy_colgen_lp,
)


def test_gm_2param_geometry_z3_proved() -> None:
    """Verify Z3 QF_NRA global max advantage 5/39 over min(1, 30/13*(1-s)) and 5/63 over min(30/13, HUX)."""
    geom = analyze_gm_2param_vs_global_30_13()
    assert geom.max_gain_over_30_13 == "5/39"
    assert geom.argmax_sigma == "4/5"
    assert geom.argmax_eta == "5/6"
    assert geom.max_gain_over_min_30_13_hux == "5/63"
    assert geom.argmax_both_sigma == "79/105"
    assert geom.argmax_both_eta == "5/6"

    # Direct exact rational checks at key points
    assert eval_gm_2param_log_t(Fraction(7, 10), Fraction(5, 6)) == Fraction(2, 3)
    assert eval_global_30_13_log_t(Fraction(7, 10)) == Fraction(9, 13)
    assert Fraction(2, 3) < Fraction(9, 13)

    assert eval_gm_2param_log_t(Fraction(3, 4), Fraction(5, 6)) == Fraction(1, 2)
    assert eval_global_30_13_log_t(Fraction(3, 4)) == Fraction(15, 26)
    assert Fraction(1, 2) < Fraction(15, 26)

    assert any(p.gm_beats_both for p in geom.sample_points)


def test_exact_strict_wins_2d_3d_4d_with_counterexamples() -> None:
    """Verify concrete Z3-certified 2D, 3D, and 4D cells where 2-param GM strictly beats Global 30/13 Type I."""
    # 2D win at theta = 11/20 = 0.55 (< theta_ZD = 17/30, where global 30/13 Type I is completely inactive!)
    pt_2d = (Fraction(31, 100), Fraction(1, 4))
    th_55 = Fraction(11, 20)
    v_gm_2d = check_cell_regime(pt_2d, th_55, "GM_2param_energy", allow_smooth_cofactor=False)
    v_t1_2d = check_cell_regime(pt_2d, th_55, "Global_30_13_TypeI", allow_smooth_cofactor=False)
    assert v_gm_2d.holds is True
    assert v_t1_2d.holds is False and v_t1_2d.counterexample_sigma is not None

    # Exact Z3 minimax energy margin confirms strict surplus
    m_gm = compute_cell_energy_margin_z3(pt_2d, th_55, include_gm_2param=True, include_global_30_13=False, tol=Fraction(1, 1000))
    m_bhp = compute_cell_energy_margin_z3(pt_2d, th_55, include_gm_2param=False, include_global_30_13=False, tol=Fraction(1, 1000))
    assert m_gm >= 0 and m_bhp < 0 and m_gm > m_bhp

    # 3D win at theta = 11/20 = 0.55
    pt_3d = (Fraction(31, 100), Fraction(13, 50), Fraction(2, 25))
    v_gm_3d = check_cell_regime(pt_3d, th_55, "GM_2param_energy", allow_smooth_cofactor=False)
    v_t1_3d = check_cell_regime(pt_3d, th_55, "Global_30_13_TypeI", allow_smooth_cofactor=False)
    assert v_gm_3d.holds is True
    assert v_t1_3d.holds is False and v_t1_3d.counterexample_sigma is not None

    # 4D win at theta = 14/25 = 0.56 (exact exponents 29/100, 29/100, 9/100, 1/20, cofactor 7/25)
    th_56 = Fraction(14, 25)
    pt_4d = (Fraction(29, 100), Fraction(29, 100), Fraction(9, 100), Fraction(1, 20))
    v_gm_4d = check_cell_regime(pt_4d, th_56, "GM_2param_energy", allow_smooth_cofactor=False)
    v_t1_4d = check_cell_regime(pt_4d, th_56, "Global_30_13_TypeI", allow_smooth_cofactor=False)
    assert v_gm_4d.holds is True
    assert v_t1_4d.holds is False and v_t1_4d.counterexample_sigma is not None


def test_gm_2param_beats_even_global_30_13_envelope_in_2d() -> None:
    """At theta = 11/20 = 0.55, 2-param GM Thm 1.1 strictly beats even the stronger Global 30/13 Envelope."""
    pt = (Fraction(7, 20), Fraction(1, 4))
    th = Fraction(11, 20)
    v_gm = check_cell_regime(pt, th, "GM_2param_energy", allow_smooth_cofactor=False)
    v_env = check_cell_regime(pt, th, "Global_30_13_Envelope", allow_smooth_cofactor=False)
    assert v_gm.holds is True
    assert v_env.holds is False and v_env.counterexample_sigma is not None


def test_parity_wall_honesty_at_theta_half() -> None:
    """Confirm no regime hallucinates past the parity barrier theta <= 1/2."""
    pt = (Fraction(3, 10), Fraction(1, 4))
    for th in (Fraction(1, 2), Fraction(49, 100)):
        for reg in ("BHP_2001_Watt", "Global_30_13_TypeI", "Global_30_13_Envelope", "GM_2param_energy"):
            v = check_cell_regime(pt, th, reg, allow_smooth_cofactor=True)
            assert v.holds is False
            assert v.mechanism == "parity_wall_theta_le_half"


def test_gm_energy_dual_priced_colgen_lp_and_farkas_certification() -> None:
    """Live HiGHS dual-priced Buchstab LP with corner-certified 2-param GM energy & exact Farkas duals."""
    res_56 = run_gm_energy_colgen_lp(Fraction(14, 25), n_quad_3d=5)
    assert res_56.n_gm_unlocked_positive_rc > 0
    assert res_56.lp_lift > 0.0
    assert res_56.gm_2param_objective > res_56.baseline_objective
    assert res_56.primal_verified is True
    assert res_56.dual_verified is True
    assert res_56.weak_duality_ok is True

    res_57 = run_gm_energy_colgen_lp(Fraction(57, 100), n_quad_3d=5)
    assert res_57.n_gm_unlocked_positive_rc > 0
    assert res_57.lp_lift > 0.0
    assert res_57.primal_verified is True
    assert res_57.dual_verified is True
    assert res_57.weak_duality_ok is True


def test_phase16_report_exists_and_complete() -> None:
    """Verify the generated Phase 16 Track 8 report contains exact geometry, 2D-4D census, and LP lifts."""
    report = Path("results/phase16/gm_energy_pricing_report.md")
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "Phase 16 Track 8" in text
    assert "5/39" in text
    assert "5/63" in text
    assert "PASS / PASS / PASS" in text
