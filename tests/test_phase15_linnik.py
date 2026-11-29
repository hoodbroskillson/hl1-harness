"""Tests for Phase 15 Track D2: Exact-Rational LP & Z3 Formalization of Linnik's Constant."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.linnik_constant_lp import (
    LINNIK_REGIMES,
    LinnikLPSolver,
    LinnikRegime,
    build_linnik_scenario_matrix,
    run_linnik_zero_density_study,
    verify_linnik_z3_constraints,
    verify_zd_monotonicity_z3,
)
from hl1_harness.zero_density_antedb import build_standard_envelope


def test_canonical_regimes_coupled_to_antedb_and_sieve() -> None:
    """Verify exact ANTEDB+ coupling and outward-rounded linear sieve enclosures."""
    env_hux = build_standard_envelope("Ingham+Huxley")
    env_gm = build_standard_envelope("Ingham+Guth_Maynard+Huxley")
    env_dh = build_standard_envelope("Density_Hypothesis")

    hb92 = LINNIK_REGIMES["HeathBrown_1992"]
    xyl11 = LINNIK_REGIMES["Xylouris_2011"]
    hb_gm = LINNIK_REGIMES["HB92_GuthMaynard_Transfer"]
    xyl_gm = LINNIK_REGIMES["Xylouris11_GuthMaynard_Transfer"]
    hb_dh = LINNIK_REGIMES["HB92_DensityHypothesis"]
    xyl_dh = LINNIK_REGIMES["Xylouris11_DensityHypothesis"]

    assert hb92.a_lf == env_hux.a_max == Fraction(12, 5)
    assert xyl11.a_lf == env_hux.a_max == Fraction(12, 5)
    assert hb_gm.a_lf == env_gm.a_max == Fraction(30, 13)
    assert xyl_gm.a_lf == env_gm.a_max == Fraction(30, 13)
    assert hb_dh.a_lf == env_dh.a_max == Fraction(2, 1)
    assert xyl_dh.a_lf == env_dh.a_max == Fraction(2, 1)

    assert hb92.conditional is False
    assert xyl11.conditional is False
    assert hb_gm.conditional is True
    assert xyl_gm.conditional is True
    assert hb_dh.conditional is True
    assert xyl_dh.conditional is True

    # Exact asymptotic Deuring-Heilbronn barriers A_LF + 1/delta_DH (delta_DH = 2/3 -> +3/2).
    assert hb92.asymptotic_L_barrier == Fraction(39, 10)
    assert hb_gm.asymptotic_L_barrier == Fraction(99, 26)
    assert hb_dh.asymptotic_L_barrier == Fraction(7, 2)

    # Linear sieve factor enclosures from certified_harman_lp.linear_sieve_f_iv.
    hb_eta_lo, hb_eta_hi = hb92.sieve_factor_enclosure()
    xyl_eta_lo, xyl_eta_hi = xyl11.sieve_factor_enclosure()
    assert Fraction(97, 100) < hb_eta_lo <= hb_eta_hi < Fraction(98, 100)
    assert Fraction(98, 100) < xyl_eta_lo <= xyl_eta_hi
    assert hb_eta_hi < xyl_eta_lo


def test_z3_asymptotic_barriers_and_universal_monotonicity() -> None:
    """Verify Z3 Optimize exact asymptotic barriers, kernel admissibility, and universal monotonicity."""
    assert verify_zd_monotonicity_z3() is True

    hb92 = LINNIK_REGIMES["HeathBrown_1992"]
    xyl11 = LINNIK_REGIMES["Xylouris_2011"]
    hb_gm = LINNIK_REGIMES["HB92_GuthMaynard_Transfer"]
    hb_dh = LINNIK_REGIMES["HB92_DensityHypothesis"]

    c_hb = verify_linnik_z3_constraints(hb92, Fraction(11, 2))
    assert c_hb.z3_feasible is True
    assert c_hb.asymptotic_barrier_verified is True
    assert c_hb.z3_asymptotic_L_barrier == Fraction(39, 10)

    c_xyl = verify_linnik_z3_constraints(xyl11, Fraction(5, 1))
    assert c_xyl.z3_feasible is True
    assert c_xyl.asymptotic_barrier_verified is True
    assert c_xyl.z3_asymptotic_L_barrier == Fraction(39, 10)

    c_gm = verify_linnik_z3_constraints(hb_gm, Fraction(11, 2))
    assert c_gm.asymptotic_barrier_verified is True
    assert c_gm.z3_asymptotic_L_barrier == Fraction(99, 26)

    c_dh = verify_linnik_z3_constraints(hb_dh, Fraction(5, 1))
    assert c_dh.asymptotic_barrier_verified is True
    assert c_dh.z3_asymptotic_L_barrier == Fraction(7, 2)

    # Below u_min must be rejected as kernel-inadmissible in Z3.
    c_bad = verify_linnik_z3_constraints(hb92, Fraction(39, 10))
    assert c_bad.kernel_support_admissible is False
    assert c_bad.z3_feasible is False


def test_published_benchmarks_primal_and_dual_farkas_certificates() -> None:
    """Certify Heath-Brown (L <= 5.5) & Xylouris (L <= 5.0) via exact rational primal/dual LP."""
    solver = LinnikLPSolver(n_bins=36, n_lambda=24)
    hb92 = LINNIK_REGIMES["HeathBrown_1992"]
    xyl11 = LINNIK_REGIMES["Xylouris_2011"]

    # Heath-Brown (1992): L = 5.5 primal-certified, L = 5.3 dual-Farkas-infeasible.
    res_hb_ok = solver.solve(hb92, Fraction(11, 2))
    assert res_hb_ok.primal_verified is True
    assert res_hb_ok.dual_verified is True
    assert res_hb_ok.weak_duality_verified is True
    assert res_hb_ok.linnik_certified is True
    assert res_hb_ok.infeasibility_certified is False
    assert res_hb_ok.t_primal_lo > Fraction(0, 1)
    assert res_hb_ok.t_primal_lo <= res_hb_ok.t_dual_hi

    res_hb_no = solver.solve(hb92, Fraction(53, 10))
    assert res_hb_no.primal_verified is True
    assert res_hb_no.dual_verified is True
    assert res_hb_no.weak_duality_verified is True
    assert res_hb_no.linnik_certified is False
    assert res_hb_no.infeasibility_certified is True
    assert res_hb_no.t_dual_hi < Fraction(0, 1)

    # Xylouris (2011): L = 5.0 primal-certified, L = 4.75 dual-Farkas-infeasible.
    res_xyl_ok = solver.solve(xyl11, Fraction(5, 1))
    assert res_xyl_ok.primal_verified is True
    assert res_xyl_ok.dual_verified is True
    assert res_xyl_ok.weak_duality_verified is True
    assert res_xyl_ok.linnik_certified is True
    assert res_xyl_ok.t_primal_lo > Fraction(0, 1)

    res_xyl_no = solver.solve(xyl11, Fraction(19, 4))
    assert res_xyl_no.primal_verified is True
    assert res_xyl_no.dual_verified is True
    assert res_xyl_no.weak_duality_verified is True
    assert res_xyl_no.infeasibility_certified is True
    assert res_xyl_no.t_dual_hi < Fraction(0, 1)

    # Independently re-verify exact Fraction simplex, box, and Lipschitz constraints on w_rat.
    mat = build_linnik_scenario_matrix(hb92, Fraction(11, 2), n_bins=36, n_lambda=24)
    w = res_hb_ok.w_rat
    assert sum(w, Fraction(0, 1)) == Fraction(1, 1)
    assert all(Fraction(0, 1) <= w[j] <= mat.u_box_max[j] for j in range(mat.n_free))
    assert all(abs(w[j + 1] - w[j]) <= mat.delta_lip for j in range(mat.n_free - 1))
    assert sum(res_hb_ok.p_rat, Fraction(0, 1)) == Fraction(1, 1)
    for i in range(len(mat.scenario_labels)):
        exact_val = sum((mat.c_lo[i][j] * w[j] for j in range(mat.n_free)), Fraction(0, 1))
        assert exact_val >= res_hb_ok.t_primal_lo > Fraction(0, 1)


def test_zero_density_impact_study_monotonicity_and_report() -> None:
    """Verify full zero-density -> Linnik sensitivity cascade, monotonicity, and report rendering."""
    study = run_linnik_zero_density_study(n_bins=30, n_lambda=20, tol=Fraction(1, 25))

    assert study.z3_monotonicity_proved is True
    assert study.published_checks["HB92_at_5.5"].linnik_certified is True
    assert study.published_checks["HB92_at_5.25"].infeasibility_certified is True
    assert study.published_checks["Xylouris11_at_5.0"].linnik_certified is True
    assert study.published_checks["Xylouris11_at_4.75"].linnik_certified is False
    assert study.published_checks["Xylouris11_at_4.75"].t_primal_lo < Fraction(0, 1)

    # Every canonical bracket must have primal-certified upper bound and dual-certified lower bound.
    for br in study.regime_brackets.values():
        assert br.cert_result.linnik_certified is True
        assert br.infeas_result.infeasibility_certified is True
        assert br.asymptotic_L_barrier < br.L_infeas < br.L_cert

    # Strict monotone improvement as A_LF sharpens: Huxley (12/5) -> GM (30/13) -> DH (2).
    assert (
        study.regime_brackets["HB92_DensityHypothesis"].L_cert
        < study.regime_brackets["HB92_GuthMaynard_Transfer"].L_cert
        < study.regime_brackets["HeathBrown_1992"].L_cert
        <= Fraction(11, 2)
    )
    assert (
        study.regime_brackets["Xylouris11_DensityHypothesis"].L_cert
        < study.regime_brackets["Xylouris11_GuthMaynard_Transfer"].L_cert
        < study.regime_brackets["Xylouris_2011"].L_cert
        <= Fraction(5, 1)
    )

    # Xylouris strictly dominates Heath-Brown at every A_LF along the sensitivity curve.
    for pt in study.sensitivity_curve:
        assert pt.xyl_bracket.L_cert < pt.hb_bracket.L_cert

    # Marginal sensitivity dL*/dA_LF strictly exceeds the asymptotic DH slope 1.
    assert study.hb_gm_delta_L < 0.0
    assert study.hb_dh_delta_L < study.hb_gm_delta_L
    assert study.xyl_gm_delta_L < 0.0
    assert study.xyl_dh_delta_L < study.xyl_gm_delta_L
    assert study.hb_marginal_dL_dA > 1.0
    assert study.xyl_marginal_dL_dA > 1.0

    # Serialization and Markdown rendering sanity checks.
    payload = study.to_dict()
    assert payload["z3_monotonicity_proved"] is True
    assert len(payload["sensitivity_curve"]) == 7
    md = study.render_markdown()
    assert "HeathBrown_1992" in md
    assert "Xylouris_2011" in md
    assert "30/13" in md
    assert "12/5" in md
    assert "ACHIEVABLE (Primal)" in md
    assert "INFEASIBLE (Dual Farkas)" in md


def test_validation_guards_and_report_artifact() -> None:
    """Verify input validation guards and presence of the generated Phase 15 report artifact."""
    with pytest.raises(ValueError, match="sieve_ratio_s"):
        LinnikRegime(
            name="bad_sieve",
            label="Bad",
            year=2026,
            citation="test",
            zd_envelope_name="Custom",
            a_lf=Fraction(12, 5),
            c_zd=Fraction(1, 1),
            lambda_0=Fraction(1, 3),
            delta_dh=Fraction(2, 3),
            c_dh=Fraction(3, 5),
            sieve_ratio_s=Fraction(2, 1),  # must be > 2
            m_max=Fraction(3, 2),
            s_max=Fraction(3, 1),
        )

    with pytest.raises(ValueError, match="exceed u_min"):
        build_linnik_scenario_matrix(LINNIK_REGIMES["HeathBrown_1992"], Fraction(39, 10))

    report_path = Path(__file__).resolve().parents[1] / "results" / "phase15" / "linnik_constant_report.md"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Phase 15 Track D2" in content
    assert "HB92_at_5.5" in content
    assert "Xylouris11_at_5.0" in content
