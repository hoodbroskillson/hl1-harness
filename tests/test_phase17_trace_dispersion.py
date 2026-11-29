"""Tests for Phase 17 Track 22: FKM Trace-Function, Hyper-Kloosterman & Maynard Trilinear Dispersion."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.trace_function_dispersion import (
    HYPER_KLOOSTERMAN_SPECS,
    TRACE_DISPERSION_REGIMES,
    eval_fkm_bilinear_saving,
    eval_kms_sub_pv_saving,
    generate_phase17_trace_dispersion_report,
    make_hyper_kloosterman_spec,
    optimize_trace_dispersion_regime,
    verify_trace_dispersion_theorems_z3,
)


def test_z3_formal_trace_dispersion_theorems() -> None:
    checks = verify_trace_dispersion_theorems_z3()
    for name, ok in checks.items():
        assert ok is True, f"Z3 trace dispersion check failed: {name}"
    assert checks["all_verified"] is True


def test_hyper_kloosterman_weil_deligne_katz_specs() -> None:
    kl2 = HYPER_KLOOSTERMAN_SPECS["Kl_2"]
    assert kl2.rank == 2
    assert kl2.torus_dim == 1
    assert kl2.raw_trivial_exp == Fraction(1, 1)
    assert kl2.deligne_bound_exp == Fraction(1, 2)
    assert kl2.sqrt_saving_exp == Fraction(1, 2)
    assert kl2.monodromy_group == "SL_2"

    kl3 = HYPER_KLOOSTERMAN_SPECS["Kl_3"]
    assert kl3.torus_dim == 2
    assert kl3.deligne_bound_exp == Fraction(1, 1)
    assert kl3.sqrt_saving_exp == Fraction(1, 1)
    assert kl3.monodromy_group == "SL_3"

    kl4 = HYPER_KLOOSTERMAN_SPECS["Kl_4"]
    assert kl4.torus_dim == 3
    assert kl4.deligne_bound_exp == Fraction(3, 2)
    assert kl4.sqrt_saving_exp == Fraction(3, 2)
    assert kl4.monodromy_group == "Sp_4"

    kl6 = make_hyper_kloosterman_spec(6)
    assert kl6.sqrt_saving_exp == Fraction(5, 2)
    assert kl6.monodromy_group == "Sp_6"

    with pytest.raises(ValueError):
        make_hyper_kloosterman_spec(1)


def test_fkm_and_kms_bilinear_trace_function_savings() -> None:
    # FKM (2014) hits Polya-Vinogradov wall at mu = nu = 1/2
    assert eval_fkm_bilinear_saving(Fraction(1, 2), Fraction(1, 2)) == Fraction(0, 1)
    # Above 1/2: min(1/4, nu/2, mu/2 - 1/4)
    assert eval_fkm_bilinear_saving(Fraction(3, 5), Fraction(2, 5)) == Fraction(1, 20)
    assert eval_fkm_bilinear_saving(Fraction(1, 1), Fraction(1, 2)) == Fraction(1, 4)
    # Symmetry in (mu, nu)
    assert eval_fkm_bilinear_saving(Fraction(2, 5), Fraction(3, 5)) == Fraction(1, 20)

    # KMS (2017) breaks Polya-Vinogradov barrier: exact 1/32 at mu = nu = 1/2
    assert eval_kms_sub_pv_saving(Fraction(1, 2), Fraction(1, 2)) == Fraction(1, 32)
    assert eval_kms_sub_pv_saving(Fraction(2, 5), Fraction(2, 5)) == Fraction(1, 160)
    # Below mu + nu = 3/4: no sub-PV saving
    assert eval_kms_sub_pv_saving(Fraction(3, 8), Fraction(3, 8)) == Fraction(0, 1)


def test_exact_z3_optima_all_regimes_and_d3_gains() -> None:
    expected = {
        "d3_Kl2_classical": Fraction(1, 2),
        "d3_FI_1985_Kl3": Fraction(58, 115),
        "d3_HB_1986_Kl3": Fraction(21, 41),
        "d3_FKM_2015_individual": Fraction(12, 23),
        "d3_FKM_2015_fixed_residue": Fraction(9, 17),
        "Kl2_BFI_1986_fixed_residue": Fraction(9, 16),
        "Kl2_BFI_1986_well_factorable": Fraction(4, 7),
        "Kl4_Maynard_2020_well_factorable": Fraction(3, 5),
    }
    assert set(expected) == set(TRACE_DISPERSION_REGIMES)

    optima = {}
    for name, ref in expected.items():
        res = optimize_trace_dispersion_regime(name)
        assert res.feasible is True
        assert res.optimal_theta == ref, f"{name}: got {res.optimal_theta}, expected {ref}"
        assert res.exact_match is True
        assert res.binding_labels, f"{name}: expected non-empty binding constraints"
        assert res.theta_iv_lo is not None and res.theta_iv_hi is not None
        assert res.theta_iv_lo <= float(ref) <= res.theta_iv_hi
        optima[name] = res.optimal_theta

    # Exact rational gain identities on d_3(n)
    assert optima["d3_FKM_2015_individual"] - optima["d3_HB_1986_Kl3"] == Fraction(9, 943)
    assert optima["d3_FKM_2015_fixed_residue"] - optima["d3_FKM_2015_individual"] == Fraction(3, 391)
    assert optima["Kl4_Maynard_2020_well_factorable"] - optima["Kl2_BFI_1986_well_factorable"] == Fraction(1, 35)


def test_generate_phase17_trace_dispersion_report(tmp_path: Path) -> None:
    out_md = tmp_path / "trace_function_dispersion_report.md"
    summary = generate_phase17_trace_dispersion_report(output_path=out_md)
    assert summary["z3_checks"]["all_verified"] is True
    assert summary["num_regimes"] == len(TRACE_DISPERSION_REGIMES)
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "12/23" in text
    assert "9/17" in text
    assert "21/40" in text
    assert "1/32" in text
