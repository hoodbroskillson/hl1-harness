"""Phase 16 Track 10 tests: Certified Chen-Wu Variable-Weight Switching LP (p + 2 = P_2)."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path

from mpmath import iv
import pytest

from hl1_harness.chen_wu_switching_lp import (
    PHASE15_BV_CHEN_LO,
    ChenWuSwitchingReport,
    enclose_1d_sieve_L1,
    enclose_high_a2_switching,
    linear_sieve_F_iv,
    linear_sieve_f_iv_sharp,
    run_chen_wu_switching_pipeline,
)
from hl1_harness.harman_sieve import linear_sieve_F, linear_sieve_f

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "chen_wu_switching_report.md"


@pytest.fixture(scope="module")
def chen_wu_report() -> ChenWuSwitchingReport:
    """Run the full Phase 16 Track 10 Chen-Wu switching pipeline once per module."""
    return run_chen_wu_switching_pipeline(n_bins=24)


def test_sharp_linear_sieve_interval_enclosures_contain_true_values() -> None:
    """Verify outward-rounded mpmath.iv enclosures for f(s) and F(s) trap reference values."""
    for s in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
        f_iv = linear_sieve_f_iv_sharp(s)
        F_iv = linear_sieve_F_iv(s)
        f_ref = linear_sieve_f(s)
        F_ref = linear_sieve_F(s)
        assert float(f_iv.a) - 1e-6 <= f_ref <= float(f_iv.b) + 1e-6
        assert float(F_iv.a) - 1e-6 <= F_ref <= float(F_iv.b) + 1e-6
        assert float(f_iv.b - f_iv.a) < 0.02
        assert float(F_iv.b - F_iv.a) < 0.02

    # Exact closed-form check: F(2) = e^gamma
    eg = float(iv.exp(iv.euler).a)
    f2 = linear_sieve_F_iv(Fraction(2, 1))
    assert float(f2.a) <= eg + 1e-12 and float(f2.b) >= eg - 1e-12

    # High-a2 switching integral and 1D L1 integral have tight outward-rounded widths
    l_lo, l_hi = enclose_1d_sieve_L1(0.10, 1.0 / 3.0, 0.10, 0.50, n_panels=160)
    assert Fraction(0, 1) < l_lo <= l_hi
    assert float(l_hi - l_lo) < 0.05

    u_lo, u_hi = enclose_high_a2_switching(0.10, 1.0 / 3.0, 0.50, n_panels=160)
    assert Fraction(0, 1) < u_lo <= u_hi
    assert float(u_hi - u_lo) < 0.04


def test_chen_wu_exact_rational_primal_dual_verification(
    chen_wu_report: ChenWuSwitchingReport,
) -> None:
    """Verify Z3 dispersion, exact Fraction primal/dual feasibility, and weak duality across all 5 regimes."""
    assert len(chen_wu_report.switching_results) == 5

    for res in chen_wu_report.switching_results:
        assert res.z3_dispersion_verified is True
        assert res.primal_verified is True
        assert res.dual_verified is True
        assert res.weak_duality_verified is True
        assert res.c_chen_lo > Fraction(0, 1)
        assert res.c_chen_lo <= res.c_chen_hi
        assert res.duality_gap == res.c_chen_hi - res.c_chen_lo
        assert res.duality_gap >= Fraction(0, 1)
        assert res.c_chen_c2_lo == Fraction(2, 1) * res.c_chen_lo
        assert res.c_chen_c2_hi == Fraction(2, 1) * res.c_chen_hi
        assert all(Fraction(0, 1) <= w <= Fraction(1, 1) for w in res.w_rat)


def test_chen_wu_unconditional_bounds_beat_baselines(
    chen_wu_report: ChenWuSwitchingReport,
) -> None:
    """Verify strict improvement over Phase 15 and literature benchmarks across switching regimes."""
    bv = chen_wu_report.bv_pure_result
    # Strictly beats Phase 15's 0.371236 (in 2*C_2 units) and Halberstam-Richert 0.689 (in C_2 units)
    assert bv.c_chen_lo > PHASE15_BV_CHEN_LO
    assert bv.c_chen_c2_lo > Fraction(74, 100)
    assert float(bv.duality_gap) < 0.04
    # Variable-weight LP automatically discovers cutoff beta < 1/3 (Chen 1978 phenomenon)
    assert bv.cutoff_beta_approx < 1.0 / 3.0

    bfi_sw = chen_wu_report.bv_bfi_switching_result
    assert bfi_sw.c_chen_lo > Fraction(56, 100)
    assert bfi_sw.c_chen_c2_lo > Fraction(112, 100)

    may_sw = chen_wu_report.bv_maynard_switching_result
    assert may_sw.c_chen_lo > Fraction(64, 100)
    assert may_sw.c_chen_c2_lo > Fraction(128, 100)

    # Monotone ordering with stronger switching/sieve levels
    by_label = {r.label: r for r in chen_wu_report.switching_results}
    assert (
        bv.c_chen_lo
        < bfi_sw.c_chen_lo
        < may_sw.c_chen_lo
        < by_label["BFI_well_factorable_switching"].c_chen_lo
        < by_label["Maynard_well_factorable_switching"].c_chen_lo
    )


def test_twin_primes_parity_barrier_honesty(
    chen_wu_report: ChenWuSwitchingReport,
) -> None:
    """Verify strict Twin Primes parity-barrier honesty (certified_net_hi < 0) in both frameworks."""
    assert chen_wu_report.twin_p1_barrier_certified is True
    assert chen_wu_report.twin_p1_upper_bound < Fraction(0, 1)

    for tw in (chen_wu_report.twin_harman_bv_audit, chen_wu_report.twin_harman_maynard_audit):
        assert tw.primal_verified is True
        assert tw.dual_verified is True
        assert tw.weak_duality_verified is True
        assert tw.parity_barrier_certified is True
        assert tw.prime_certified is False
        assert tw.certified_net_hi < Fraction(0, 1)


def test_report_serialization_and_artifact_exists(
    chen_wu_report: ChenWuSwitchingReport,
) -> None:
    """Verify JSON serialization, rendered Markdown, and generated Phase 16 report artifact."""
    encoded = json.dumps(chen_wu_report.to_dict())
    assert len(encoded) > 500

    md = chen_wu_report.render_markdown()
    for token in (
        "Phase 16 Track 10",
        "BV_pure_switching",
        "BV_plus_BFI_trilinear_switching",
        "BV_plus_Maynard_trilinear_switching",
        "Parity-Barrier",
        "PASS / PASS / PASS",
    ):
        assert token in md

    assert REPORT_PATH.exists(), f"Missing generated report at {REPORT_PATH}"
    disk_text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Phase 16 Track 10" in disk_text
    assert "BV_pure_switching" in disk_text
