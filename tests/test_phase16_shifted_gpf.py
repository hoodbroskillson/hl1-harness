"""Tests for Phase 16 Track 11: Certified Greatest Prime Factor of Shifted Primes P^+(p + 2) > p^delta."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.shifted_prime_gpf import (
    LITERATURE_GPF_BENCHMARKS,
    SHIFTED_GPF_REGIMES,
    ShiftedGPFRegime,
    ShiftedPrimeGPFSolver,
    certify_gpf_margin_iv,
    run_shifted_prime_gpf_study,
)


def test_exact_goldfeld_baseline_and_interval_soundness() -> None:
    """Verify outward-rounded Chebyshev-Hooley integral reproduces Goldfeld (1969) 0.61060 at theta=1/2."""
    # Goldfeld (1969): 1 - (1/2)e^{-1/4} ~= 0.6105996...
    m_below = certify_gpf_margin_iv(Fraction(1, 2), Fraction(6105, 10000), Fraction(0, 1), Fraction(0, 1))
    m_above = certify_gpf_margin_iv(Fraction(1, 2), Fraction(6107, 10000), Fraction(0, 1), Fraction(0, 1))
    assert m_below.net_lo <= m_below.net_hi
    assert m_below.gpf_certified is True
    assert m_below.net_lo > Fraction(0, 1)
    assert m_above.infeasibility_certified is True
    assert m_above.net_hi < Fraction(0, 1)

    # Parity floor check: even with arbitrarily large gain G = 100, at delta = 1 (theta = 13/25),
    # C_BT(alpha) >= 1 forces integral >= 1 - theta so net_hi <= 0.
    m_huge_gain = certify_gpf_margin_iv(Fraction(13, 25), Fraction(1, 1), Fraction(100, 1), Fraction(100, 1))
    assert m_huge_gain.net_hi <= Fraction(0, 1)
    assert m_huge_gain.gpf_certified is False


def test_full_shifted_prime_gpf_study_and_primal_dual_certificates() -> None:
    """Certify all 4 dispersion + 4D Harman LP regimes and verify exact rational monotonicity."""
    study = run_shifted_prime_gpf_study(tol=Fraction(1, 2000))

    bv = study.results["Classical_BV_0.50"]
    bfi = study.results["BFI_0.52"]
    m55 = study.results["Maynard_Trilinear_0.55"]
    m58 = study.results["Maynard_Trilinear_0.58"]

    for res in study.results.values():
        assert res.z3_dispersion.feasible is True
        assert res.harman_4d.primal_verified is True
        assert res.harman_4d.dual_verified is True
        assert res.harman_4d.weak_duality_verified is True
        assert res.harman_4d.certified_gain_lo > Fraction(1, 1)
        assert res.harman_4d.certified_gain_lo <= res.harman_4d.certified_gain_hi
        assert res.margin_at_cert.gpf_certified is True
        assert res.margin_at_cert.net_lo > Fraction(0, 1)
        assert res.margin_at_infeas.infeasibility_certified is True
        assert res.margin_at_infeas.net_hi < Fraction(0, 1)
        assert res.baseline_delta_cert < res.harman_delta_cert < res.harman_delta_infeas
        assert res.harman_lift_delta > 0.03

    # Strict monotone hierarchy across dispersion regimes: BV(0.50) < BFI(0.52) < Maynard(0.55) < Maynard(0.58).
    assert (
        bv.harman_delta_cert
        < bfi.harman_delta_cert
        < m55.harman_delta_cert
        < m58.harman_delta_cert
    )

    # Quantitative literature benchmark checks:
    # - Classical BV (0.50) + 4D Harman LP beats Goldfeld (0.6106) and certifies delta > 0.65.
    assert bv.benchmark_margins["Goldfeld_1969"].gpf_certified is True
    assert bv.harman_delta_cert >= Fraction(65, 100)
    assert bv.benchmark_margins["Fouvry_1984"].infeasibility_certified is True

    # - BFI (0.52) + 4D Harman LP certifies Fouvry (1984, 0.6687) with strictly positive net_lo.
    assert bfi.benchmark_margins["Fouvry_1984"].gpf_certified is True
    assert bfi.harman_delta_cert >= Fraction(673, 1000)

    # - Maynard Trilinear (0.55 & 0.58) + 4D Harman LP certifies Baker-Harman (1996, 0.677) and > 0.70 / 0.74.
    assert m55.benchmark_margins["Baker_Harman_1996"].gpf_certified is True
    assert m55.harman_delta_cert >= Fraction(707, 1000)
    assert m58.benchmark_margins["Baker_Harman_1996"].gpf_certified is True
    assert m58.harman_delta_cert >= Fraction(741, 1000)

    # Two-layer parity-honesty audit & Z3 dispersion ceiling UNSAT checks.
    audit = study.parity_audit
    assert audit.passed is True
    assert audit.all_gpf_blocked_at_one is True
    assert audit.twin_primes_bfi.dual_verified is True
    assert audit.twin_primes_bfi.certified_net_hi < Fraction(0, 1)
    assert audit.twin_primes_maynard.dual_verified is True
    assert audit.twin_primes_maynard.certified_net_hi < Fraction(0, 1)
    assert audit.z3_ceiling_unsat_checks["BFI_bilinear_theta_3_5_UNSAT"] is True
    assert audit.z3_ceiling_unsat_checks["Maynard_trilinear_theta_2_3_UNSAT"] is True

    # Serialization & Markdown rendering sanity checks.
    payload = study.to_dict()
    assert payload["parity_audit"]["passed"] is True
    assert set(payload["results"].keys()) == set(SHIFTED_GPF_REGIMES.keys())
    md = study.render_markdown()
    assert "Classical_BV_0.50" in md
    assert "BFI_0.52" in md
    assert "Maynard_Trilinear_0.55" in md
    assert "Maynard_Trilinear_0.58" in md
    assert "parity_audit.passed = True" in md


def test_validation_guards_and_report_artifact() -> None:
    """Verify domain guards and presence of the generated Phase 16 report artifact."""
    with pytest.raises(ValueError, match="theta"):
        ShiftedGPFRegime(
            name="bad_theta",
            label="Bad",
            dispersion_regime="BFI_bilinear",
            theta=Fraction(1, 3),
            sieve_alpha=Fraction(1, 8),
            well_factorable=False,
            citation="invalid",
        )

    with pytest.raises(ValueError, match="gain_lo"):
        certify_gpf_margin_iv(Fraction(1, 2), Fraction(3, 5), Fraction(2, 1), Fraction(1, 1))

    with pytest.raises(ValueError, match="strictly less than 2\\*theta"):
        certify_gpf_margin_iv(Fraction(1, 2), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))

    report_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "phase16"
        / "shifted_prime_gpf_report.md"
    )
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Phase 16 Track 11" in text
    assert "BFI_0.52" in text
    assert "Maynard_Trilinear_0.58" in text
    assert "Baker-Harman" in text
