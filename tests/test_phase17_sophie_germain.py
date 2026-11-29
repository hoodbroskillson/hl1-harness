"""Phase 17 Track 32 Tests: Sophie Germain Primes (p, 2p + 1) & Chen 2p + 1 = P_2 Certified Harman LP."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.sophie_germain_lp import (
    SOPHIE_GERMAIN_REGIMES,
    certify_sophie_germain_p2,
    certify_sophie_germain_parity_barrier,
    certify_sophie_germain_singular_series,
    run_sophie_germain_empirical_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase17" / "sophie_germain_report.md"


def test_sophie_germain_singular_series_mpmath_iv() -> None:
    """Outward-rounded mpmath.iv enclosure strictly brackets C_2 = 0.6601618158... and 2*C_2."""
    ss = certify_sophie_germain_singular_series(prime_cutoff=20_000)
    assert isinstance(ss.c2_lo, Fraction) and isinstance(ss.c2_hi, Fraction)
    assert ss.c2_lo < Fraction(660161816, 10**9) < ss.c2_hi
    assert ss.two_c2_lo < Fraction(1320323632, 10**9) < ss.two_c2_hi
    assert ss.c2_hi - ss.c2_lo < Fraction(1, 10**4)


@pytest.mark.parametrize("cfg", SOPHIE_GERMAIN_REGIMES, ids=[c["label"] for c in SOPHIE_GERMAIN_REGIMES])
def test_sophie_germain_p2_certified_harman_lp(cfg: dict) -> None:
    """Certify strictly positive C_SG > 0 for 2p + 1 = P_2 with Farkas + HostileHarmanAuditor."""
    ss = certify_sophie_germain_singular_series(prime_cutoff=5_000)
    res = certify_sophie_germain_p2(
        cfg["regime"],
        cfg["theta"],
        sieve_alpha=cfg["sieve_alpha"],
        split_beta=cfg["split_beta"],
        label=cfg["label"],
        status=cfg["status"],
        singular_series=ss,
    )
    assert res.primal_verified
    assert res.dual_verified
    assert res.weak_duality_verified
    assert res.hostile_audit_passed
    assert res.certified_positive_p2
    assert res.c_sg_lo > Fraction(0, 1)
    assert res.c_sg_lo <= res.c_sg_hi
    assert res.abs_const_lo > Fraction(0, 1)
    assert res.abs_const_lo <= res.abs_const_hi


def test_sophie_germain_p2_monotone_regime_ordering() -> None:
    """Classical BV (0.50) < BFI (0.52) < Maynard trilinear (0.55) in certified C_SG_lo."""
    ss = certify_sophie_germain_singular_series(prime_cutoff=5_000)
    vals = [
        certify_sophie_germain_p2(
            cfg["regime"],
            cfg["theta"],
            sieve_alpha=cfg["sieve_alpha"],
            split_beta=cfg["split_beta"],
            singular_series=ss,
        ).c_sg_lo
        for cfg in SOPHIE_GERMAIN_REGIMES
    ]
    assert vals[0] < vals[1] < vals[2]


@pytest.mark.parametrize("cfg", SOPHIE_GERMAIN_REGIMES, ids=[c["label"] for c in SOPHIE_GERMAIN_REGIMES])
def test_true_sophie_germain_prime_parity_barrier(cfg: dict) -> None:
    """Exact rational dual Farkas certificate must prove net_hi < 0 for true Sophie Germain primes."""
    ss = certify_sophie_germain_singular_series(prime_cutoff=5_000)
    res = certify_sophie_germain_parity_barrier(
        cfg["regime"],
        cfg["theta"],
        sieve_alpha=cfg["parity_sieve_alpha"],
        label=f"{cfg['label']}_PrimeParity",
        singular_series=ss,
    )
    assert res.primal_verified
    assert res.dual_verified
    assert res.weak_duality_verified
    assert res.hostile_audit_passed
    assert res.parity_barrier_certified
    assert not res.certified_positive_p2
    assert res.c_sg_hi < Fraction(0, 1)


def test_sophie_germain_empirical_audit_up_to_200k() -> None:
    """Deterministic sieve up to X = 200,000 matches OEIS Sophie Germain counts and HL scaling."""
    emp = run_sophie_germain_empirical_audit(x_max=200_000)
    # First 12 Sophie Germain primes (OEIS A005384)
    assert emp.first_12_sg_primes == [2, 3, 5, 11, 23, 29, 41, 53, 83, 89, 113, 131]

    by_x = {cp.x: cp for cp in emp.checkpoints}
    # Known exact counts: pi(200_000) = 17_984; pi_SG(1_000) = 37, pi_SG(10_000) = 190, pi_SG(100_000) = 1171
    assert by_x[1_000].sophie_germain_primes == 37
    assert by_x[10_000].sophie_germain_primes == 190
    assert by_x[100_000].sophie_germain_primes == 1_171
    assert by_x[200_000].pi_x == 17_984
    assert by_x[200_000].sophie_germain_primes > 2_000
    assert by_x[200_000].sophie_germain_p2 > by_x[200_000].sophie_germain_primes
    # Empirical ratios near HL prediction (~1.16 for SG primes, ~4.0 for P_2)
    assert 0.9 < by_x[200_000].sg_to_hl_ratio < 1.4
    assert by_x[200_000].p2_to_hl_ratio > 2.0


def test_phase17_sophie_germain_report_exists_and_clean() -> None:
    """Verify results/phase17/sophie_germain_report.md exists with all sections and zero FAILs."""
    assert REPORT_PATH.exists(), f"Missing report: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Classical_BV_0.50" in text
    assert "BFI_Bilinear_0.52" in text
    assert "Maynard_Trilinear_0.55" in text
    assert "Parity Barrier" in text
    assert "200,000" in text
    assert "| FAIL |" not in text
