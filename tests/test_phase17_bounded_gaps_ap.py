"""Phase 17 Track 24 pytest suite: Bounded Prime Gaps in Arithmetic Progressions H_m(q, a)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.bounded_gaps_ap import (
    DEFAULT_AP_MODULI,
    certify_ap_scaling_law_z3_iv,
    certify_h1_ap_sieve_iv,
    certify_h2_ap_sieve_iv,
    euler_compression_fraction,
    euler_totient,
    find_q_admissible_tuple,
    prime_factors,
    verify_q_admissible_exact,
)


def test_euler_totient_and_q_admissibility_negative_controls() -> None:
    """Verify exact Euler totient, compression fractions, and positive/negative admissibility controls."""
    assert euler_totient(30) == 8
    assert euler_totient(210) == 48
    assert prime_factors(210) == [2, 3, 5, 7]
    assert euler_compression_fraction(210) == Fraction(8, 35)
    assert euler_compression_fraction(30) == Fraction(4, 15)

    # Positive control: {0, 1, 2} is 6-admissible for a = 1 (gives {1, 7, 13}, avoiding 2 and 3!)
    assert verify_q_admissible_exact([0, 1, 2], k=3, q=6, a=1) == 12

    # Negative control 1: gcd(a, q) != 1 must be rejected
    with pytest.raises(ValueError, match="gcd"):
        verify_q_admissible_exact([0, 1, 2], k=3, q=6, a=2)

    # Negative control 2: {0, 2, 4} passes p=2 but is NOT 5-admissible (covers all 3 residues mod 3, and 3 nmid 5)
    with pytest.raises(ValueError, match="modulo p=3"):
        verify_q_admissible_exact([0, 2, 4], k=3, q=5, a=1)

    # Negative control 3: {0, 1} is NOT 3-admissible (covers both residues mod 2, and 2 nmid 3)
    with pytest.raises(ValueError, match="modulo p=2"):
        verify_q_admissible_exact([0, 1], k=2, q=3, a=1)


def test_q_coprime_tuples_compression_for_all_8_moduli_h1() -> None:
    """Verify deterministic q-admissible k=52 tuples and phi(q)/q compression across all 8 moduli."""
    base = find_q_admissible_tuple(52, q=1, a=1, n_cutoffs=8, n_offsets=6)
    assert base.admissible is True

    for q in DEFAULT_AP_MODULI:
        res = find_q_admissible_tuple(52, q=q, a=1, n_cutoffs=8, n_offsets=6)
        assert res.admissible is True
        assert verify_q_admissible_exact(res.offsets, 52, q, 1) == res.physical_ap_diameter
        # Strict compression over naive q * H(52)
        assert res.h_q_diameter < base.h_q_diameter
        assert res.physical_ap_diameter < q * base.h_q_diameter
        # Empirical compression ratio tracks phi(q)/q
        emp_ratio = res.h_q_diameter / base.h_q_diameter
        theo_ratio = float(euler_compression_fraction(q))
        assert emp_ratio < theo_ratio * 1.35

    # Specifically check dramatic compression at q = 210 (phi(210)/210 = 8/35 ~ 0.2286)
    res_210 = find_q_admissible_tuple(52, q=210, a=1, n_cutoffs=8, n_offsets=6)
    assert res_210.physical_ap_diameter < (210 * base.h_q_diameter) // 3


def test_live_h1_and_h2_ap_sieve_certification_iv_and_scaling_z3() -> None:
    """Live outward-rounded mpmath.iv certification of H_1(q,a) & H_2(q,a) + Z3 scaling proofs."""
    h1_cert = certify_h1_ap_sieve_iv(k=52, dps=35)
    assert h1_cert.certified is True
    assert h1_cert.quotient_lower > 4.0

    h2_cert = certify_h2_ap_sieve_iv(k=3450, dps=35)
    assert h2_cert.certified is True
    assert h2_cert.quotient_lower > 8.0

    # Deterministic H_2(q, a) compression check at q = 30 and q = 210
    base_h2 = find_q_admissible_tuple(3450, q=1, a=1, n_cutoffs=4, n_offsets=2)
    t30 = find_q_admissible_tuple(3450, q=30, a=1, n_cutoffs=4, n_offsets=2)
    t210 = find_q_admissible_tuple(3450, q=210, a=1, n_cutoffs=4, n_offsets=2)
    assert t30.admissible and t210.admissible
    assert t30.h_q_diameter < base_h2.h_q_diameter * 0.35
    assert t210.h_q_diameter < base_h2.h_q_diameter * 0.28

    # General asymptotic phi(q) & q*phi(q) scaling law certification via Z3 + mpmath.iv
    sc = certify_ap_scaling_law_z3_iv(h1_cert, h2_cert, moduli=DEFAULT_AP_MODULI, dps=40)
    assert sc.z3_fixed_q_compression_proved is True
    assert sc.z3_uniform_q_phi_q_proved is True
    assert sc.iv_euler_product_verified is True
    assert sc.max_euler_discrepancy < 1e-30


def test_phase17_bounded_gaps_ap_report_exists() -> None:
    """Verify the generated Phase 17 Track 24 report exists and contains all 8 moduli and proofs."""
    report = Path("results/phase17/bounded_gaps_ap_report.md")
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "Phase 17 Track 24" in text
    for q in DEFAULT_AP_MODULI:
        assert f"| `{q}` |" in text
    assert "8/35" in text
    assert "True" in text
