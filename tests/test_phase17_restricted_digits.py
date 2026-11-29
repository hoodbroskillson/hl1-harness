"""Tests for Phase 17 Track 25 (Operation Omega): Maynard (2019) Primes with Missing Digits Lab."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.restricted_digits_maynard import (
    audit_primes_missing_digit_base10,
    certify_base_fourier_l1_iv,
    euler_phi,
    maynard_local_factor,
    run_restricted_digits_lab,
    z3_audit_base_feasibility,
)


def test_exact_maynard_local_factors_and_euler_phi() -> None:
    """Verify exact rational Maynard (2019, Theorem 1.1) local prime-density factors."""
    assert euler_phi(10) == 4
    assert euler_phi(12) == 4
    assert euler_phi(16) == 8

    # Base 10: gcd(d, 10) == 1 (d in {1, 3, 7, 9}) -> 5/6; gcd(d, 10) > 1 -> 10/9
    for d in (1, 3, 7, 9):
        assert maynard_local_factor(10, d) == Fraction(5, 6)
    for d in (0, 2, 4, 5, 6, 8):
        assert maynard_local_factor(10, d) == Fraction(10, 9)

    # Base 3, d = 2 (gcd = 1): 3*(2-1)/(2*2) = 3/4
    assert maynard_local_factor(3, 2) == Fraction(3, 4)


def test_outward_rounded_fourier_l1_norms_and_z3_wall() -> None:
    """Verify outward-rounded mpmath.iv L^1 norms across bases {3,4,5,6,8,10,12,16} and Z3 walls."""
    report = run_restricted_digits_lab(
        bases=(3, 4, 5, 6, 8, 10, 12, 16),
        subdivisions=64,
        max_digits_k=6,
    )
    assert report.base2_trivial_unsat is True

    by_b = {p.base: p for p in report.base_profiles}
    assert set(by_b) == {3, 4, 5, 6, 8, 10, 12, 16}

    # Every interval is strictly ordered and C_b >= 2 (exact at theta = 0)
    for p in report.base_profiles:
        assert 2.0 <= p.c_b_lo <= p.c_b_hi
        assert p.alpha_b_lo <= p.alpha_b_hi
        assert p.kappa_b_lo <= p.kappa_b_hi
        assert p.eta_b_lo <= p.eta_b_hi

    # b = 3, 4 hit the L^1 wall (alpha_b >= 1/2 -> Z3 UNSAT)
    assert by_b[3].z3_passes_l1_wall is False
    assert by_b[3].z3_passes_harman_sieve is False
    assert by_b[4].z3_passes_l1_wall is False
    assert by_b[4].z3_passes_harman_sieve is False

    # b = 5 passes L^1 wall (alpha_5 < 1/2) but fails Harman sparsity-parity margin
    assert by_b[5].z3_passes_l1_wall is True
    assert by_b[5].z3_passes_harman_sieve is False

    # b = 10 (d = 7) passes BOTH L^1 wall and Harman sieve margin (Maynard 2019!)
    p10 = by_b[10]
    assert p10.missing_digit == 7
    assert p10.local_factor == Fraction(5, 6)
    assert p10.alpha_b_hi < 0.5
    assert p10.z3_passes_l1_wall is True
    assert p10.z3_passes_harman_sieve is True
    assert p10.sieve_margin_lo > 0.0

    # Larger bases b = 12, 16 also pass both walls with even larger margins
    assert by_b[12].z3_passes_harman_sieve is True
    assert by_b[16].z3_passes_harman_sieve is True
    assert by_b[16].sieve_margin_lo > by_b[12].sieve_margin_lo


def test_empirical_primes_missing_digit_7_up_to_1e6() -> None:
    """Verify deterministic counts of primes missing digit 7 up to 10^6 vs Maynard's asymptotic."""
    rows = audit_primes_missing_digit_base10(missing_digit=7, max_digits_k=6)
    assert len(rows) == 6

    # Known exact pi(10^k) benchmarks
    assert rows[0].total_primes == 4 and rows[0].missing_digit_primes == 3  # 2, 3, 5 (7 excluded)
    assert rows[1].total_primes == 25 and rows[1].missing_digit_primes == 16
    assert rows[5].total_primes == 78_498
    assert rows[5].missing_digit_primes == 34_992

    # At 10^6, empirical count agrees closely with Maynard's (5/6) prediction
    assert 1.0 < rows[5].ratio_to_main_term < 1.15
    assert 0.94 < rows[5].ratio_to_log_integral < 1.02


def test_validation_guards_and_serialization() -> None:
    """Verify input validation guards and JSON/Markdown report rendering."""
    with pytest.raises(ValueError, match="base must be >= 3"):
        maynard_local_factor(2, 1)
    with pytest.raises(ValueError, match="must lie in"):
        maynard_local_factor(10, 10)
    with pytest.raises(ValueError, match="base must be >= 3"):
        certify_base_fourier_l1_iv(2)
    with pytest.raises(ValueError, match="missing_digit"):
        audit_primes_missing_digit_base10(missing_digit=11, max_digits_k=2)

    # Direct Z3 check at exact alpha = 1/2 wall -> UNSAT
    l1_ok, h_ok = z3_audit_base_feasibility(
        Fraction(1, 2), Fraction(1, 2), Fraction(1, 5), Fraction(1, 5)
    )
    assert l1_ok is False and h_ok is False

    report = run_restricted_digits_lab(bases=(3, 4, 10), subdivisions=64, max_digits_k=4)
    payload = report.to_dict()
    assert payload["base2_trivial_unsat"] is True
    md = report.render_markdown()
    assert "PASS_MAYNARD_2019" in md
    assert "BLOCKED_L1_WALL" in md
    assert "5/6" in md
