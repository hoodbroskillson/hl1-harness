"""Tests for Phase 17 Track 33: Thin-Set Primes (FI a^2+b^4, HB x^3+2y^3, Landau n^2+1)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from hl1_harness.thin_primes_fi_hb import (
    compute_fi_constant_iv,
    compute_hb_constant_estimate,
    compute_hlf_constant_estimate,
    count_thin_primes_empirical,
    generate_phase17_thin_primes_report,
    verify_all_thin_prime_theorems_z3,
    verify_thin_prime_sieve_z3,
)


def test_z3_thin_prime_parity_breaking_and_landau_unsat() -> None:
    checks = verify_all_thin_prime_theorems_z3()
    for name, ok in checks.items():
        assert ok is True, f"Z3 thin-prime check failed: {name}"
    assert checks["all_verified"] is True

    fi = verify_thin_prime_sieve_z3("Friedlander_Iwaniec_1998")
    assert fi.parity_broken is True
    assert fi.type_i_slack == Fraction(1, 12)
    assert fi.witness_u is not None and fi.witness_v is not None
    assert fi.witness_u + fi.witness_v <= Fraction(3, 4)

    hb = verify_thin_prime_sieve_z3("Heath_Brown_2001")
    assert hb.parity_broken is True
    assert hb.type_i_slack == Fraction(0, 1)
    assert hb.witness_u == Fraction(1, 3) and hb.witness_v == Fraction(1, 3)

    landau = verify_thin_prime_sieve_z3("Landau_n2_plus_1")
    assert landau.parity_broken is False
    assert len(landau.unsat_core_labels) > 0


def test_exact_asymptotic_constants() -> None:
    fi_lo, fi_hi = compute_fi_constant_iv(dps=50)
    assert fi_lo < fi_hi
    assert abs(fi_lo - 1.112835913) < 1e-6
    assert (fi_hi - fi_lo) < 1e-12

    hb = compute_hb_constant_estimate(prime_limit=10_000)
    assert 0.700 < hb["volume_factor"] < 0.702
    assert 1.20 < hb["singular_series"] < 1.40
    assert 0.85 < hb["kappa_HB"] < 1.00

    hlf = compute_hlf_constant_estimate(prime_limit=10_000)
    assert 1.35 < hlf < 1.40


def test_deterministic_empirical_counts_up_to_200k() -> None:
    # Spot check small X = 100 first:
    # n^2 + 1 <= 100 (n=1..9): 2, 5, 17, 37 -> 4 primes (n=1,2,4,6)
    small = count_thin_primes_empirical(limit_x=100)
    assert small["Landau_n2_plus_1"].exact_prime_count == 4

    # Full X = 200,000 comparison
    emp = count_thin_primes_empirical(limit_x=200_000)
    fi = emp["Friedlander_Iwaniec_1998"]
    hb = emp["Heath_Brown_2001"]
    ld = emp["Landau_n2_plus_1"]

    assert fi.exact_prime_count > hb.exact_prime_count > ld.exact_prime_count > 0
    # Empirical ratios track leading kappa*X^eta/log(X) (with expected 1 + 1/(eta*log X) li-offset)
    assert 0.85 <= fi.ratio_actual_to_asymp <= 1.25
    assert 0.85 <= hb.ratio_actual_to_asymp <= 1.25
    assert 0.85 <= ld.ratio_actual_to_asymp <= 1.35


def test_generate_phase17_thin_primes_report(tmp_path: Path) -> None:
    out_md = tmp_path / "thin_primes_fi_hb_report.md"
    summary = generate_phase17_thin_primes_report(output_path=out_md, limit_x=200_000)
    assert summary["z3_checks"]["all_verified"] is True
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "a^2 + b^4" in text
    assert "x^3 + 2y^3" in text
    assert "n^2 + 1" in text
    assert "UNSAT" in text
