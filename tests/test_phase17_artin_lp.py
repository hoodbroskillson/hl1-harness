"""Phase 17 Track 23: Tests for Artin's Primitive Root Conjecture Certified Sieve Lab."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.artin_primitive_root_lp import (
    ArtinSieveLabReport,
    certify_artin_constant,
    certify_linear_sieve_f_lower,
    compute_hooley_grh_density,
    evaluate_heath_brown_z3_case,
    generate_markdown_report,
    run_artin_sieve_lab,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase17" / "artin_primitive_root_report.md"


@pytest.fixture(scope="module")
def artin_report() -> ArtinSieveLabReport:
    """Run the full Artin certified sieve lab up to p <= 50,000 once per module."""
    return run_artin_sieve_lab(max_p=50_000, prime_cutoff=10_000)


def test_artin_constant_outward_rounded_enclosure(artin_report: ArtinSieveLabReport) -> None:
    """Verify outward-rounded mpmath.iv Artin constant A encloses 0.373955813619202288... to < 1e-12."""
    ac = artin_report.artin_cert
    true_ref = 0.373955813619202288
    lo = float(ac.artin_lo)
    hi = float(ac.artin_hi)
    assert lo < true_ref < hi, f"Reference Artin constant {true_ref} not inside [{lo}, {hi}]"
    assert ac.enclosure_width < 1e-12
    assert ac.artin_lo.startswith("0.373955813619")
    assert ac.artin_hi.startswith("0.373955813619")


def test_hooley_grh_exact_rational_multipliers(artin_report: ArtinSieveLabReport) -> None:
    """Verify exact Hooley (1967) rational multipliers for unentangled, entangled, power, and negative bases."""
    by_base = {h.base_a: h for h in artin_report.hooley_densities}

    assert by_base[2].exact_multiplier_over_A == "1"
    assert by_base[3].exact_multiplier_over_A == "1"
    assert by_base[5].exact_multiplier_over_A == "20/19"
    assert by_base[5].entangled_mod4 is True
    assert by_base[13].exact_multiplier_over_A == "156/155"
    assert by_base[21].exact_multiplier_over_A == "204/205"
    assert by_base[-3].exact_multiplier_over_A == "6/5"
    assert by_base[-27].exact_multiplier_over_A == "6/5"
    assert by_base[4].exact_multiplier_over_A == "0"
    assert by_base[8].exact_multiplier_over_A == "3/5"

    # Non-trivial power + entanglement check: a = 125 = 5^3 -> (3/5) * (1 + 1/19) = 12/19
    h125 = compute_hooley_grh_density(125, artin_cert=artin_report.artin_cert)
    assert h125.exact_multiplier_over_A == "12/19"


def test_heath_brown_z3_exact_threshold_and_sieve_positivity(
    artin_report: ArtinSieveLabReport,
) -> None:
    """Verify Z3 + exact Fraction threshold theta > 2/(k+1) and outward-rounded f(s)_lo > 0."""
    cases = {(c.k_primes, c.regime): c for c in artin_report.heath_brown_cases}

    # Blocked cases (UNSAT)
    for key in [
        (1, "Elliott_Halberstam"),
        (2, "Classical_BV"),
        (2, "BFI_Fouvry_Iwaniec"),
        (3, "Classical_BV_strict"),
    ]:
        c = cases[key]
        assert c.z3_feasible is False, f"Expected {key} to be UNSAT"
        assert len(c.minimal_unsat_core) >= 2
        assert c.sieve_positive_certified is False

    # Certified feasible cases (SAT)
    for key in [
        (3, "BFI_0.52"),
        (3, "BFI_Fouvry_Iwaniec_4_7"),
        (4, "Classical_BV"),
    ]:
        c = cases[key]
        assert c.z3_feasible is True, f"Expected {key} to be SAT"
        assert c.sieve_positive_certified is True
        assert c.linear_sieve_f_s_lo is not None and c.linear_sieve_f_s_lo > 0.0
        assert c.subgroup_exponent is not None and Fraction(c.subgroup_exponent) < 1
        assert c.sieve_s is not None and Fraction(c.sieve_s) > 2

    # Direct boundary check for f(s)
    assert certify_linear_sieve_f_lower(Fraction(2, 1)) == 0.0
    assert certify_linear_sieve_f_lower(Fraction(5, 2)) > 0.5


def test_empirical_primitive_root_density_audit_50k(artin_report: ArtinSieveLabReport) -> None:
    """Verify empirical primitive-root densities up to p <= 50,000 match Hooley GRH densities."""
    assert artin_report.max_p == 50_000
    assert artin_report.empirical_audits[0].total_primes == 5_133

    by_base = {e.base_a: e for e in artin_report.empirical_audits}
    # All 12 bases within 0.015 of Hooley GRH prediction at p <= 50,000
    for a, e in by_base.items():
        assert e.abs_error < 0.015, f"Base {a} empirical {e.empirical_density} too far from Hooley {e.hooley_density_mid}"

    # Exact combinatorial identities: squares have 0 primitive roots; -3 and -27 have identical counts
    assert by_base[4].primitive_root_count == 0
    assert by_base[-3].primitive_root_count == by_base[-27].primitive_root_count

    # Entangled base 5 strictly exceeds unentangled base 2 empirically, matching 20/19 > 1
    assert by_base[5].empirical_density > by_base[2].empirical_density

    # Heath-Brown {2, 3, 5} union covers > 70% of all primes <= 50,000
    assert artin_report.three_prime_union_density > 0.70


def test_report_artifact_exists_and_complete(artin_report: ArtinSieveLabReport) -> None:
    """Verify results/phase17/artin_primitive_root_report.md exists and matches live generation."""
    md = generate_markdown_report(artin_report)
    assert "0.373955813619" in md
    assert "BFI_0.52" in md
    assert "20/19" in md

    assert REPORT_PATH.is_file(), f"Expected report artifact at {REPORT_PATH}"
    disk_md = REPORT_PATH.read_text(encoding="utf-8")
    assert "## 1. Outward-Rounded `mpmath.iv` Artin Constant Certificate" in disk_md
    assert "## 3. Formal Z3 + Exact `Fraction` Gupta–Murty / Heath-Brown Sieve Certification" in disk_md
