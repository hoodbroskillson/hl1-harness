"""Tests for Phase 17 Track 30: Carmichael Numbers (AGP 1994, Harman 2005/2008, Lichtman 2022)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.carmichael_agp_lab import (
    CARMICHAEL_MILESTONES,
    CarmichaelMilestone,
    construct_agp_carmichael_witnesses,
    enumerate_carmichael_numbers,
    friedlander_smooth_E_iv,
    run_carmichael_agp_study,
    verify_agp_z3_suite,
    verify_fermat_pseudoprime,
    verify_korselt_criterion,
)


def test_exact_agp_harman_lichtman_milestones() -> None:
    """Verify exact rational & outward-rounded interval identities for all 7 Carmichael milestones."""
    e_lo, e_hi = friedlander_smooth_E_iv()
    assert Fraction(6967, 10000) < e_lo <= e_hi < Fraction(6968, 10000)

    agp = CARMICHAEL_MILESTONES["AGP_1994"]
    h05 = CARMICHAEL_MILESTONES["Harman_2005"]
    h08 = CARMICHAEL_MILESTONES["Harman_2008"]
    lic = CARMICHAEL_MILESTONES["Lichtman_2022"]
    bv = CARMICHAEL_MILESTONES["Conditional_BV_FullSmooth"]
    eh_u = CARMICHAEL_MILESTONES["Conditional_EH_UncondSmooth"]
    eh_g = CARMICHAEL_MILESTONES["Conditional_EH_Granville"]

    # Exact milestone inequalities
    assert agp.beta_lo > Fraction(2, 7)
    assert agp.exceeds_one_third is False
    assert h05.beta_lo == Fraction(415301, 1250000)
    assert h05.beta_lo > Fraction(33224, 100000)
    assert h05.exceeds_one_third is False

    # Harman (2008) first unconditional crossing of 1/3
    assert h08.beta_lo == Fraction(260443, 781250)
    assert h08.beta_lo > Fraction(1, 3)
    assert h08.beta_lo > Fraction(333367, 1000000)
    assert h08.exceeds_one_third is True

    # Lichtman (2022)
    assert lic.beta_lo == Fraction(6778557, 20000000)
    assert lic.beta_lo > Fraction(3389, 10000)
    assert lic.exceeds_one_third is True

    # Conditional ceilings
    assert bv.beta_lo == Fraction(1, 2)
    assert eh_u.beta_lo == Fraction(7039, 10000)
    assert eh_g.beta_lo == Fraction(1, 1)

    # Strict monotone ordering along the full cascade
    assert (
        agp.beta_lo
        < h05.beta_lo
        < Fraction(1, 3)
        < h08.beta_lo
        < lic.beta_lo
        < bv.beta_lo
        < eh_u.beta_lo
        < eh_g.beta_lo
    )

    # Unconditional vs conditional provenance flags
    assert all(not m.conditional for m in (agp, h05, h08, lic))
    assert all(m.conditional for m in (bv, eh_u, eh_g))


def test_z3_formal_verification_and_unsat_barriers() -> None:
    """Verify all Z3 proofs: milestone inequalities, monotonicity, parametric bridge, UNSAT barriers."""
    audit = verify_agp_z3_suite()
    assert audit.all_passed is True
    assert all(audit.milestone_verified.values())
    assert audit.universal_monotonicity_proved is True
    assert audit.parametric_bridge_proved is True
    assert audit.bv_uncond_smooth_blocks_half_unsat is True
    assert audit.ceiling_above_one_unsat is True


def test_live_agp_subset_product_constructor() -> None:
    """Verify live AGP subset-product construction from L=720 yields genuine Carmichael numbers."""
    witness = construct_agp_carmichael_witnesses(modulus_L=720, max_subset_size=4, max_witnesses=12)
    assert len(witness.candidate_primes) >= 10
    assert len(witness.constructed) >= 6
    for rec in witness.constructed:
        assert rec.korselt_verified is True
        assert rec.fermat_verified is True
        assert (rec.n - 1) % rec.carmichael_lambda == 0
        assert len(rec.factors) >= 3
        # Every constructed Carmichael from L=720 must satisfy N == 1 (mod 720)
        assert rec.n % 720 == 1
    # Taxicab 1729 = 7 * 13 * 19 is NOT 1 mod 720 (1729 mod 720 = 289),
    # whereas 2821 = 7 * 13 * 31? 2821 mod 720 = 661; all hits satisfy Korselt & N == 1 (mod 720).


def test_deterministic_korselt_audit_up_to_1e6() -> None:
    """Deterministically verify all 43 Carmichael numbers <= 10^6 (OEIS A055553)."""
    study = run_carmichael_agp_study(limit=1_000_000)

    # Exact OEIS A055553 counts
    assert study.counts_by_decade == {
        10**3: 1,
        10**4: 7,
        10**5: 16,
        10**6: 43,
    }
    assert len(study.carmichael_1e6) == 43
    assert study.all_korselt_verified is True
    assert study.all_fermat_verified is True

    # Spot-check famous Carmichael numbers
    by_n = {r.n: r for r in study.carmichael_1e6}
    assert 561 in by_n and by_n[561].factors == (3, 11, 17)
    assert 1729 in by_n and by_n[1729].factors == (7, 13, 19)
    assert 41041 in by_n and by_n[41041].factors == (7, 11, 13, 41)
    assert study.carmichael_1e6[-1].n == 997633

    # Non-Carmichael numbers must fail Korselt's criterion
    ok_341, _ = verify_korselt_criterion(341, (11, 31))
    assert ok_341 is False  # only 2 prime factors (Poulet number, not Carmichael)
    assert verify_fermat_pseudoprime(341, bases=(2, 3)) is False
    ok_sq, _ = verify_korselt_criterion(9, (3, 3))
    assert ok_sq is False

    # Serialization & report rendering sanity checks
    payload = study.to_dict()
    assert payload["total_le_1e6"] == 43
    assert payload["z3_audit"]["all_passed"] is True
    md = study.render_markdown()
    assert "AGP_1994" in md
    assert "Harman_2008" in md
    assert "Lichtman_2022" in md
    assert "0.333367" in md
    assert "43" in md


def test_validation_guards_and_report_artifact() -> None:
    """Verify domain guards and presence of the generated Phase 17 report artifact."""
    with pytest.raises(ValueError, match="B enclosure"):
        CarmichaelMilestone(
            name="bad_b",
            label="Bad",
            year=2026,
            citation="test",
            b_lo=Fraction(2, 1),
            b_hi=Fraction(2, 1),
            e_lo=Fraction(1, 2),
            e_hi=Fraction(1, 2),
            published_beta=Fraction(1, 2),
        )

    with pytest.raises(ValueError, match="limit"):
        enumerate_carmichael_numbers(limit=0)

    report_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "phase17"
        / "carmichael_agp_report.md"
    )
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Phase 17 Track 30" in content
    assert "Harman_2008" in content
    assert "Lichtman_2022" in content
    assert "997,633" in content
