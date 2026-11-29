"""Tests for Phase 17 Track 31: Unified Sieve-Parity Obstruction Atlas."""

from __future__ import annotations

from pathlib import Path

from hl1_harness.sieve_parity_atlas import (
    PARITY_ATLAS_SPECS,
    Z3ParityBarrierChecker,
    build_sieve_parity_atlas,
    write_sieve_parity_atlas_report,
)


def test_z3_parity_barrier_minimal_unsat_cores_and_repairs() -> None:
    """Verify Z3 produces subset-minimal UNSAT cores for all 4 blocked problems and SAT for Chen/Maynard-Tao."""
    checker = Z3ParityBarrierChecker()

    blocked = ("Twin_Primes", "Binary_Goldbach", "Sophie_Germain", "Polignac_k_shift")
    escaped = ("Chen_P2", "Bounded_Gaps_H1_246")

    for key in blocked:
        res = checker.audit_problem(key)
        assert not res.satisfiable
        assert res.status == "PARITY_BLOCKED"
        assert "axiom_selberg_parity_barrier" in res.minimal_unsat_core
        assert "claim_positive_lower_bound" in res.minimal_unsat_core
        assert res.repaired_with_type_ii_sat is True

    for key in escaped:
        res = checker.audit_problem(key)
        assert res.satisfiable
        assert res.status == "PARITY_ESCAPED"
        assert res.minimal_unsat_core == []
        assert res.sat_witness is not None


def test_unified_three_engine_parity_atlas_consensus() -> None:
    """Verify all 6 classical problems achieve strict 3-engine consensus (Oracle + Z3 + Farkas)."""
    report = build_sieve_parity_atlas(oracle_max_n=25_000)

    assert set(report.entries.keys()) == set(PARITY_ATLAS_SPECS.keys())
    assert len(report.entries) == 6
    assert report.all_six_consensus is True

    # All 4 binary problems: parity-blind Oracle, Z3 UNSAT, exact rational Farkas dual net_hi < 0.
    for key in ("Twin_Primes", "Binary_Goldbach", "Sophie_Germain", "Polignac_k_shift"):
        e = report.entries[key]
        assert e.expected_status == "PARITY_BLOCKED"
        assert e.oracle_parity_blind is True
        assert e.oracle_blocks_problem is True
        assert not e.z3_audit.satisfiable
        assert e.farkas.dual_verified is True
        assert e.farkas.net_hi_float < 0.0
        assert e.all_three_engines_agree is True

    # Chen P_2: escapes parity via even-Omega target, Z3 SAT, exact rational Farkas primal/dual net_lo > 0.
    chen = report.entries["Chen_P2"]
    assert chen.expected_status == "PARITY_ESCAPED"
    assert chen.oracle_blocks_problem is False
    assert chen.z3_audit.satisfiable is True
    assert chen.farkas.primal_verified is True
    assert chen.farkas.dual_verified is True
    assert chen.farkas.net_lo_float > 0.5
    assert chen.all_three_engines_agree is True

    # Bounded Gaps H_1 <= 246: escapes parity via Maynard-Tao multi-tuple pigeonhole, Z3 SAT.
    bg = report.entries["Bounded_Gaps_H1_246"]
    assert bg.expected_status == "PARITY_ESCAPED"
    assert bg.oracle_blocks_problem is False
    assert bg.z3_audit.satisfiable is True
    assert bg.farkas.verdict == "PIGEONHOLE_M50_GT_4"
    assert bg.all_three_engines_agree is True

    # Companion BHP short-interval Type II Farkas certificate: net_lo > 0, primal+dual verified.
    bhp = report.companion_bhp_short_interval
    assert bhp.primal_verified is True
    assert bhp.dual_verified is True
    assert bhp.net_lo_float > 0.0


def test_atlas_markdown_report_and_serialization(tmp_path: Path) -> None:
    """Verify full Atlas serialization and publication-grade Markdown report generation."""
    out = tmp_path / "parity_atlas_test.md"
    report = write_sieve_parity_atlas_report(output_path=out, oracle_max_n=20_000)

    data = report.to_dict()
    assert data["all_six_consensus"] is True
    assert len(data["entries"]) == 6

    text = out.read_text(encoding="utf-8")
    for name in (
        "Twin Primes",
        "Binary Goldbach",
        "Sophie Germain",
        "Polignac k-shift",
        "Chen's Theorem",
        "Bounded Prime Gaps",
        "axiom_selberg_parity_barrier",
        "BHP_Short_Interval_0525",
    ):
        assert name in text
