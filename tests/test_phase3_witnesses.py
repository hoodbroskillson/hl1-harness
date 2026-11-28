"""Phase 3 tests for WitnessRecord, WitnessRegistry, and frontier dashboards."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.harness import ObstructionLedger
from hl1_harness.witness_registry import (
    WitnessRecord,
    WitnessRegistry,
    build_frontier_summary,
    render_frontier_html,
    render_frontier_markdown,
)


def test_witness_record_roundtrip_and_deterministic_id(tmp_path: Path) -> None:
    reg_a = WitnessRegistry(tmp_path / "a.jsonl")
    reg_b = WitnessRegistry(tmp_path / "b.jsonl")

    rec_a = reg_a.record(
        k=5,
        ansatz_type="polymath8b",
        M_k_exact=Fraction(215, 100),
        h_tuple=[0, 2, 6, 8, 12],
        singular_series=1.32032,
        regime="EH",
        basis_labels=["1", "e1", "e2"],
        coefficients_exact=["1", "-1/2", "1/5"],
        metadata={"degree": 2, "eps": "1/10"},
        timestamp="2026-01-01T00:00:00+00:00",
    )
    rec_b = reg_b.record(
        k=5,
        ansatz_type="polymath8b",
        M_k_exact="43/20",
        h_tuple=[0, 2, 6, 8, 12],
        singular_series=1.32032,
        regime="EH",
        basis_labels=["1", "e1", "e2"],
        coefficients_exact=["1", "-1/2", "1/5"],
        metadata={"eps": "1/10", "degree": 2},
        timestamp="2026-01-02T12:34:56+00:00",
    )

    assert len(rec_a.witness_id) == 16
    assert len(rec_a.sha256) == 64
    assert rec_a.witness_id == rec_a.sha256[:16]
    # Canonical payload is identical despite key order and timestamp differences.
    assert rec_a.sha256 == rec_b.sha256
    assert rec_a.witness_id == rec_b.witness_id

    assert rec_a.diameter == 12
    assert rec_a.beats_eh_threshold is True
    assert rec_a.beats_bv_threshold is False
    assert rec_a.M_k_float == pytest.approx(2.15)

    reconstructed = WitnessRecord.from_dict(rec_a.to_dict())
    assert reconstructed == rec_a
    assert WitnessRegistry.verify_integrity(reconstructed) is True


def test_threshold_boundaries_exact(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "thresholds.jsonl")

    at_eh = reg.record(k=3, ansatz_type="maynard_tao", M_k_exact=Fraction(2, 1))
    above_eh = reg.record(k=4, ansatz_type="maynard_tao", M_k_exact=Fraction(2001, 1000))
    at_bv = reg.record(k=50, ansatz_type="high_precision", M_k_exact=Fraction(4, 1))
    above_bv = reg.record(k=54, ansatz_type="high_precision", M_k_exact=Fraction(4001, 1000))

    assert at_eh.beats_eh_threshold is False
    assert at_eh.beats_bv_threshold is False

    assert above_eh.beats_eh_threshold is True
    assert above_eh.beats_bv_threshold is False

    assert at_bv.beats_eh_threshold is True
    assert at_bv.beats_bv_threshold is False

    assert above_bv.beats_eh_threshold is True
    assert above_bv.beats_bv_threshold is True


def test_registry_persistence_lookup_and_integrity_tamper_detection(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "witnesses.jsonl"
    reg = WitnessRegistry(path)

    # Empty state
    assert reg.load_all() == []
    assert reg.get("deadbeef") is None
    assert reg.best_for_k(5) is None
    assert reg.frontier() == []

    r1 = reg.record(
        k=3,
        ansatz_type="maynard_tao",
        M_k_exact="14/10",
        h_tuple=[0, 2, 6],
        basis_labels=["1", "e1"],
        coefficients_exact=["1", "-3/4"],
    )
    r2 = reg.record(
        k=3,
        ansatz_type="piecewise_radial",
        M_k_exact="16/10",
        h_tuple=[0, 4, 6],
        basis_labels=["r0", "r1"],
        coefficients_exact=["2/3", "1/3"],
    )

    loaded = reg.load_all()
    assert len(loaded) == 2
    assert reg.get(r1.witness_id) == r1
    assert reg.get(r2.sha256) == r2
    assert reg.best_for_k(3) == r2

    # Integrity checks fail on any tampered canonical field or digest.
    assert reg.verify_integrity(r1) is True
    assert reg.verify_integrity(replace(r1, M_k_float=9.99)) is False
    assert reg.verify_integrity(replace(r1, M_k_exact="99/10")) is False
    assert reg.verify_integrity(replace(r1, coefficients_exact=["1", "0"])) is False
    assert reg.verify_integrity(replace(r1, witness_id="0" * 16)) is False
    assert reg.verify_integrity(replace(r1, sha256="f" * 64)) is False


def test_frontier_aggregates_best_mk_narrowest_diameter_and_implied_gaps(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "frontier.jsonl")

    # k=50: beats BV (M_k > 4) with diameter 246
    w50_wide = reg.record(
        k=50,
        ansatz_type="maynard_tao",
        M_k_exact="41/10",
        h_tuple=[0, 260],
        diameter=260,
    )
    w50_narrow = reg.record(
        k=50,
        ansatz_type="high_precision",
        M_k_exact="405/100",
        h_tuple=[0, 246],
        diameter=246,
    )

    # k=5: beats EH only (2 < M_k <= 4)
    w5 = reg.record(
        k=5,
        ansatz_type="polymath8b",
        M_k_exact="21/10",
        h_tuple=[0, 2, 6, 8, 12],
    )

    # k=2: below EH (M_k <= 2)
    w2 = reg.record(
        k=2,
        ansatz_type="separable_product",
        M_k_exact="12/10",
        h_tuple=[0, 2],
    )

    rows = reg.frontier()
    assert [row["k"] for row in rows] == [2, 5, 50]

    row2, row5, row50 = rows
    assert row2["witness_id"] == w2.witness_id
    assert row2["diameter"] == 2
    assert row2["implied_gap_eh"] is None
    assert row2["implied_gap_bv"] is None

    assert row5["witness_id"] == w5.witness_id
    assert row5["diameter"] == 12
    assert row5["implied_gap_eh"] == 12
    assert row5["implied_gap_bv"] is None

    # Best M_k comes from w50_wide (4.1), narrowest diameter comes from w50_narrow (246).
    assert row50["witness_id"] == w50_wide.witness_id
    assert row50["M_k_float"] == pytest.approx(4.1)
    assert row50["diameter"] == 246
    assert row50["h_tuple"] == [0, 246]
    assert row50["implied_gap_bv"] == 246
    assert row50["implied_gap_eh"] == 246
    assert row50["witness_count"] == 2


def test_build_frontier_summary_and_renders(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    ledger = ObstructionLedger(tmp_path / "obstructions.jsonl")

    reg.record(k=3, ansatz_type="maynard_tao", M_k_exact="15/10", h_tuple=[0, 2, 6])
    reg.record(k=5, ansatz_type="polymath8b", M_k_exact="22/10", h_tuple=[0, 2, 6, 8, 12])
    reg.record(k=50, ansatz_type="high_precision", M_k_exact="42/10", h_tuple=[0, 246], diameter=246)

    ledger.record("claim_parity_1", "parity_barrier", "Upper/lower bound parity obstruction | details")
    ledger.record("claim_parity_2", "parity_barrier", "Liouville twist indistinguishable")
    ledger.record("claim_tuple_1", "inadmissible_tuple", "Covers all residues mod <2, 3>")

    summary = build_frontier_summary(reg, ledger)
    assert summary["total_witnesses"] == 3
    assert summary["verified_witnesses"] == 3
    assert summary["integrity_failures"] == []
    assert summary["best_overall_M_k"] == pytest.approx(4.2)
    assert summary["best_bv_gap"] == 246
    assert summary["best_eh_gap"] == 12
    assert summary["total_obstructions"] == 3
    assert summary["obstruction_counts"] == {"parity_barrier": 2, "inadmissible_tuple": 1}
    assert len(summary["recent_obstructions"]) == 3
    assert summary["recent_obstructions"][0]["claim_name"] == "claim_tuple_1"

    # Markdown report checks
    md = render_frontier_markdown(summary)
    assert "# HL1 Certified Frontier & Obstruction Report" in md
    assert "| k | Best M_k | Exact M_k | Ansatz | Diameter H(k) | BV Gap (M_k > 4) | EH Gap (M_k > 2) | Witness ID |" in md
    assert "`parity_barrier` | 2 |" in md
    assert "Upper/lower bound parity obstruction \\| details" in md

    # HTML dashboard checks
    html_path = tmp_path / "reports" / "dashboard.html"
    rendered_html = render_frontier_html(summary, output_path=html_path)
    assert html_path.exists()
    assert html_path.read_text(encoding="utf-8") == rendered_html
    assert "<!DOCTYPE html>" in rendered_html
    assert "<svg " in rendered_html
    assert "EH threshold (y = 2)" in rendered_html
    assert "BV threshold (y = 4)" in rendered_html
    assert "Obstruction Taxonomy" in rendered_html
    assert "&lt;2, 3&gt;" in rendered_html  # Properly HTML-escaped
    assert "high_precision" in rendered_html


def test_summary_detects_tampered_jsonl_and_handles_empty_state(tmp_path: Path) -> None:
    empty_reg = WitnessRegistry(tmp_path / "empty.jsonl")
    empty_summary = build_frontier_summary(empty_reg, None)
    assert empty_summary["total_witnesses"] == 0
    assert empty_summary["frontier"] == []
    assert empty_summary["total_obstructions"] == 0

    empty_md = render_frontier_markdown(empty_summary)
    assert "_No certified witnesses recorded yet._" in empty_md
    assert "_No obstructions recorded._" in empty_md

    empty_html = render_frontier_html(empty_summary)
    assert "No certified witnesses yet" in empty_html
    assert "No obstructions recorded" in empty_html

    # Tamper a persisted JSONL line and verify summary flags it.
    tampered_path = tmp_path / "tampered.jsonl"
    reg = WitnessRegistry(tampered_path)
    rec = reg.record(k=4, ansatz_type="maynard_tao", M_k_exact="19/10")

    raw = json.loads(tampered_path.read_text(encoding="utf-8").strip())
    raw["M_k_float"] = 5.0
    tampered_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    summary = build_frontier_summary(reg)
    assert summary["total_witnesses"] == 1
    assert summary["verified_witnesses"] == 0
    assert summary["integrity_failures"] == [rec.witness_id]
