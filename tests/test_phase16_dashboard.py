"""Tests for Phase 16B Track 19: Zero-External-CDN Interactive GitHub Pages Frontier Dashboard."""

from __future__ import annotations

from pathlib import Path
import re

from hl1_harness.frontier_dashboard import (
    CLASSICAL_BV_LADDER,
    EH_MULTI_PRIME_LADDER,
    THETA_H2_FRONTIER,
    VERIFICATION_TIERS,
    build_dashboard_html,
    write_frontier_dashboard,
)


def test_dashboard_html_zero_external_cdn_and_structure() -> None:
    """Verify generated HTML is valid, dark-mode, inline-SVG, and has ZERO external CDN links."""
    html_text = build_dashboard_html()

    assert html_text.startswith("<!DOCTYPE html>")
    assert '<html lang="en">' in html_text
    assert "</html>" in html_text

    # Strict zero-external-CDN check: no external http(s) scripts, stylesheets, fonts, or images.
    assert not re.search(r"https?://", html_text, flags=re.IGNORECASE)
    assert "<script src=" not in html_text
    assert '<link rel="stylesheet"' not in html_text

    # All 3 inline SVG charts present (Classical BV Ladder, theta->H_2 Frontier, Guth-Maynard ZD).
    assert html_text.count("<svg ") == 3
    assert html_text.count("</svg>") == 3
    assert 'id="zd-svg"' in html_text
    assert 'id="zd-huxley"' in html_text
    assert 'id="zd-gm"' in html_text
    assert 'id="zd-modern"' in html_text
    assert 'id="zd-dh"' in html_text


def test_dashboard_contains_all_four_certified_panels_and_exact_numbers() -> None:
    """Verify all headline numbers across all 4 panels appear accurately in the dashboard."""
    html_text = build_dashboard_html()

    # Panel 1: Classical-BV Multi-Prime Gap Ladder (H_2..H_6 vs Polymath8b).
    for token in (
        "30,596",
        "30,606",
        "30,634",
        "2,623,238",
        "202,117,076",
        "13,792,200,895",
        "912,763,750,397",
        "398,130",
        "24,797,814",
        "1,431,556,072",
        "80,550,202,480",
    ):
        assert token in html_text

    # Panel 2: Conditional theta -> H_2 Frontier & EH Multi-Prime Push.
    for token in ("0.5467", "0.5714", "9,960", "270", "3,210", "31,890", "297,280"):
        assert token in html_text

    # Panel 3: Live ANTEDB+ Guth-Maynard Zero-Density Piecewise Envelope.
    for token in ("30/13", "12/5", "7/10", "3/4", "17/30"):
        assert token in html_text

    # Panel 4: 4-Tier Verification-Trust Matrix.
    for token in ("FLINT/Arb", "mpmath.iv", "Z3", "Farkas", "Core Lean 4", "cold_start_referee.py"):
        assert token in html_text
    assert len(VERIFICATION_TIERS) == 4
    assert len(CLASSICAL_BV_LADDER) == 5
    assert len(EH_MULTI_PRIME_LADDER) == 4
    assert len(THETA_H2_FRONTIER) >= 5


def test_docs_index_html_artifact_matches_generator(tmp_path: Path) -> None:
    """Verify write_frontier_dashboard works and docs/index.html exists and matches generator."""
    tmp_out = write_frontier_dashboard(tmp_path / "index.html")
    assert tmp_out.exists()
    generated = tmp_out.read_text(encoding="utf-8")

    repo_docs = Path(__file__).resolve().parents[1] / "docs" / "index.html"
    assert repo_docs.exists()
    assert repo_docs.read_text(encoding="utf-8") == generated
