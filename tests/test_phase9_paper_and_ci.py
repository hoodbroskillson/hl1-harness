"""Tests for Phase 9 Workstream 4: arXiv LaTeX Paper and GitHub Actions CI."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_PATH = REPO_ROOT / "paper" / "main.tex"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "verify.yml"


def _strip_latex_comments(tex: str) -> str:
    """Remove unescaped LaTeX % comments line-by-line."""
    cleaned_lines: list[str] = []
    for line in tex.splitlines():
        # Strip from the first unescaped '%'
        m = re.search(r"(?<!\\)%", line)
        cleaned_lines.append(line[: m.start()] if m else line)
    return "\n".join(cleaned_lines)


# ---------------------------------------------------------------------------
# 1. paper/main.tex checks
# ---------------------------------------------------------------------------


def test_paper_exists_and_has_balanced_environments() -> None:
    assert PAPER_PATH.is_file(), f"Missing LaTeX manuscript: {PAPER_PATH}"
    tex = PAPER_PATH.read_text(encoding="utf-8")
    assert "\\documentclass" in tex
    assert "\\begin{document}" in tex
    assert "\\end{document}" in tex

    cleaned = _strip_latex_comments(tex)
    tokens = re.findall(r"\\(begin|end)\{([^}]+)\}", cleaned)
    assert len(tokens) > 0, "Expected LaTeX environments in paper/main.tex"

    stack: list[str] = []
    for kind, env in tokens:
        if kind == "begin":
            stack.append(env)
        else:
            assert stack, f"Unmatched \\end{{{env}}} with empty environment stack"
            top = stack.pop()
            assert top == env, f"Mismatched environment: \\begin{{{top}}} closed by \\end{{{env}}}"
    assert not stack, f"Unclosed LaTeX environments: {stack}"


def test_paper_contains_certified_bounds_and_benchmarks() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")

    # Title & packages
    assert (
        "Computer-Verified Explicit Bounds for Multi-Prime Gaps via Layer-Cake "
        "Chernoff Inequalities and Sutherland Sieving"
    ) in tex
    for pkg in ("amsmath", "amssymb", "amsthm", "booktabs", "hyperref"):
        assert pkg in tex, f"Expected standard package {pkg} in paper/main.tex"

    # Key certified bounds & tuple sizes
    for token in (
        "168{,}828",
        "15{,}707",
        "22{,}609{,}392",
        "1{,}400{,}571",
        "1{,}784{,}395{,}719",
        "82{,}382{,}813",
    ):
        assert token in tex, f"Missing certified bound/k token {token!r} in paper/main.tex"

    # Literature benchmarks
    assert "398{,}130" in tex
    assert "396{,}506" in tex

    # Reproducibility URL and pytest commands
    assert "https://github.com/hoodbroskillson/hl1-harness" in tex
    assert "uv run pytest" in tex


def test_paper_contains_exact_rational_parameters_for_h2_h3_h4() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")

    # Exact rational parameters matching results/phase8/h2_pushed_certificate.md
    h2_params = [
        "85513491 / 625",
        "461026999 / 20000000",
        "4929875029 / 5000000000",
        "603394487 / 5000000000",
        "8.000021028468199",
    ]
    # Exact rational parameters matching results/phase8/h3_h4_certificates.md
    h3_params = [
        "343872901 / 20",
        "866016321 / 20000000",
        "499340327 / 500000000",
        "2579774141 / 100000000000",
        "7725711953 / 100000000",
        "12.00000315585268",
    ]
    h4_params = [
        "1342049591",
        "6091196537 / 100000000",
        "9993250747 / 10000000000",
        "374593067 / 20000000000",
        "218281557 / 2000000",
        "16.00010628259314",
    ]

    for param in h2_params + h3_params + h4_params:
        assert param in tex, f"Missing exact rational parameter / certified bound {param!r} in paper/main.tex"


def test_paper_contains_layer_cake_proof_structure() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")
    assert "\\begin{lemma}[Pointwise Layer-Cake Monotonicity]" in tex
    assert "\\begin{lemma}[Exact Closed-Form Convex-Secant and Midpoint-Tangent Enclosures]" in tex
    assert "\\begin{theorem}[Summation-by-Parts Layer-Cake Chernoff Lower Bound]" in tex
    assert "mpmath.iv" in tex
    assert "verify\\_admissible\\_large\\_k" in tex


# ---------------------------------------------------------------------------
# 2. .github/workflows/verify.yml checks
# ---------------------------------------------------------------------------


def _parse_workflow_yaml(text: str) -> dict:
    """Parse workflow YAML using PyYAML if available, else a minimal structural fallback."""
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        return parsed
    except ImportError:
        # Minimal validation that tabs are absent and top-level keys + jobs exist
        assert "\t" not in text, "YAML must not contain tab indentation"
        jobs: dict[str, dict] = {}
        in_jobs = False
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line.startswith("jobs:"):
                in_jobs = True
                continue
            if in_jobs and not line.startswith(" "):
                in_jobs = False
            if in_jobs and re.match(r"^  [a-zA-Z0-9_-]+:\s*$", line):
                job_name = line.strip().rstrip(":")
                jobs[job_name] = {}
        return {"jobs": jobs}


def test_github_workflow_exists_parses_and_defines_both_jobs() -> None:
    assert WORKFLOW_PATH.is_file(), f"Missing GitHub Actions workflow: {WORKFLOW_PATH}"
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "\t" not in raw, "YAML workflow should use spaces, not tabs"

    parsed = _parse_workflow_yaml(raw)
    assert "jobs" in parsed and isinstance(parsed["jobs"], dict)
    assert "python-verify" in parsed["jobs"], "Missing python-verify job in verify.yml"
    assert "lean4-verify" in parsed["jobs"], "Missing lean4-verify job in verify.yml"

    # Triggers
    assert "push:" in raw
    assert "main" in raw
    assert "pull_request:" in raw

    # Python job commands
    assert "3.12" in raw
    assert "uv sync --extra dev" in raw
    assert "uv run pytest -v" in raw

    # Lean 4 job commands
    assert "results/phase6/lean_tuples/*.lean" in raw
    assert "results/phase6/lean_gaps/*.lean" in raw
    assert "lean \"$f\"" in raw
    assert "uv run pytest tests/test_phase5_lean.py -v" in raw
