"""Tests for Phase 9/12 arXiv LaTeX Paper and GitHub Actions CI."""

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

    # Standard LaTeX packages
    for pkg in ("amsmath", "amssymb", "amsthm", "booktabs", "hyperref"):
        assert pkg in tex, f"Expected standard package {pkg} in paper/main.tex"

    # Flagship classical-BV bound, barrier, and Phase 9 certified multi-prime records
    for token in (
        "30{,}634",
        "3{,}409",
        "8.0000705745",
        "9/2048",
        "20{,}232",
        "2{,}973",
        "19{,}844",
        "142{,}464",
        "13{,}451",
        "8.0000127853",
        "14{,}471{,}560",
        "921{,}594",
        "12.000050",
        "1{,}114{,}898{,}332",
        "52{,}609{,}988",
        "16.000030",
        "75{,}546{,}722{,}243",
        "2{,}975{,}397{,}587",
        "20.000023",
    ):
        assert token in tex, f"Missing certified bound/k token {token!r} in paper/main.tex"

    # Conditional Elliott-Halberstam frontier
    for eh_token in ("1{,}452", "17{,}146", "168{,}828", "1{,}645{,}652"):
        assert eh_token in tex, f"Missing EH frontier token {eh_token!r} in paper/main.tex"

    # Literature benchmarks & Shevtsova constant
    assert "398{,}130" in tex
    assert "396{,}506" in tex
    assert "0.4748" in tex

    # Reproducibility URL and commands
    assert "https://github.com/hoodbroskillson/hl1-harness" in tex
    assert "uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py" in tex
    assert "uv run pytest" in tex


def test_paper_contains_exact_parameters_for_h2_h3_h4_h5() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")

    # Phase 9 certified H_2 (k=13,451) parameters
    h2_params = [
        "125956.1651",
        "21.53631676",
        "0.972824811",
        "0.1017380149",
        "8.0000127853",
    ]
    # Phase 9 certified H_3 (k=921,594) parameters
    h3_params = [
        "293473536 / 25",
        "3536916927 / 10^8",
        "497277751 / 5 \\cdot 10^8",
        "8048260807 / 10^{11}",
        "12.0000501586",
    ]
    # Phase 9 certified H_4 (k=52,609,988) parameters
    h4_params = [
        "4364192424 / 5",
        "4858379473 / 10^8",
        "9976381237 / 10^{10}",
        "36797509 / 625000000",
        "16.0000305881",
    ]
    # Phase 9 certified H_5 (k=2,975,397,587) parameters
    h5_params = [
        "61090642050",
        "802308531 / 12500000",
        "4992844097 / 5 \\cdot 10^9",
        "145771049 / 3125000000",
        "20.0000239742",
    ]

    for param in h2_params + h3_params + h4_params + h5_params:
        assert param in tex, f"Missing certified parameter / bound {param!r} in paper/main.tex"


def test_paper_contains_layer_cake_proof_structure() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")
    assert "\\begin{lemma}[Pointwise Layer-Cake Monotonicity]" in tex
    assert "\\begin{lemma}[Exact Closed-Form Convex-Secant and Midpoint-Tangent Enclosures]" in tex
    assert "\\begin{theorem}[Summation-by-Parts Layer-Cake Chernoff Lower Bound]" in tex
    assert "\\begin{theorem}[Denominator-Tightened and Tilted Berry--Esseen Enclosures]" in tex
    assert "mpmath.iv" in tex
    assert "verify\\_admissible\\_large\\_k" in tex

    # Formal verification & infrastructure coverage
    for infra_token in (
        "summation\\_by\\_parts\\_eq",
        "sbp\\_nonneg",
        "diffSum\\_nonneg",
        "HiGHS",
        "Selberg parity barrier",
    ):
        assert infra_token in tex, f"Missing infrastructure token {infra_token!r} in paper/main.tex"


def test_paper_contains_phase12_and_phase13_sync() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")

    # Phase 12/13 2D enlarged-simplex multi-prime records & Sutherland-tightened H_3
    for token in (
        "2{,}652{,}034",
        "2{,}794{,}858",
        "198{,}500",
        "12.000992",
        "218{,}198{,}956",
        "11{,}150{,}000",
        "16.001460",
        "14{,}732{,}257{,}215",
        "620{,}000{,}000",
        "20.001219",
        "24{,}797{,}814",
        "1/1024",
        "1/2048",
        "1/4096",
        "2{,}652{,}500",
        "-1{,}201{,}250",
        "15{,}000",
    ):
        assert token in tex, f"Missing Phase 12/13 record token {token!r} in paper/main.tex"

    # Phase 12 exact interval + rational-dual 4D Harman LP and Core Lean 4 certificates
    for cert_token in (
        "admissible\\_k3409\\_d30634.lean",
        "lp\\_dual\\_certificate.lean",
        "certified\\_harman\\_lp.py",
        "arb\\_enlarged\\_simplex.py",
        "h3\\_sutherland\\_tighten.py",
        "0.525",
        "P_2",
        "net\\_hi",
        "0.46700",
        "0.20806",
        "-4.77147",
    ):
        assert cert_token in tex, f"Missing Phase 12/13 certifier token {cert_token!r} in paper/main.tex"


def test_paper_contains_phase15_to_17_v2_sync() -> None:
    tex = PAPER_PATH.read_text(encoding="utf-8")

    # Phase 15-17 classical-BV multi-prime gap records (H_2 .. H_6)
    for token in (
        "30{,}582",
        "3{,}404",
        "30{,}596",
        "3{,}407",
        "30{,}634",
        "2{,}623{,}238",
        "196{,}500",
        "202{,}117{,}076",
        "13{,}792{,}200{,}895",
        "912{,}763{,}750{,}397",
    ):
        assert token in tex, f"Missing Phase 15-17 classical-BV record token {token!r} in paper/main.tex"

    # Formal barriers, conditional frontiers, and smooth-moduli Dickman obstruction
    for barrier_token in (
        "20{,}232",
        "1{,}498",
        "0.546689",
        "9{,}960",
        "0.5714",
        "270",
        "3{,}198",
        "31{,}890",
        "297{,}160",
        "0.01340",
    ):
        assert barrier_token in tex, f"Missing barrier/frontier token {barrier_token!r} in paper/main.tex"

    # Guth-Maynard, 5D/6D octree, Chen/Wu switching, Lean 4 count, cold-start referee, bundle_v2
    for infra_token in (
        "30/13",
        "17/30",
        "2/15",
        "5/39",
        "0.7438",
        "octree\\_colgen\\_5d.py",
        "harman\\_6d\\_adaptive.py",
        "bhp\\_exact\\_octree\\_lp.py",
        "41",
        "cold\\_start\\_referee.py",
        "results/bundle\\_v2/",
        "GuthMaynard2024",
    ):
        assert infra_token in tex, f"Missing Phase 15-17 infrastructure token {infra_token!r} in paper/main.tex"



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
