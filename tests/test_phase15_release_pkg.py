"""Phase 15 Track E3: Publication & v1.0.0 Release Package Verification Tests.

Validates:
1. CITATION.cff YAML syntax and CFF 1.2.0 schema compliance.
2. ARCHITECTURE.md completeness: all 6 mathematical layers and every .py module
   in src/hl1_harness/ is indexed.
3. RELEASE_v1.0.0.md release notes, reproducibility matrix, and LaTeX CI snippet.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "hl1_harness"
CITATION_PATH = REPO_ROOT / "CITATION.cff"
ARCHITECTURE_PATH = REPO_ROOT / "ARCHITECTURE.md"
RELEASE_PATH = REPO_ROOT / "RELEASE_v1.0.0.md"


def _parse_yaml_strict(text: str) -> dict[str, object]:
    """Parse CITATION.cff YAML strictly (uses PyYAML if available, else stdlib subset parser)."""
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        assert isinstance(data, dict), "Top-level CITATION.cff document must be a YAML mapping."
        return data
    except ImportError:
        pass

    # Pure-stdlib strict YAML subset parser for CFF 1.2.0 verification when PyYAML is absent.
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        assert "\t" not in line, f"Tab character not allowed in YAML at line {lineno}."

    def strip_quotes(val: str) -> str:
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            return val[1:-1]
        return val

    def parse_block(idx: int, min_indent: int) -> tuple[object, int]:
        # Skip blank / comment lines
        while idx < len(lines) and (not lines[idx].strip() or lines[idx].lstrip().startswith("#")):
            idx += 1
        if idx >= len(lines):
            return {}, idx

        first_indent = len(lines[idx]) - len(lines[idx].lstrip(" "))
        if first_indent < min_indent:
            return {}, idx

        is_list = lines[idx].lstrip(" ").startswith("- ") or lines[idx].lstrip(" ") == "-"
        if is_list:
            items: list[object] = []
            while idx < len(lines):
                raw = lines[idx]
                if not raw.strip() or raw.lstrip().startswith("#"):
                    idx += 1
                    continue
                indent = len(raw) - len(raw.lstrip(" "))
                if indent < first_indent:
                    break
                assert indent == first_indent, f"Inconsistent list indent at line {idx + 1}: {raw!r}"
                stripped = raw[indent:]
                if not stripped.startswith("-"):
                    break
                rest = stripped[1:].strip()
                if not rest:
                    idx += 1
                    sub, idx = parse_block(idx, first_indent + 1)
                    items.append(sub)
                elif ":" in rest and not rest.startswith(('"', "'")):
                    # Inline mapping start inside list item: `- key: value`
                    k, _, v = rest.partition(":")
                    k = k.strip()
                    v = v.strip()
                    item_dict: dict[str, object] = {}
                    idx += 1
                    if v == "":
                        sub, idx = parse_block(idx, first_indent + 2)
                        item_dict[k] = sub
                    else:
                        item_dict[k] = strip_quotes(v)
                    # Collect remaining keys at indent >= first_indent + 2
                    while idx < len(lines):
                        nxt = lines[idx]
                        if not nxt.strip() or nxt.lstrip().startswith("#"):
                            idx += 1
                            continue
                        n_indent = len(nxt) - len(nxt.lstrip(" "))
                        if n_indent <= first_indent:
                            break
                        n_stripped = nxt[n_indent:]
                        assert ":" in n_stripped, f"Expected mapping key at line {idx + 1}: {nxt!r}"
                        nk, _, nv = n_stripped.partition(":")
                        nk = nk.strip()
                        nv = nv.strip()
                        idx += 1
                        if nv == "":
                            sub, idx = parse_block(idx, n_indent + 1)
                            item_dict[nk] = sub
                        else:
                            item_dict[nk] = strip_quotes(nv)
                    items.append(item_dict)
                else:
                    items.append(strip_quotes(rest))
                    idx += 1
            return items, idx

        mapping: dict[str, object] = {}
        while idx < len(lines):
            raw = lines[idx]
            if not raw.strip() or raw.lstrip().startswith("#"):
                idx += 1
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if indent < first_indent:
                break
            assert indent == first_indent, f"Inconsistent mapping indent at line {idx + 1}: {raw!r}"
            stripped = raw[indent:]
            assert ":" in stripped, f"Expected key: value at line {idx + 1}: {raw!r}"
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip()
            assert key not in mapping, f"Duplicate YAML key {key!r} at line {idx + 1}."
            idx += 1
            if val in (">-", ">", "|-", "|"):
                folded: list[str] = []
                while idx < len(lines):
                    nxt = lines[idx]
                    if not nxt.strip():
                        folded.append("")
                        idx += 1
                        continue
                    n_indent = len(nxt) - len(nxt.lstrip(" "))
                    if n_indent <= first_indent:
                        break
                    folded.append(nxt.strip())
                    idx += 1
                mapping[key] = " ".join(part for part in folded if part)
            elif val == "":
                sub, idx = parse_block(idx, first_indent + 1)
                mapping[key] = sub
            else:
                mapping[key] = strip_quotes(val)
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    assert isinstance(parsed, dict), "Top-level CITATION.cff document must be a YAML mapping."
    return parsed


class TestCitationCFF:
    """Validate CITATION.cff against CFF 1.2.0 metadata requirements."""

    def test_citation_file_exists_and_parses(self) -> None:
        assert CITATION_PATH.is_file(), "CITATION.cff must exist at repository root."
        data = _parse_yaml_strict(CITATION_PATH.read_text(encoding="utf-8"))
        assert data.get("cff-version") == "1.2.0"

    def test_citation_required_cff120_fields(self) -> None:
        data = _parse_yaml_strict(CITATION_PATH.read_text(encoding="utf-8"))

        # Required CFF 1.2.0 fields: cff-version, message, title, authors
        for field in ("cff-version", "message", "title", "authors"):
            assert field in data, f"Missing required CFF 1.2.0 field: {field}"

        assert isinstance(data["title"], str) and len(data["title"]) >= 10
        assert isinstance(data["message"], str) and len(data["message"]) >= 10
        assert data.get("type") == "software"

        # Version & ISO-8601 release date
        version = str(data.get("version", ""))
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"Invalid semver version: {version!r}"
        date_released = str(data.get("date-released", ""))
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_released), (
            f"Invalid ISO-8601 date-released: {date_released!r}"
        )

        # License and repository URL
        assert data.get("license") == "MIT"
        repo_url = str(data.get("repository-code", ""))
        assert repo_url.startswith("https://github.com/"), f"Unexpected repository-code: {repo_url!r}"

    def test_citation_authors_keywords_and_preferred_citation(self) -> None:
        data = _parse_yaml_strict(CITATION_PATH.read_text(encoding="utf-8"))

        authors = data["authors"]
        assert isinstance(authors, list) and len(authors) >= 1
        for author in authors:
            assert isinstance(author, dict)
            has_entity = bool(author.get("name"))
            has_person = bool(author.get("family-names"))
            assert has_entity or has_person, f"Invalid CFF author entry: {author!r}"

        keywords = data.get("keywords")
        assert isinstance(keywords, list) and len(keywords) >= 5

        pref = data.get("preferred-citation")
        assert isinstance(pref, dict), "preferred-citation mapping must be present."
        assert pref.get("type") in ("article", "unpublished", "report", "software")
        assert isinstance(pref.get("title"), str) and len(pref["title"]) >= 10
        assert isinstance(pref.get("authors"), list) and len(pref["authors"]) >= 1

        refs = data.get("references")
        assert isinstance(refs, list) and len(refs) >= 3


class TestArchitectureIndex:
    """Validate ARCHITECTURE.md layer structure and 100% src/hl1_harness/*.py indexing."""

    def test_architecture_exists_and_has_all_six_layers(self) -> None:
        assert ARCHITECTURE_PATH.is_file(), "ARCHITECTURE.md must exist at repository root."
        text = ARCHITECTURE_PATH.read_text(encoding="utf-8")

        required_layer_patterns = [
            r"Layer 1:.*Sieve.*Arb",
            r"Layer 2:.*Harman.*LP",
            r"Layer 3:.*Zero-Density.*Exponent Pairs",
            r"Layer 4:.*Z3.*Adversarial",
            r"Layer 5:.*Core Lean 4",
            r"Layer 6:.*CLI",
        ]
        for pattern in required_layer_patterns:
            assert re.search(pattern, text), f"Missing required layer header matching: {pattern}"

    def test_every_src_module_is_indexed_in_architecture(self) -> None:
        assert ARCHITECTURE_PATH.is_file(), "ARCHITECTURE.md must exist at repository root."
        text = ARCHITECTURE_PATH.read_text(encoding="utf-8")

        py_modules = sorted(p.name for p in SRC_DIR.glob("*.py"))
        assert len(py_modules) >= 60, f"Expected >= 60 modules in src/hl1_harness/, found {len(py_modules)}"

        missing = [mod for mod in py_modules if f"`{mod}`" not in text]
        assert not missing, (
            f"The following src/hl1_harness/ modules are not indexed in ARCHITECTURE.md: {missing}"
        )


class TestReleaseNotes:
    """Validate RELEASE_v1.0.0.md release notes, reproducibility matrix, and LaTeX CI snippet."""

    def test_release_notes_and_reproducibility_matrix(self) -> None:
        assert RELEASE_PATH.is_file(), "RELEASE_v1.0.0.md must exist at repository root."
        text = RELEASE_PATH.read_text(encoding="utf-8")

        # Version & key verified milestones
        assert "v1.0.0" in text
        for milestone in ("30{,}634", "30{,}628", "2{,}652{,}034", "30/13", "17/30"):
            assert milestone in text, f"Missing headline result {milestone!r} in RELEASE_v1.0.0.md"

        # Reproducibility matrix with runnable commands
        assert "## Reproducibility Matrix" in text
        assert "results/classical-bv-30634/certificate.py" in text
        assert "uv run pytest" in text
        assert "CITATION.cff" in text
        assert "ARCHITECTURE.md" in text

    def test_latex_ci_build_snippet_present(self) -> None:
        text = RELEASE_PATH.read_text(encoding="utf-8")
        assert "```yaml" in text, "RELEASE_v1.0.0.md must include a YAML CI snippet for LaTeX build."
        assert "paper/main.tex" in text
        assert "latex-action" in text or "pdflatex" in text or "latexmk" in text
        assert "upload-artifact" in text
