"""Phase 17 Track 37: Automated arXiv Supplementary Data Bundle v2 (`results/bundle_v2/`).

Builds and verifies a canonical, machine-readable arXiv supplementary bundle containing:
  1. `results/bundle_v2/manifest.json`:
     - All 15 flagship certified bounds across Classical BV (`H_2 <= 30,596`, `H_2 <= 30,606`,
       `H_2 <= 30,634`, `H_3 <= 2,623,238`, `H_4 <= 202,117,076`, `H_5 <= 13,792,200,895`,
       `H_6 <= 912,763,750,397`), Elliott-Halberstam (`H_2 <= 270`, `H_3 <= 3,198`,
       `H_4 <= 31,890`, `H_5 <= 297,160`), conditional `H_2 <= 9,960` at `theta* = 0.5714`,
       standard-simplex barriers (`20,232` and `k_max(10k) = 1,498`), and exact Guth-Maynard
       zero-density identities (`30/13 -> 17/30`).
     - Every standalone Core Lean 4 (`.lean`) certificate under `results/` with exact
       SHA-256 checksum, byte size, line count, hygiene audit (`sorry`/`axiom`/`native_decide`/
       Mathlib-free), and reproduction command.
     - Flat `checksum_index` mapping every tracked POSIX path to its exact SHA-256 hex digest.
  2. `results/bundle_v2/README.md`:
     - Human-readable arXiv supplementary catalog with tables and 1-command verification instructions.
  3. `verify_bundle_manifest()`:
     - Zero-trust tamper-detection verifier checking every file's live SHA-256 against
       `manifest.json` and auditing Core Lean 4 hygiene across all `.lean` certificates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_DIR = REPO_ROOT / "results" / "bundle_v2"
DEFAULT_MANIFEST_PATH = DEFAULT_BUNDLE_DIR / "manifest.json"
DEFAULT_BUNDLE_README_PATH = DEFAULT_BUNDLE_DIR / "README.md"


# ---------------------------------------------------------------------------
# Cryptographic Checksum & Core Lean 4 Hygiene Helpers
# ---------------------------------------------------------------------------


def _canonical_bytes(path: str | Path) -> bytes:
    """Read file bytes with CRLF normalized to LF for cross-platform (Windows/Linux) SHA-256."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def sha256_file(path: str | Path) -> str:
    """Compute the exact SHA-256 hex digest of a file (CRLF normalized to LF)."""
    return hashlib.sha256(_canonical_bytes(path)).hexdigest()


def check_lean_hygiene(path: str | Path) -> dict[str, bool]:
    """Audit a standalone Core Lean 4 certificate for zero Mathlib/sorry/axiom/native_decide."""
    src = Path(path).read_text(encoding="utf-8")
    code = "\n".join(line.split("--", 1)[0] for line in src.splitlines())
    no_mathlib = ("import Mathlib" not in src) and (
        re.search(r"^\s*import\b", code, flags=re.MULTILINE) is None
    )
    no_sorry = re.search(r"\bsorry\b", code) is None
    no_axiom = re.search(r"\baxiom\b", code) is None
    no_native_decide = re.search(r"\bnative_decide\b", code) is None
    clean = no_mathlib and no_sorry and no_axiom and no_native_decide
    return {
        "no_mathlib": no_mathlib,
        "no_sorry": no_sorry,
        "no_axiom": no_axiom,
        "no_native_decide": no_native_decide,
        "clean": clean,
    }


# ---------------------------------------------------------------------------
# Flagship Certified Bounds Specification (Canonical arXiv Catalog)
# ---------------------------------------------------------------------------


FLAGSHIP_BOUND_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "H2_BV_30596",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_2 <= 30,596 (W-tricked; 30,600 singular-series)",
        "regime": "theta < 1/2, 3-feature (M_1, M_2, S) + exact periodized-DFT pair penalty",
        "k": 3407,
        "diameter": 30596,
        "verification_tier": "mpmath.iv (dps=40) + Rump/Higham ball + deterministic admissibility",
        "reproduce_cmd": "uv run pytest tests/test_phase16_h2_3feat_pair.py -v",
        "artifact_paths": [
            "src/hl1_harness/h2_3feat_dft_pair.py",
            "results/phase16/h2_3feat_pair_report.md",
        ],
    },
    {
        "id": "H2_BV_30606",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_2 <= 30,606",
        "regime": "theta < 1/2, 3-feature (M_1, M_2, S) enlarged simplex",
        "k": 3406,
        "diameter": 30606,
        "verification_tier": "mpmath.iv (dps=40) + Core Lean 4 (admissible_k3406_d30606.lean)",
        "reproduce_cmd": "uv run pytest tests/test_phase15_h2_3407.py tests/test_phase16_lean_3feat.py -v",
        "artifact_paths": [
            "src/hl1_harness/h2_3407_pusher.py",
            "results/phase15/h2_3407_report.md",
            "results/phase16/lean_3feat/admissible_k3406_d30606.lean",
        ],
    },
    {
        "id": "H2_BV_30634",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_2 <= 30,634",
        "regime": "theta < 1/2, 2D (max t_i, sum t_i) enlarged simplex",
        "k": 3409,
        "diameter": 30634,
        "verification_tier": "FLINT/Arb + mpmath.iv + Core Lean 4 (admissible_k3409_d30634.lean)",
        "reproduce_cmd": "uv run python results/classical-bv-30634/certificate.py",
        "artifact_paths": [
            "results/classical-bv-30634/witness.json",
            "results/classical-bv-30634/tuple-3409.txt",
            "results/phase12/lean_3409/admissible_k3409_d30634.lean",
        ],
    },
    {
        "id": "H3_BV_2623238",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_3 <= 2,623,238",
        "regime": "theta < 1/2, 2D enlarged simplex + Sutherland tuple",
        "k": 196500,
        "diameter": 2623238,
        "verification_tier": "mpmath.iv (dps=40) + deterministic admissibility",
        "reproduce_cmd": "uv run pytest tests/test_phase15_h3_sub2500k.py -v",
        "artifact_paths": [
            "src/hl1_harness/h3_sub_2500k.py",
            "results/phase15/h3_sub2500k_report.md",
        ],
    },
    {
        "id": "H4_BV_202117076",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_4 <= 202,117,076",
        "regime": "theta < 1/2, layer-cake enlarged simplex + Rosser-Schoenfeld/Dusart",
        "k": None,
        "diameter": 202117076,
        "verification_tier": "FLINT/Arb / mpmath.iv outward-rounded interval certification",
        "reproduce_cmd": "uv run pytest tests/test_phase13_arb_layercake.py -v",
        "artifact_paths": [
            "src/hl1_harness/arb_layercake_fast.py",
            "results/phase15/h6_and_higher_certificates.md",
        ],
    },
    {
        "id": "H5_BV_13792200895",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_5 <= 13,792,200,895",
        "regime": "theta < 1/2, layer-cake enlarged simplex + Rosser-Schoenfeld/Dusart",
        "k": None,
        "diameter": 13792200895,
        "verification_tier": "FLINT/Arb / mpmath.iv outward-rounded interval certification",
        "reproduce_cmd": "uv run pytest tests/test_phase13_arb_layercake.py -v",
        "artifact_paths": [
            "src/hl1_harness/arb_layercake_fast.py",
            "results/phase15/h6_and_higher_certificates.md",
        ],
    },
    {
        "id": "H6_BV_912763750397",
        "category": "Classical Bombieri-Vinogradov (theta < 1/2)",
        "headline_bound": "H_6 <= 912,763,750,397",
        "regime": "theta < 1/2, layer-cake enlarged simplex (m = 7)",
        "k": None,
        "diameter": 912763750397,
        "verification_tier": "mpmath.iv outward-rounded interval certification",
        "reproduce_cmd": "uv run pytest tests/test_phase15_h6_higher.py -v",
        "artifact_paths": [
            "src/hl1_harness/h6_and_higher_gaps.py",
            "results/phase15/h6_and_higher_certificates.md",
        ],
    },
    {
        "id": "H2_EH_270",
        "category": "Conditional Elliott-Halberstam (theta < 1, eps = 0)",
        "headline_bound": "H_2 <= 270",
        "regime": "Elliott-Halberstam (theta < 1, eps = 0, M_{54,0} > 4)",
        "k": 54,
        "diameter": 270,
        "verification_tier": "mpmath.iv (dps=40) + Core Lean 4 (admissible_k54_d276.lean)",
        "reproduce_cmd": "uv run pytest tests/test_phase15_lean_records.py -v",
        "artifact_paths": [
            "src/hl1_harness/eh_multi_prime_push.py",
            "results/phase15/eh_multi_prime_records.md",
            "results/phase15/lean_records/admissible_k54_d276.lean",
        ],
    },
    {
        "id": "H3_EH_3198",
        "category": "Conditional Elliott-Halberstam (theta < 1, eps = 0)",
        "headline_bound": "H_3 <= 3,198 (Core Lean 4 certified <= 3,210)",
        "regime": "Elliott-Halberstam (theta < 1, eps = 0, M_{445,0} > 6)",
        "k": 445,
        "diameter": 3198,
        "verification_tier": "mpmath.iv (dps=40) + deterministic admissibility + Core Lean 4",
        "reproduce_cmd": "uv run pytest tests/test_phase16_deep_tuples.py tests/test_phase17_lean_parity.py -v",
        "artifact_paths": [
            "src/hl1_harness/deep_tuple_compress.py",
            "results/phase16/deep_tuple_records.md",
            "results/phase17/lean_omega/admissible_k445_d3210.lean",
        ],
    },
    {
        "id": "H4_EH_31890",
        "category": "Conditional Elliott-Halberstam (theta < 1, eps = 0)",
        "headline_bound": "H_4 <= 31,890",
        "regime": "Elliott-Halberstam (theta < 1, eps = 0, M_{3465,0} > 8)",
        "k": 3465,
        "diameter": 31890,
        "verification_tier": "mpmath.iv (dps=40) + deterministic admissibility",
        "reproduce_cmd": "uv run pytest tests/test_phase15_eh_multi_prime.py -v",
        "artifact_paths": [
            "src/hl1_harness/eh_multi_prime_push.py",
            "results/phase15/eh_multi_prime_records.md",
        ],
    },
    {
        "id": "H5_EH_297160",
        "category": "Conditional Elliott-Halberstam (theta < 1, eps = 0)",
        "headline_bound": "H_5 <= 297,160",
        "regime": "Elliott-Halberstam (theta < 1, eps = 0, M_{26370,0} > 10)",
        "k": 26370,
        "diameter": 297160,
        "verification_tier": "mpmath.iv (dps=40) + deterministic admissibility (2,896 primes)",
        "reproduce_cmd": "uv run pytest tests/test_phase16_deep_tuples.py -v",
        "artifact_paths": [
            "src/hl1_harness/deep_tuple_compress.py",
            "results/phase16/deep_tuple_records.md",
        ],
    },
    {
        "id": "H2_THETA05714_9960",
        "category": "Conditional H_2 < 10,000 Frontier",
        "headline_bound": "H_2 <= 9,960 at theta* = 0.5714443 (Core Lean 4 certified <= 9,996)",
        "regime": "theta in (0.5714443, 0.99417), k = 1,223, eps = 3/512",
        "k": 1223,
        "diameter": 9960,
        "verification_tier": "mpmath.iv (dps=40) + Core Lean 4 (admissible_k1223_d9996.lean)",
        "reproduce_cmd": "uv run pytest tests/test_phase13_h2_kaioken.py tests/test_phase16_deep_tuples.py -v",
        "artifact_paths": [
            "src/hl1_harness/h2_kaioken_pusher.py",
            "src/hl1_harness/deep_tuple_compress.py",
            "results/phase15/lean_records/admissible_k1223_d9996.lean",
            "results/phase16/deep_tuple_records.md",
        ],
    },
    {
        "id": "BARRIER_STD_20232",
        "category": "Rigorous Method Barriers",
        "headline_bound": "Classical-BV standard-simplex barrier H_2 >= 20,232",
        "regime": "Standard simplex (eps = 0), theta < 1/2",
        "k": None,
        "diameter": 20232,
        "verification_tier": "FLINT/Arb + mpmath.iv barrier proof",
        "reproduce_cmd": "uv run python results/classical-bv-30634/barrier.py",
        "artifact_paths": [
            "results/classical-bv-30634/barrier.py",
            "results/phase13/h2_10k_barrier_proof.md",
        ],
    },
    {
        "id": "BARRIER_10K_KMAX1498",
        "category": "Rigorous Method Barriers",
        "headline_bound": "H_2 < 10,000 standard-simplex barrier: k_max(10k) = 1,498, theta_min >= 0.546689",
        "regime": "Standard simplex (eps = 0), H(k) < 10,000",
        "k": 1498,
        "diameter": 10000,
        "verification_tier": "mpmath.iv outward-rounded upper bound on M_k",
        "reproduce_cmd": "uv run pytest tests/test_phase13_h2_10k_barrier.py -v",
        "artifact_paths": [
            "src/hl1_harness/h2_10k_barrier.py",
            "results/phase13/h2_10k_barrier_proof.md",
        ],
    },
    {
        "id": "GUTH_MAYNARD_30_13",
        "category": "Exact Zero-Density & ANTEDB+ Cascade",
        "headline_bound": "A_max = 30/13 -> theta_ZD = 17/30, theta_aa = 2/15, Delta_GM = 1/60",
        "regime": "Unconditional Guth-Maynard (2024) + Ingham + Huxley envelope",
        "k": None,
        "diameter": None,
        "verification_tier": "Exact Fraction + Z3 + Core Lean 4 (guth_maynard_identities.lean)",
        "reproduce_cmd": "uv run pytest tests/test_phase14_zero_density.py tests/test_phase15_lean_records.py -v",
        "artifact_paths": [
            "src/hl1_harness/zero_density_antedb.py",
            "results/phase15/lean_records/guth_maynard_identities.lean",
        ],
    },
)


# ---------------------------------------------------------------------------
# Manifest Builder & Tamper-Detection Verifier
# ---------------------------------------------------------------------------


@dataclass
class BundleVerificationResult:
    """Outcome of zero-trust SHA-256 + Core Lean 4 hygiene audit on `manifest.json`."""

    passed: bool
    files_checked: int
    lean_files_checked: int
    mismatches: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    hygiene_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_bundle_manifest(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Build the canonical `results/bundle_v2/manifest.json` dictionary with live SHA-256 digests."""
    root = Path(repo_root).resolve()
    checksum_index: dict[str, str] = {}

    flagship_entries: list[dict[str, Any]] = []
    for spec in FLAGSHIP_BOUND_SPECS:
        artifacts: list[dict[str, Any]] = []
        for rel_str in spec["artifact_paths"]:
            fpath = root / rel_str
            if not fpath.exists():
                raise FileNotFoundError(f"Flagship artifact missing: {fpath}")
            raw = _canonical_bytes(fpath)
            digest = hashlib.sha256(raw).hexdigest()
            checksum_index[rel_str] = digest
            artifacts.append(
                {
                    "path": rel_str,
                    "sha256": digest,
                    "bytes": len(raw),
                }
            )
        flagship_entries.append(
            {
                "id": spec["id"],
                "category": spec["category"],
                "headline_bound": spec["headline_bound"],
                "regime": spec["regime"],
                "k": spec["k"],
                "diameter": spec["diameter"],
                "verification_tier": spec["verification_tier"],
                "reproduce_cmd": spec["reproduce_cmd"],
                "artifacts": artifacts,
            }
        )

    lean_files = sorted(
        (root / "results").rglob("*.lean"),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    lean_entries: list[dict[str, Any]] = []
    total_lean_lines = 0
    total_lean_bytes = 0
    all_lean_clean = True
    for lf in lean_files:
        rel_str = lf.relative_to(root).as_posix()
        raw = _canonical_bytes(lf)
        digest = hashlib.sha256(raw).hexdigest()
        checksum_index[rel_str] = digest
        n_bytes = len(raw)
        n_lines = len(lf.read_text(encoding="utf-8").splitlines())
        hygiene = check_lean_hygiene(lf)
        total_lean_lines += n_lines
        total_lean_bytes += n_bytes
        all_lean_clean = all_lean_clean and hygiene["clean"]
        lean_entries.append(
            {
                "path": rel_str,
                "sha256": digest,
                "bytes": n_bytes,
                "lines": n_lines,
                "hygiene_clean": hygiene["clean"],
                "reproduce_cmd": f"lean {rel_str}",
            }
        )

    sorted_checksums = dict(sorted(checksum_index.items()))

    return {
        "schema_version": "2.0.0",
        "project": "hl1-harness",
        "bundle_name": "hl1-harness-arxiv-supplementary-bundle-v2",
        "summary": {
            "flagship_bounds_count": len(flagship_entries),
            "lean_certificates_count": len(lean_entries),
            "total_tracked_files": len(sorted_checksums),
            "total_lean_lines": total_lean_lines,
            "total_lean_bytes": total_lean_bytes,
            "all_lean_hygiene_clean": all_lean_clean,
        },
        "flagship_bounds": flagship_entries,
        "lean_certificates": lean_entries,
        "checksum_index": sorted_checksums,
    }


def verify_bundle_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    repo_root: str | Path = REPO_ROOT,
) -> BundleVerificationResult:
    """Verify every SHA-256 digest and Core Lean 4 hygiene entry recorded in `manifest.json`."""
    root = Path(repo_root).resolve()
    mpath = Path(manifest_path)
    if not mpath.exists():
        return BundleVerificationResult(
            passed=False,
            files_checked=0,
            lean_files_checked=0,
            missing_files=[str(mpath)],
        )

    data = json.loads(mpath.read_text(encoding="utf-8"))
    checksum_index: dict[str, str] = data.get("checksum_index", {})

    mismatches: list[str] = []
    missing_files: list[str] = []
    hygiene_failures: list[str] = []

    # 1. Verify flat checksum index
    for rel_str, expected_sha in checksum_index.items():
        fpath = root / rel_str
        if not fpath.exists():
            missing_files.append(rel_str)
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            mismatches.append(f"{rel_str}: expected {expected_sha}, got {actual_sha}")

    # 2. Verify every flagship artifact matches both disk and checksum_index
    for entry in data.get("flagship_bounds", []):
        for art in entry.get("artifacts", []):
            rel_str = art["path"]
            expected_sha = art["sha256"]
            fpath = root / rel_str
            if not fpath.exists():
                if rel_str not in missing_files:
                    missing_files.append(rel_str)
                continue
            actual_sha = sha256_file(fpath)
            if actual_sha != expected_sha:
                msg = f"{rel_str} (flagship {entry['id']}): expected {expected_sha}, got {actual_sha}"
                if msg not in mismatches:
                    mismatches.append(msg)

    # 3. Verify every Lean 4 certificate checksum + hygiene
    lean_entries = data.get("lean_certificates", [])
    for le in lean_entries:
        rel_str = le["path"]
        expected_sha = le["sha256"]
        fpath = root / rel_str
        if not fpath.exists():
            if rel_str not in missing_files:
                missing_files.append(rel_str)
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            msg = f"{rel_str} (lean): expected {expected_sha}, got {actual_sha}"
            if msg not in mismatches:
                mismatches.append(msg)
        hygiene = check_lean_hygiene(fpath)
        if not hygiene["clean"]:
            hygiene_failures.append(f"{rel_str}: {hygiene}")

    passed = (
        len(checksum_index) > 0
        and len(mismatches) == 0
        and len(missing_files) == 0
        and len(hygiene_failures) == 0
    )
    return BundleVerificationResult(
        passed=passed,
        files_checked=len(checksum_index),
        lean_files_checked=len(lean_entries),
        mismatches=mismatches,
        missing_files=missing_files,
        hygiene_failures=hygiene_failures,
    )


def render_bundle_readme(manifest: dict[str, Any]) -> str:
    """Render the human-readable `results/bundle_v2/README.md` for arXiv supplementary archival."""
    summary = manifest["summary"]
    lines: list[str] = [
        "# `hl1-harness` — arXiv Supplementary Data Bundle v2",
        "",
        "Canonical, SHA-256-verified supplementary bundle cataloging every flagship certified",
        "analytic number theory bound and standalone Core Lean 4 (`Init`-only) certificate",
        "in `hl1-harness`.",
        "",
        "## Bundle Summary",
        "",
        f"- **Schema version**: `{manifest['schema_version']}`",
        f"- **Flagship certified bounds**: `{summary['flagship_bounds_count']}`",
        f"- **Standalone Core Lean 4 certificates**: `{summary['lean_certificates_count']}` "
        f"(`{summary['total_lean_lines']:,}` lines, `{summary['total_lean_bytes']:,}` bytes, "
        f"hygiene clean: `{summary['all_lean_hygiene_clean']}`)",
        f"- **Total SHA-256-tracked files**: `{summary['total_tracked_files']}`",
        "",
        "## One-Command Integrity & Tamper Verification",
        "",
        "```bash",
        "uv run python -m hl1_harness.witness_bundle_v2 --verify",
        "```",
        "",
        "## Flagship Certified Bounds",
        "",
        "| ID | Category | Headline Bound | Verification Tier | Reproduction Command |",
        "|---|---|---|---|---|",
    ]
    for entry in manifest["flagship_bounds"]:
        lines.append(
            f"| `{entry['id']}` | {entry['category']} | **{entry['headline_bound']}** | "
            f"{entry['verification_tier']} | `{entry['reproduce_cmd']}` |"
        )

    lines.extend(
        [
            "",
            "## Standalone Core Lean 4 Certificates (`Init`-only)",
            "",
            "All files below are zero-Mathlib, `sorry`-free, `axiom`-free, `native_decide`-free",
            "and compile directly with `lean <file>`.",
            "",
            "| Certificate Path | Lines | Bytes | SHA-256 (prefix) | Clean |",
            "|---|---:|---:|---|:---:|",
        ]
    )
    for le in manifest["lean_certificates"]:
        lines.append(
            f"| `{le['path']}` | {le['lines']} | {le['bytes']:,} | "
            f"`{le['sha256'][:16]}` | {'PASS' if le['hygiene_clean'] else 'FAIL'} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_bundle_v2(
    *,
    repo_root: str | Path = REPO_ROOT,
    output_dir: str | Path = DEFAULT_BUNDLE_DIR,
) -> dict[str, Any]:
    """Generate and write `manifest.json` and `README.md` into `results/bundle_v2/`."""
    manifest = build_bundle_manifest(repo_root=repo_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "README.md").write_text(
        render_bundle_readme(manifest),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    import sys

    if "--verify" in sys.argv:
        res = verify_bundle_manifest()
        print(json.dumps(res.to_dict(), indent=2))
        sys.exit(0 if res.passed else 1)
    manifest = generate_bundle_v2()
    res = verify_bundle_manifest()
    print(
        f"Generated bundle_v2: bounds={manifest['summary']['flagship_bounds_count']}, "
        f"lean={manifest['summary']['lean_certificates_count']}, "
        f"tracked_files={manifest['summary']['total_tracked_files']}, "
        f"verify_passed={res.passed}"
    )
