"""Tests for Phase 17 Track 37: Automated arXiv Supplementary Data Bundle v2."""

from __future__ import annotations

import json
from pathlib import Path

from hl1_harness.witness_bundle_v2 import (
    DEFAULT_BUNDLE_README_PATH,
    DEFAULT_MANIFEST_PATH,
    REPO_ROOT,
    BundleVerificationResult,
    build_bundle_manifest,
    generate_bundle_v2,
    sha256_file,
    verify_bundle_manifest,
)

REQUIRED_FLAGSHIP_IDS = {
    "H2_BV_30596",
    "H2_BV_30606",
    "H2_BV_30634",
    "H3_BV_2623238",
    "H4_BV_202117076",
    "H5_BV_13792200895",
    "H6_BV_912763750397",
    "H2_EH_270",
    "H3_EH_3198",
    "H4_EH_31890",
    "H5_EH_297160",
    "H2_THETA05714_9960",
    "BARRIER_STD_20232",
    "BARRIER_10K_KMAX1498",
    "GUTH_MAYNARD_30_13",
}


def test_committed_bundle_v2_manifest_passes_zero_trust_verification() -> None:
    assert DEFAULT_MANIFEST_PATH.exists(), f"Missing {DEFAULT_MANIFEST_PATH}"
    assert DEFAULT_BUNDLE_README_PATH.exists(), f"Missing {DEFAULT_BUNDLE_README_PATH}"

    res = verify_bundle_manifest(DEFAULT_MANIFEST_PATH, repo_root=REPO_ROOT)
    assert isinstance(res, BundleVerificationResult)
    assert res.passed is True, (
        f"Bundle verification failed: mismatches={res.mismatches}, "
        f"missing={res.missing_files}, hygiene={res.hygiene_failures}"
    )
    assert res.mismatches == []
    assert res.missing_files == []
    assert res.hygiene_failures == []
    assert res.files_checked >= 55
    assert res.lean_files_checked >= 41


def test_bundle_v2_covers_all_flagship_bounds_and_every_lean_certificate() -> None:
    data = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    readme = DEFAULT_BUNDLE_README_PATH.read_text(encoding="utf-8")

    assert data["schema_version"] == "2.0.0"
    assert data["project"] == "hl1-harness"
    assert data["summary"]["all_lean_hygiene_clean"] is True

    found_ids = {entry["id"] for entry in data["flagship_bounds"]}
    assert REQUIRED_FLAGSHIP_IDS.issubset(found_ids)
    for bid in REQUIRED_FLAGSHIP_IDS:
        assert bid in readme

    # Every .lean file under results/ must be cataloged in manifest.json
    disk_lean_paths = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "results").rglob("*.lean")
    )
    manifest_lean_paths = [entry["path"] for entry in data["lean_certificates"]]
    assert manifest_lean_paths == disk_lean_paths
    for entry in data["lean_certificates"]:
        assert entry["hygiene_clean"] is True
        assert len(entry["sha256"]) == 64
        assert entry["lines"] > 0
        assert entry["bytes"] > 0
        assert entry["reproduce_cmd"].startswith("lean ")


def test_verify_bundle_manifest_detects_checksum_tampering_and_missing_files(tmp_path: Path) -> None:
    data = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Tamper with 1 character of a SHA-256 digest in checksum_index
    tampered = json.loads(json.dumps(data))
    first_key = next(iter(tampered["checksum_index"]))
    orig_sha = tampered["checksum_index"][first_key]
    tampered["checksum_index"][first_key] = ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
    tampered_path = tmp_path / "tampered_manifest.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    res_tampered = verify_bundle_manifest(tampered_path, repo_root=REPO_ROOT)
    assert res_tampered.passed is False
    assert any(first_key in m for m in res_tampered.mismatches)

    # 2. Inject a nonexistent file path
    missing_data = json.loads(json.dumps(data))
    missing_data["checksum_index"]["results/nonexistent_fake_artifact.json"] = "0" * 64
    missing_path = tmp_path / "missing_manifest.json"
    missing_path.write_text(json.dumps(missing_data, indent=2), encoding="utf-8")

    res_missing = verify_bundle_manifest(missing_path, repo_root=REPO_ROOT)
    assert res_missing.passed is False
    assert "results/nonexistent_fake_artifact.json" in res_missing.missing_files


def test_verify_bundle_manifest_detects_lean_sorry_hygiene_violation(tmp_path: Path) -> None:
    bad_lean = tmp_path / "bad.lean"
    bad_lean.write_text("namespace HL1\ntheorem fake : True := by sorry\nend HL1\n", encoding="utf-8")
    digest = sha256_file(bad_lean)
    manifest = {
        "schema_version": "2.0.0",
        "flagship_bounds": [],
        "lean_certificates": [
            {
                "path": "bad.lean",
                "sha256": digest,
                "bytes": bad_lean.stat().st_size,
                "lines": 3,
                "hygiene_clean": True,
                "reproduce_cmd": "lean bad.lean",
            }
        ],
        "checksum_index": {"bad.lean": digest},
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    res = verify_bundle_manifest(mpath, repo_root=tmp_path)
    assert res.passed is False
    assert res.mismatches == []
    assert len(res.hygiene_failures) == 1
    assert "bad.lean" in res.hygiene_failures[0]


def test_generate_bundle_v2_reproduces_manifest_into_tmp(tmp_path: Path) -> None:
    live_manifest = build_bundle_manifest(repo_root=REPO_ROOT)
    generated = generate_bundle_v2(repo_root=REPO_ROOT, output_dir=tmp_path)
    assert generated == live_manifest
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "README.md").exists()
    res = verify_bundle_manifest(tmp_path / "manifest.json", repo_root=REPO_ROOT)
    assert res.passed is True
