"""Phase 13 Ultra Instinct Speedup tests: Parallel Lean 4 runner & sharded exporter."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from hl1_harness.lean_export import check_lean_installed
from hl1_harness.lean_parallel_exporter import (
    BALANCED_TREE_LEAF_SIZE,
    ParallelLeanReport,
    ShardManifest,
    export_sharded_admissible_tuple_lean,
    verify_lean_files_parallel,
)
from hl1_harness.singular_series import is_admissible, primes_up_to

FORBIDDEN_LEAN_TOKENS = ("Mathlib", "sorry", "native_decide", "axiom ", "import ")


def _make_admissible_tuple(k: int) -> list[int]:
    """Construct a strictly increasing admissible k-tuple of primes > k."""
    # Any k primes all strictly greater than k avoid residue 0 mod p for all p <= k.
    upper = max(100, k * 20)
    while True:
        ps = [int(p) for p in primes_up_to(upper) if int(p) > k]
        if len(ps) >= k:
            return ps[:k]
        upper *= 2


def _assert_core_lean_hygiene(source: str) -> None:
    for token in FORBIDDEN_LEAN_TOKENS:
        assert token not in source, f"Forbidden token {token!r} found in generated Lean source"
    assert "namespace HL1" in source
    assert "end HL1" in source
    assert "theorem " in source
    assert "decide" in source


# ---------------------------------------------------------------------------
# 1. Sharded Admissible Tuple Exporter Tests (k=50 and k=200)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k,shard_size", [(50, 16), (200, 64)])
def test_sharded_export_coverage_and_hygiene(
    tmp_path: Path, k: int, shard_size: int
) -> None:
    h_tuple = _make_admissible_tuple(k)
    admissible, blocking = is_admissible(h_tuple)
    assert admissible, f"Test tuple should be admissible, blocked by {blocking}"

    out_dir = tmp_path / f"shards_k{k}"
    manifest = export_sharded_admissible_tuple_lean(
        h_tuple,
        shard_size=shard_size,
        output_dir=out_dir,
        prefix="shard",
    )

    assert isinstance(manifest, ShardManifest)
    assert manifest.k == k
    assert manifest.diameter == h_tuple[-1] - h_tuple[0]
    assert manifest.first_elem == h_tuple[0]
    assert manifest.last_elem == h_tuple[-1]
    assert manifest.prime_coverage_ok is True
    assert manifest.index_ranges_valid is True

    expected_primes = [int(p) for p in primes_up_to(k)]
    assert manifest.num_primes == len(expected_primes)
    assert manifest.max_prime == expected_primes[-1]
    assert [w["p"] for w in manifest.avoided_residues] == expected_primes

    # Verify disjoint contiguous index ranges cover every element of h_tuple.
    covered_indices: list[int] = []
    for idx, entry in enumerate(manifest.shards):
        assert entry.shard_index == idx
        assert entry.path is not None
        shard_path = Path(entry.path)
        assert shard_path.exists()
        disk_text = shard_path.read_text(encoding="utf-8")
        assert disk_text == entry.lean_source
        assert hashlib.sha256(disk_text.encode("utf-8")).hexdigest() == entry.sha256

        _assert_core_lean_hygiene(disk_text)
        assert "set_option maxRecDepth" in disk_text
        assert "set_option maxHeartbeats" in disk_text

        sub = h_tuple[entry.start_index : entry.end_index]
        assert entry.length == len(sub)
        assert entry.first_elem == sub[0]
        assert entry.last_elem == sub[-1]
        if idx == 0:
            assert entry.prev_boundary_elem is None
        else:
            assert entry.prev_boundary_elem == h_tuple[entry.start_index - 1]
            assert "boundary_gt_prev" in disk_text

        covered_indices.extend(range(entry.start_index, entry.end_index))

    assert covered_indices == list(range(k))
    assert len(manifest.shard_paths) == manifest.num_shards

    # Manifest JSON and Markdown outputs.
    manifest_json_path = out_dir / "shard_manifest.json"
    assert manifest_json_path.exists()
    loaded = json.loads(manifest_json_path.read_text(encoding="utf-8"))
    assert loaded == manifest.to_dict(include_source=False)
    assert "lean_source" not in loaded["shards"][0]

    with_source = manifest.to_dict(include_source=True)
    assert "lean_source" in with_source["shards"][0]

    md = manifest.render_markdown()
    assert f"k = {k}" in md
    assert "PASS" in md
    assert manifest.shards[0].filename in md


def test_sharded_export_balanced_tree_mode_and_in_memory() -> None:
    """Shards larger than BALANCED_TREE_LEAF_SIZE emit Init-only balanced-tree proofs."""
    h_tuple = _make_admissible_tuple(200)
    manifest = export_sharded_admissible_tuple_lean(
        h_tuple,
        shard_size=BALANCED_TREE_LEAF_SIZE + 36,  # 100 -> 2 shards of 100
        output_dir=None,
        prefix="btree",
    )
    assert manifest.output_dir is None
    assert manifest.shard_paths == []
    assert manifest.num_shards == 2
    assert manifest.prime_coverage_ok is True
    assert manifest.index_ranges_valid is True

    for entry in manifest.shards:
        assert entry.path is None
        _assert_core_lean_hygiene(entry.lean_source)
        assert "theorem allWitnessesAvoid_append" in entry.lean_source
        assert "theorem strictlyInc_append" in entry.lean_source


def test_sharded_export_negative_offsets_int_mode() -> None:
    """Tuples with negative offsets fall back cleanly to Core Lean 4 Int mode."""
    h_tuple = [-10, -6, -4, 0, 2, 6]
    manifest = export_sharded_admissible_tuple_lean(h_tuple, shard_size=3, prefix="neg")
    assert manifest.k == 6
    assert manifest.num_shards == 2
    assert manifest.prime_coverage_ok is True
    assert manifest.index_ranges_valid is True
    for entry in manifest.shards:
        _assert_core_lean_hygiene(entry.lean_source)
        assert "List Int" in entry.lean_source


def test_sharded_export_validation_errors() -> None:
    with pytest.raises(ValueError, match="shard_size"):
        export_sharded_admissible_tuple_lean([0, 2], shard_size=0)
    with pytest.raises(ValueError, match="empty"):
        export_sharded_admissible_tuple_lean([])
    with pytest.raises(ValueError, match="inadmissible"):
        export_sharded_admissible_tuple_lean([0, 1, 2])


# ---------------------------------------------------------------------------
# 2. Parallel Lean 4 Verification Runner Tests
# ---------------------------------------------------------------------------


def test_verify_lean_files_parallel_when_lean_missing(tmp_path: Path) -> None:
    f1 = tmp_path / "a.lean"
    f2 = tmp_path / "b.lean"
    f1.write_text("-- a\n", encoding="utf-8")
    f2.write_text("-- b\n", encoding="utf-8")

    with patch("hl1_harness.lean_parallel_exporter.check_lean_installed", return_value=None):
        report = verify_lean_files_parallel([f1, f2], max_workers=2)

    assert isinstance(report, ParallelLeanReport)
    assert report.lean_installed is False
    assert report.lean_binary is None
    assert report.total_files == 2
    assert report.passed == 0
    assert report.failed == 0
    assert report.skipped == 2
    assert report.all_passed is False
    assert report.parallel_speedup == 0.0
    assert all(r.passed is None for r in report.results)

    d = report.to_dict()
    assert d["lean_installed"] is False
    assert d["skipped"] == 2
    md = report.render_markdown()
    assert "SKIPPED" in md


def test_verify_lean_files_parallel_mocked_concurrency_speedup(tmp_path: Path) -> None:
    """Mocked concurrent subprocess.run proves real multi-worker wall-clock speedup."""
    files = []
    for i in range(6):
        p = tmp_path / f"shard_{i:02d}.lean"
        p.write_text(f"-- shard {i}\n", encoding="utf-8")
        files.append(p)

    per_file_sleep = 0.08

    def fake_run(cmd, *, capture_output, text, check, timeout):
        time.sleep(per_file_sleep)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=f"ok {Path(cmd[1]).name}", stderr=""
        )

    with (
        patch(
            "hl1_harness.lean_parallel_exporter.check_lean_installed",
            return_value="/usr/bin/lean",
        ),
        patch("hl1_harness.lean_parallel_exporter.subprocess.run", side_effect=fake_run),
    ):
        report = verify_lean_files_parallel(files, max_workers=6, timeout_seconds=30)

    assert report.lean_installed is True
    assert report.total_files == 6
    assert report.passed == 6
    assert report.failed == 0
    assert report.skipped == 0
    assert report.all_passed is True
    # Deterministic input order preserved.
    assert [Path(r.path).name for r in report.results] == [f.name for f in files]
    # True concurrency: 6 workers sleeping 0.08s each should finish well under 6 * 0.08s.
    assert report.sum_cpu_seconds >= 0.40
    assert report.wall_seconds < report.sum_cpu_seconds * 0.60
    assert report.parallel_speedup >= 1.8

    md = report.render_markdown()
    assert "PASS" in md
    assert "Parallel speedup" in md


def test_verify_lean_files_parallel_failure_and_timeout_propagation(tmp_path: Path) -> None:
    ok_file = tmp_path / "ok.lean"
    bad_file = tmp_path / "bad.lean"
    slow_file = tmp_path / "slow.lean"
    for f in (ok_file, bad_file, slow_file):
        f.write_text("-- stub\n", encoding="utf-8")

    def fake_run(cmd, *, capture_output, text, check, timeout):
        target = Path(cmd[1]).name
        if target == "ok.lean":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if target == "bad.lean":
            return subprocess.CompletedProcess(
                args=cmd, returncode=1, stdout="", stderr="error: type mismatch"
            )
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output="", stderr="timed out")

    with (
        patch(
            "hl1_harness.lean_parallel_exporter.check_lean_installed",
            return_value="/usr/bin/lean",
        ),
        patch("hl1_harness.lean_parallel_exporter.subprocess.run", side_effect=fake_run),
    ):
        report = verify_lean_files_parallel(
            [ok_file, bad_file, slow_file], max_workers=3, timeout_seconds=5
        )

    assert report.lean_installed is True
    assert report.total_files == 3
    assert report.passed == 1
    assert report.failed == 2
    assert report.all_passed is False

    by_name = {Path(r.path).name: r for r in report.results}
    assert by_name["ok.lean"].passed is True
    assert by_name["bad.lean"].passed is False
    assert by_name["bad.lean"].returncode == 1
    assert "type mismatch" in by_name["bad.lean"].stderr
    assert by_name["slow.lean"].passed is False
    assert by_name["slow.lean"].timed_out is True
    assert "Timed out" in (by_name["slow.lean"].error or "")

    md = report.render_markdown()
    assert "FAIL" in md
    assert "TIMEOUT" in md


def test_verify_lean_files_parallel_invalid_args() -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        verify_lean_files_parallel([], timeout_seconds=0)
    with pytest.raises(ValueError, match="max_workers"):
        verify_lean_files_parallel([], max_workers=0)


def test_verify_lean_files_parallel_real_lean_if_installed(tmp_path: Path) -> None:
    """When real `lean` is installed (e.g. GitHub Actions CI), compile k=50 shards in parallel."""
    if check_lean_installed() is None:
        pytest.skip("lean binary not installed locally")

    h_tuple = _make_admissible_tuple(50)
    manifest = export_sharded_admissible_tuple_lean(
        h_tuple,
        shard_size=16,
        output_dir=tmp_path / "real_k50",
        prefix="ci_shard",
    )
    report = verify_lean_files_parallel(manifest.shard_paths, max_workers=4, timeout_seconds=120)
    assert report.lean_installed is True
    assert report.total_files == manifest.num_shards
    assert report.all_passed is True, f"Real Lean compilation failed: {report.to_dict()}"
