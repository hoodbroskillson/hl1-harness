"""Phase 13 Tests: Rust PyO3/rayon Bit-Packed Sutherland Sieve Crate & Zero-Allocation NumPy Bridge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl1_harness.fast_tuple_engine import (
    FastBitpackedSutherlandSieve,
    compress_fast_tuple,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k
from hl1_harness.native_sieve_bridge import (
    NativeSieveBenchmark,
    NativeSieveEngine,
    NativeSieveResult,
    active_backend,
    benchmark_native_vs_baseline,
    has_rust_extension,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUST_DIR = REPO_ROOT / "rust_sieve"


# ---------------------------------------------------------------------------
# 1. Rust Crate Structural Validity
# ---------------------------------------------------------------------------


def test_rust_crate_cargo_and_pyproject_validity() -> None:
    cargo_toml = RUST_DIR / "Cargo.toml"
    pyproject_toml = RUST_DIR / "pyproject.toml"
    lib_rs = RUST_DIR / "src" / "lib.rs"

    assert cargo_toml.is_file(), "rust_sieve/Cargo.toml missing"
    assert pyproject_toml.is_file(), "rust_sieve/pyproject.toml missing"
    assert lib_rs.is_file(), "rust_sieve/src/lib.rs missing"

    cargo_txt = cargo_toml.read_text(encoding="utf-8")
    assert 'name = "hl1_rust_sieve"' in cargo_txt
    assert "cdylib" in cargo_txt
    assert "pyo3" in cargo_txt
    assert "rayon" in cargo_txt

    pyproj_txt = pyproject_toml.read_text(encoding="utf-8")
    assert "maturin" in pyproj_txt
    assert 'module-name = "hl1_rust_sieve"' in pyproj_txt


def test_rust_lib_rs_exports_pymodule_rayon_and_u64_bitsets() -> None:
    src = (RUST_DIR / "src" / "lib.rs").read_text(encoding="utf-8")

    # PyO3 module & required exported functions
    assert "#[pymodule]" in src
    assert "fn hl1_rust_sieve" in src
    assert "fn sutherland_sweep_rs" in src
    assert "fn batch_sweep_rs" in src
    assert "fn tabu_polish_rs" in src

    # Rayon parallelism
    assert "use rayon::prelude::*;" in src
    assert ".par_iter()" in src

    # L1-cache-tiled u64 bitset operations & hardware popcount / bit-scanning
    assert "L1_TILE_WORDS" in src
    assert "Vec<u64>" in src
    assert ".count_ones()" in src
    assert ".trailing_zeros()" in src

    # Incremental hit_count tabu polisher
    assert "hit_count" in src
    assert "tabu_until" in src


# ---------------------------------------------------------------------------
# 2. Backend Detection & Deterministic Admissibility Across k
# ---------------------------------------------------------------------------


def test_backend_detection_api() -> None:
    has_rs = has_rust_extension()
    backend = active_backend()
    assert isinstance(has_rs, bool)
    assert backend in ("rust_pyo3", "numpy_prealloc")
    assert backend == ("rust_pyo3" if has_rs else "numpy_prealloc")


@pytest.mark.parametrize("k", [50, 100, 500, 2000])
def test_deterministic_admissibility_across_k(k: int) -> None:
    engine = NativeSieveEngine()
    res = engine.compress(k, polish_steps=16, n_boundary_primes=12, seed=42)

    assert isinstance(res, NativeSieveResult)
    assert res.k == k
    assert len(res.best_tuple) == k
    assert res.best_tuple[0] == 0
    assert res.best_tuple[-1] == res.diameter
    assert all(
        res.best_tuple[i] < res.best_tuple[i + 1] for i in range(k - 1)
    ), "tuple must be strictly increasing"

    # Independent deterministic admissibility check
    admissible, blocking = verify_admissible_large_k(res.best_tuple)
    assert res.admissible is True
    assert admissible is True
    assert blocking == []
    assert res.blocking_primes == []
    assert res.polish_gain == res.sieve_diameter - res.diameter
    assert res.polish_gain >= 0

    # Determinism check for identical seed
    res2 = engine.compress(k, polish_steps=16, n_boundary_primes=12, seed=42)
    assert res2.diameter == res.diameter
    assert res2.best_tuple == res.best_tuple


# ---------------------------------------------------------------------------
# 3. Zero-Allocation Buffer Reuse & Parity vs FastBitpackedSutherlandSieve
# ---------------------------------------------------------------------------


def test_zero_allocation_buffer_reuse() -> None:
    engine = NativeSieveEngine(initial_capacity=65_536, force_numpy=True)
    init_stats = engine.buffer_stats()
    assert init_stats["buffer_allocations"] == 1
    assert init_stats["buffer_reuses"] == 0

    alive_ptr = engine._alive_buf.__array_interface__["data"][0]
    hc_ptr = engine._hit_count_buf.__array_interface__["data"][0]
    wheel_ptr = engine._wheel_u8_tiled.__array_interface__["data"][0]

    for k in (50, 100, 500, 2000):
        res = engine.compress(k, polish_steps=12, n_boundary_primes=10, seed=42)
        assert res.admissible is True

    after_stats = engine.buffer_stats()
    assert after_stats["buffer_allocations"] == 1, "should perform zero extra heap allocations"
    assert after_stats["buffer_reuses"] > 10
    assert engine._alive_buf.__array_interface__["data"][0] == alive_ptr
    assert engine._hit_count_buf.__array_interface__["data"][0] == hc_ptr
    assert engine._wheel_u8_tiled.__array_interface__["data"][0] == wheel_ptr


def test_buffer_grows_dynamically_then_reuses() -> None:
    engine = NativeSieveEngine(initial_capacity=256, force_numpy=True)
    assert engine.buffer_stats()["buffer_allocations"] == 1

    st1 = engine.sutherland_sweep(k=100, width=2000, x_min=-1000, cutoff=19)
    assert st1 is not None
    allocs_after_grow = engine.buffer_stats()["buffer_allocations"]
    assert allocs_after_grow == 2

    reuses_before = engine.buffer_stats()["buffer_reuses"]
    st2 = engine.sutherland_sweep(k=100, width=1800, x_min=-900, cutoff=19)
    assert st2 is not None
    assert engine.buffer_stats()["buffer_allocations"] == allocs_after_grow
    assert engine.buffer_stats()["buffer_reuses"] == reuses_before + 1


def test_parity_with_fast_bitpacked_sutherland_sieve() -> None:
    native = NativeSieveEngine(force_numpy=True)
    fast = FastBitpackedSutherlandSieve()

    for k, w, xm, c in [
        (50, 420, -210, 11),
        (100, 900, -450, 19),
        (500, 5000, -2500, 47),
    ]:
        st_nat = native.sutherland_sweep(k=k, width=w, x_min=xm, cutoff=c)
        st_fast = fast.run_single(k=k, width=w, x_min=xm, cutoff=c)
        assert st_nat is not None and st_fast is not None
        assert st_nat.diameter == st_fast.diameter
        assert st_nat.best_tuple.tolist() == st_fast.best_tuple.tolist()

    # Batch sweep should match minimum diameter across explicit configs
    configs = [(900, -450, 13), (900, -450, 19), (860, -430, 19)]
    batch_st = native.batch_sweep(k=100, configs=configs)
    assert batch_st is not None
    indiv_diams = [
        st.diameter
        for (w, xm, c) in configs
        if (st := native.sutherland_sweep(100, w, xm, c)) is not None
    ]
    assert batch_st.diameter == min(indiv_diams)

    # Full compress parity with Phase 11 fast engine
    res_nat = native.compress(500, polish_steps=16, n_boundary_primes=12, seed=42)
    res_fast = compress_fast_tuple(500, polish_steps=16, n_boundary_primes=12, seed=42)
    assert res_nat.admissible is True
    assert res_nat.diameter == res_fast.diameter


# ---------------------------------------------------------------------------
# 4. Benchmark, Serialization (`to_dict`), & Markdown Rendering
# ---------------------------------------------------------------------------


def test_benchmark_native_vs_baseline_and_serialization() -> None:
    bench = benchmark_native_vs_baseline(
        k_values=(100, 500, 2000),
        seed=42,
        polish_steps=16,
        n_boundary_primes=12,
    )
    assert isinstance(bench, NativeSieveBenchmark)
    assert bench.all_admissible is True
    assert bench.k_values == [100, 500, 2000]
    assert len(bench.rows) == 3
    assert bench.buffer_allocations >= 1
    assert bench.buffer_reuses > 0
    assert bench.mean_speedup_vs_baseline is not None
    assert bench.mean_speedup_vs_baseline > 0.0

    for row in bench.rows:
        assert row.native_admissible is True
        assert row.fast_diameter is not None
        assert row.baseline_diameter is not None
        # Diameter parity with Phase 11 fast engine
        assert row.native_diameter == row.fast_diameter

    # to_dict() must be JSON-serializable and complete
    payload = bench.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["backend"] in ("rust_pyo3", "numpy_prealloc")
    assert decoded["all_admissible"] is True
    assert len(decoded["rows"]) == 3

    # render_markdown() must contain expected headers, backend, and k rows
    md = bench.render_markdown()
    assert "# Phase 13 Native / Preallocated Sutherland Sieve Benchmark" in md
    assert bench.backend in md
    assert "| 100 |" in md
    assert "| 500 |" in md
    assert "| 2000 |" in md
