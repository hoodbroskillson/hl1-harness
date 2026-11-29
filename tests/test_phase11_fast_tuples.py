"""Phase 11 Workstream 3 tests: Bit-Packed uint64 Sutherland & Incremental Tabu H(k) Engine."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hl1_harness.fast_tuple_engine import (
    FastBitpackedSutherlandSieve,
    FastTupleBenchmark,
    IncrementalTabuPolisher,
    compress_fast_tuple,
    pack_mask_u64,
    popcount_u64,
    sweep_fast_tuples,
    tile_wheel_u64,
    unpack_mask_u64,
)
from hl1_harness.large_k_tuples import (
    LargeKTupleCompressor,
    verify_admissible_large_k,
)


def test_bitpacked_u64_wheel_and_popcount_exactness() -> None:
    """Verify bit-packed uint64 wheel tiling, pack/unpack round-trip, and LUT popcount."""
    for x_min in (-5003, -2310, -17, 0, 1, 63, 64, 65, 12345):
        length = 1000
        words = tile_wheel_u64(length, x_min)
        assert words.dtype == np.uint64

        unpacked = unpack_mask_u64(words, length)
        assert unpacked.shape == (length,)

        # Reference direct sieve for {2, 3, 5, 7, 11}.
        expected = np.ones(length, dtype=np.uint8)
        for p in (2, 3, 5, 7, 11):
            expected[(-x_min) % p :: p] = 0

        np.testing.assert_array_equal(unpacked, expected)
        assert popcount_u64(words) == int(expected.sum())

        # Pack/unpack round-trip must be lossless.
        repacked = pack_mask_u64(expected)
        np.testing.assert_array_equal(repacked, words)


@pytest.mark.parametrize("k", [50, 100, 500, 2000])
def test_fast_tuple_deterministic_admissibility(k: int) -> None:
    """Every generated tuple across k in {50, 100, 500, 2000} must be 100% verified admissible."""
    res = compress_fast_tuple(k, polish_steps=25, seed=42)
    assert res.k == k
    assert len(res.best_tuple) == k
    assert res.best_tuple[0] == 0
    assert res.best_tuple[-1] == res.diameter
    assert res.admissible is True
    assert res.blocking_primes == []
    assert res.configs_swept >= 1
    assert res.polish_gain >= 0

    # Independent re-verification via verify_admissible_large_k.
    is_adm, blocking = verify_admissible_large_k(res.best_tuple)
    assert is_adm is True
    assert blocking == []


def test_incremental_tabu_polisher_hit_count_invariant() -> None:
    """Exact hit_count must match from-scratch recomputation element-for-element after EVERY swap."""
    k = 120
    sieve = FastBitpackedSutherlandSieve()
    state, _ = sieve.sweep_batch(k)
    primes_le_k = sieve.get_primes_up_to(k)

    polisher = IncrementalTabuPolisher(
        state=state,
        primes_le_k=primes_le_k,
        tabu_tenure=6,
        initial_temp=8.0,  # Encourage some accepted uphill/sideways moves too
        cooling_rate=0.95,
        seed=42,
    )
    assert polisher.verify_hit_count_invariant() is True

    candidates = polisher._select_candidate_prime_indices(20)
    temp = polisher.initial_temp
    for step in range(30):
        p_idx = candidates[step % len(candidates)]
        polisher.step_prime(p_idx, temperature=temp)
        temp *= polisher.cooling_rate

        # Element-for-element exact equality with from-scratch recomputation!
        recomputed = polisher.recompute_hit_count()
        np.testing.assert_array_equal(polisher.hit_count, recomputed)

        # Every zero of hit_count must avoid chosen_residue[i] mod primes[i].
        survivors = np.flatnonzero(polisher.hit_count == 0).astype(np.int64) + polisher.x_min
        assert survivors.size >= k

    result = polisher.polish(max_steps=10)
    assert result.admissible is True
    assert result.blocking_primes == []
    assert polisher.verify_hit_count_invariant() is True


@pytest.mark.parametrize("k", [500, 2000])
def test_fast_engine_matches_or_beats_baseline_diameter(k: int) -> None:
    """FastBitpackedSutherlandSieve + IncrementalTabuPolisher must match or beat baseline diameter."""
    baseline = LargeKTupleCompressor().compress(k)
    fast = compress_fast_tuple(k, polish_steps=35, seed=42)

    assert fast.admissible is True
    assert fast.blocking_primes == []
    assert fast.diameter <= baseline.diameter, (
        f"k={k}: fast diameter {fast.diameter} > baseline {baseline.diameter}"
    )


def test_fast_engine_handles_k_5000_cleanly() -> None:
    """Engine must handle k=5000 cleanly, quickly, and with 100% verified admissibility."""
    res = compress_fast_tuple(5000, polish_steps=15, extra_shifts=(0.0,), seed=42)
    assert res.k == 5000
    assert len(res.best_tuple) == 5000
    assert res.admissible is True
    assert res.blocking_primes == []
    assert res.diameter > 0


def test_sweep_fast_tuples_deterministic_json_and_markdown() -> None:
    """sweep_fast_tuples must be deterministic (seed=42) and emit valid JSON & Markdown."""
    bench1 = sweep_fast_tuples(
        k_values=(50, 100),
        seed=42,
        polish_steps=20,
        compare_baseline=True,
    )
    bench2 = sweep_fast_tuples(
        k_values=(50, 100),
        seed=42,
        polish_steps=20,
        compare_baseline=True,
    )

    assert isinstance(bench1, FastTupleBenchmark)
    assert bench1.all_admissible is True
    assert len(bench1.rows) == 2
    assert bench1.mean_speedup is not None and bench1.mean_speedup > 0.0

    # Deterministic diameters and swap counts across repeated runs with same seed.
    for r1, r2 in zip(bench1.rows, bench2.rows):
        assert r1.k == r2.k
        assert r1.fast_diameter == r2.fast_diameter
        assert r1.baseline_diameter == r2.baseline_diameter
        assert r1.diameter_gain == r2.diameter_gain
        assert r1.swaps_accepted == r2.swaps_accepted
        assert r1.fast_admissible is True

    # Valid JSON serialization via to_dict().
    payload = bench1.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["seed"] == 42
    assert decoded["k_values"] == [50, 100]
    assert decoded["all_admissible"] is True
    assert len(decoded["rows"]) == 2

    # Valid Markdown rendering via render_markdown().
    md = bench1.render_markdown()
    assert "# Phase 11 Fast Bit-Packed Sutherland & Tabu H(k) Benchmark" in md
    assert "| k | Fast H(k) | Baseline H(k) |" in md
    assert "| 50 |" in md
    assert "| 100 |" in md
