"""Phase 7 Workstream 2 tests: Large-k Sutherland/Engelsma Admissible Tuple Compressor."""

from __future__ import annotations

import time

import numpy as np
import pytest

from hl1_harness.large_k_tuples import (
    LargeKCompressionResult,
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.singular_series import is_admissible, primes_up_to


# ---------------------------------------------------------------------------
# 1. Fast Deterministic Large-k Admissibility Verifier
# ---------------------------------------------------------------------------


def test_verify_admissible_large_k_basic_cases() -> None:
    assert verify_admissible_large_k([]) == (False, [])
    assert verify_admissible_large_k([0, 2]) == (True, [])
    assert verify_admissible_large_k([0, 2, 6, 8, 12]) == (True, [])
    # Unsorted, negative, and duplicate values should be handled identically.
    assert verify_admissible_large_k([10, -2, 0, 4, 6, 0]) == (True, [])

    adm, blocking = verify_admissible_large_k([0, 1])
    assert adm is False
    assert blocking == [2]

    adm, blocking = verify_admissible_large_k([0, 2, 4])
    assert adm is False
    assert blocking == [3]

    adm, blocking = verify_admissible_large_k([0, 2, 4, 6, 8])
    assert adm is False
    assert blocking == [3, 5]


def test_verify_admissible_large_k_matches_reference_is_admissible() -> None:
    rng = np.random.default_rng(123)
    for k in (10, 50, 200):
        sample = rng.choice(k * 6, size=k, replace=False)
        fast_res = verify_admissible_large_k(sample)
        ref_res = is_admissible(sample.tolist())
        assert fast_res == ref_res


def test_verify_admissible_large_k_speed_30k() -> None:
    # 30,000 consecutive primes strictly > 30,000 are guaranteed admissible.
    ps = primes_up_to(450_000)
    idx = int(np.searchsorted(ps, 30_000, side="right"))
    tup = ps[idx : idx + 30_000]
    assert tup.size == 30_000

    t0 = time.perf_counter()
    admissible, blocking = verify_admissible_large_k(tup)
    elapsed = time.perf_counter() - t0

    assert admissible is True
    assert blocking == []
    assert elapsed < 1.5, f"Expected fast verification (<1.5s), took {elapsed:.3f}s"

    # Inserting 0 makes p=2 block (0 mod 2 and odd primes cover both residues).
    bad_tup = np.concatenate(([0], tup[:-1]))
    adm_bad, blocking_bad = verify_admissible_large_k(bad_tup)
    assert adm_bad is False
    assert 2 in blocking_bad


# ---------------------------------------------------------------------------
# 2. Strategy A & Strategy B at moderate k (k = 500, k = 2,000)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [500, 2_000])
def test_pruned_prime_window_and_sutherland_moderate_k(k: int) -> None:
    comp = LargeKTupleCompressor()

    res_a = comp.compress_pruned_prime_window(k)
    assert isinstance(res_a, LargeKCompressionResult)
    assert res_a.k == k
    assert res_a.admissible is True
    assert res_a.blocking_primes == []
    assert len(res_a.best_tuple) == k
    assert res_a.best_tuple[0] == 0
    assert res_a.best_tuple[-1] == res_a.diameter
    assert res_a.baseline_prime_window_diameter is not None
    assert res_a.diameter <= res_a.baseline_prime_window_diameter

    res_b_default = comp.compress_sutherland_sieve(k, x_min=0, window_margin=1.15)
    assert res_b_default.admissible is True
    assert res_b_default.blocking_primes == []
    assert len(res_b_default.best_tuple) == k
    assert res_b_default.best_tuple[0] == 0
    assert res_b_default.best_tuple[-1] == res_b_default.diameter

    res_b_centered = comp.compress_sutherland_sieve(k, centered=True, window_margin=1.10)
    assert res_b_centered.admissible is True
    assert res_b_centered.blocking_primes == []
    assert len(res_b_centered.best_tuple) == k

    res_unified = comp.compress(k)
    assert res_unified.admissible is True
    assert res_unified.blocking_primes == []
    assert len(res_unified.best_tuple) == k
    assert res_unified.diameter <= res_a.diameter
    assert res_unified.diameter < res_unified.baseline_prime_window_diameter

    d = res_unified.to_dict()
    assert d["k"] == k
    assert d["diameter"] == res_unified.diameter
    assert d["admissible"] is True


# ---------------------------------------------------------------------------
# 3. Large-k Flagship Benchmark: k = 29,158 (must strictly beat 343,360)
# ---------------------------------------------------------------------------


def test_compress_k_29158_beats_prime_window_343360() -> None:
    comp = LargeKTupleCompressor()
    res = comp.compress(29_158)

    assert res.k == 29_158
    assert res.admissible is True
    assert res.blocking_primes == []
    assert len(res.best_tuple) == 29_158
    assert res.best_tuple[0] == 0
    assert res.best_tuple[-1] == res.diameter

    # Independent deterministic verification.
    ok, blocking = verify_admissible_large_k(res.best_tuple)
    assert ok is True
    assert blocking == []

    # Strictly beats the unpruned consecutive prime window H(29,158) = 343,360.
    assert res.diameter < 343_360, (
        f"Expected diameter < 343,360, got {res.diameter} ({res.strategy})"
    )
