"""Phase 7: Large-k Sutherland/Engelsma Admissible Tuple Compressor.

Provides:
  1. `verify_admissible_large_k`: Fast deterministic vectorized NumPy admissibility
     verifier checking every prime p <= k (runs in < 0.5s even at k = 30,000).
  2. `LargeKTupleCompressor`: High-performance large-k admissible tuple compressor
     combining:
       - Strategy A: Pruned shifted prime windows starting well below the unpruned
         coupon-collector threshold.
       - Strategy B: Vectorized Sutherland / Schinzel-Sierpinski greedy
         residue-avoidance sieve (keeping large-factor composites and supporting
         symmetric/centered intervals).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from hl1_harness.singular_series import primes_up_to


@dataclass
class LargeKCompressionResult:
    """Certified result from `LargeKTupleCompressor`."""

    k: int
    diameter: int
    admissible: bool
    blocking_primes: list[int]
    best_tuple: list[int]
    strategy: str
    baseline_prime_window_diameter: int | None
    improvement_over_baseline: int | None
    stage_diameters: dict[str, int]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_nth_prime(n: int) -> int:
    """Safe upper bound for the n-th prime."""
    if n < 6:
        return 15
    ln_n = math.log(n)
    return int(n * (ln_n + math.log(ln_n) + 1.5)) + 64


def verify_admissible_large_k(
    h_tuple: Sequence[int] | np.ndarray,
) -> tuple[bool, list[int]]:
    """Deterministically verify admissibility of a k-tuple against every prime p <= k.

    Uses vectorized `np.bincount(arr % p, minlength=p)` for every prime p <= k,
    verifying in < 0.5s even for k = 30,000.

    Returns:
        (is_admissible, blocking_primes)
    """
    raw = np.asarray(h_tuple, dtype=np.int64).ravel()
    if raw.size == 0:
        return False, []

    arr = np.unique(raw)
    k = int(arr.size)
    if k == 0:
        return False, []

    # Shift to start at 0 (translation preserves admissibility mod every prime p)
    # and downcast to int32 when safe for ~2x faster modulo + bincount.
    shifted = arr - arr[0]
    if shifted[-1] <= np.iinfo(np.int32).max:
        work = shifted.astype(np.int32)
    else:
        work = shifted

    primes = primes_up_to(k)
    blocking: list[int] = []
    for p in primes:
        p_int = int(p)
        counts = np.bincount(work % p_int, minlength=p_int)
        if not np.any(counts == 0):
            blocking.append(p_int)

    return len(blocking) == 0, blocking


class LargeKTupleCompressor:
    """Large-k admissible tuple compressor for k in [2, 50_000+].

    Combines:
      - Strategy A (`compress_pruned_prime_window`): Shifted prime windows starting
        below the unpruned threshold with iterative blocking-prime pruning.
      - Strategy B (`compress_sutherland_sieve`): Vectorized Sutherland /
        Schinzel-Sierpinski greedy residue-avoidance sieve retaining rough
        composites and supporting centered symmetric intervals.
    """

    def __init__(self) -> None:
        self._prime_cache_limit: int = 0
        self._prime_cache: np.ndarray = np.empty(0, dtype=np.int64)

    def _get_primes_up_to(self, limit: int) -> np.ndarray:
        if limit > self._prime_cache_limit:
            self._prime_cache = primes_up_to(limit)
            self._prime_cache_limit = limit
            return self._prime_cache
        idx = int(np.searchsorted(self._prime_cache, limit, side="right"))
        return self._prime_cache[:idx]

    def _estimate_target_width(self, k: int) -> int:
        """Estimate a reasonable initial diameter for a k-tuple."""
        if k <= 4:
            return max(12, 4 * k)
        ln_k = math.log(k)
        return int(k * (ln_k + math.log(max(2.0, ln_k)) + 0.5)) + 64

    def _primes_at_least_count(self, needed_count: int) -> np.ndarray:
        bound = max(128, _estimate_nth_prime(needed_count + 64))
        ps = self._get_primes_up_to(bound)
        while ps.size < needed_count:
            bound = int(bound * 1.5) + 512
            ps = self._get_primes_up_to(bound)
        return ps

    def _consecutive_prime_window_baseline(self, k: int) -> int:
        """Diameter of the first k consecutive primes strictly greater than k."""
        pi_k_est = max(4, int(k / max(1.0, math.log(k + 2)) * 1.3) + 16)
        ps = self._primes_at_least_count(pi_k_est + k + 32)
        idx = int(np.searchsorted(ps, k, side="right"))
        while ps.size < idx + k:
            ps = self._primes_at_least_count(ps.size + k)
            idx = int(np.searchsorted(ps, k, side="right"))
        return int(ps[idx + k - 1] - ps[idx])

    # ------------------------------------------------------------------
    # Strategy A: Pruned Shifted Prime Window
    # ------------------------------------------------------------------

    def compress_pruned_prime_window(
        self,
        k: int,
        start_p_candidates: Sequence[int] | None = None,
    ) -> LargeKCompressionResult:
        """Strategy A: Pruned shifted prime window.

        Starts a prime window at candidate primes p0 << k, iteratively removes any
        blocking prime q in [p0, k] (eliminating residue 0 mod q permanently), and
        appends the next available primes to maintain exact size k.
        """
        if k < 2:
            raise ValueError("k must be >= 2.")
        t0 = time.perf_counter()

        if start_p_candidates is None:
            scale = k / max(1.0, math.log(k + 2.0))
            fracs = (0.15, 0.30, 0.50, 0.70, 0.90, 1.10, 1.35, 1.65, 2.00, 2.40)
            cands = sorted(
                {max(2, min(k + 1, int(scale * f))) for f in fracs} | {k + 1}
            )
        else:
            cands = sorted({max(2, int(p0)) for p0 in start_p_candidates})

        max_p0 = max(cands)
        pi_max_est = max(16, int(max_p0 / max(1.0, math.log(max_p0 + 2.0)) * 1.35) + 32)
        extra_buffer = max(512, int(k / max(1.0, math.log(k + 2.0)) * 1.5) + 128)
        all_primes = self._primes_at_least_count(pi_max_est + k + extra_buffer)

        idx_gt_k = int(np.searchsorted(all_primes, k, side="right"))
        baseline_diam = int(all_primes[idx_gt_k + k - 1] - all_primes[idx_gt_k])

        best_diam = 10**18
        best_tuple_arr: np.ndarray | None = None
        best_p0 = cands[-1]
        best_pruned_count = 0

        for p0 in cands:
            idx0 = int(np.searchsorted(all_primes, p0, side="left"))
            if idx0 + k >= all_primes.size:
                all_primes = self._primes_at_least_count(idx0 + k + extra_buffer)
                idx_gt_k = int(np.searchsorted(all_primes, k, side="right"))

            window = all_primes[idx0 : idx0 + k].copy()
            next_idx = idx0 + k
            # Only primes q with p0 <= q <= k that are currently in `window` can block.
            active_check = all_primes[idx0 : min(idx_gt_k, idx0 + k)].copy()
            total_pruned = 0

            while active_check.size > 0:
                if window[-1] <= np.iinfo(np.int32).max:
                    work = window.astype(np.int32)
                else:
                    work = window

                blocking_list: list[int] = []
                for q in active_check:
                    q_int = int(q)
                    counts = np.bincount(work % q_int, minlength=q_int)
                    if not np.any(counts == 0):
                        blocking_list.append(q_int)

                if not blocking_list:
                    break

                blocking_arr = np.asarray(blocking_list, dtype=np.int64)
                n_drop = int(blocking_arr.size)
                total_pruned += n_drop

                # Remove blocking primes from both window and active_check.
                # Removing q eliminates the unique 0 (mod q) element permanently.
                pos_win = np.searchsorted(window, blocking_arr)
                keep_win = np.ones(window.size, dtype=bool)
                keep_win[pos_win] = False

                pos_chk = np.searchsorted(active_check, blocking_arr)
                keep_chk = np.ones(active_check.size, dtype=bool)
                keep_chk[pos_chk] = False
                active_check = active_check[keep_chk]

                if next_idx + n_drop > all_primes.size:
                    all_primes = self._primes_at_least_count(
                        next_idx + n_drop + extra_buffer
                    )

                additions = all_primes[next_idx : next_idx + n_drop]
                next_idx += n_drop
                window = np.concatenate((window[keep_win], additions))

            diam = int(window[-1] - window[0])
            if diam < best_diam:
                best_diam = diam
                best_tuple_arr = window - window[0]
                best_p0 = p0
                best_pruned_count = total_pruned

        assert best_tuple_arr is not None
        admissible, blocking = verify_admissible_large_k(best_tuple_arr)
        elapsed = time.perf_counter() - t0
        return LargeKCompressionResult(
            k=k,
            diameter=best_diam,
            admissible=admissible,
            blocking_primes=blocking,
            best_tuple=best_tuple_arr.tolist(),
            strategy=f"pruned_prime_window(p0={best_p0}, pruned={best_pruned_count})",
            baseline_prime_window_diameter=baseline_diam,
            improvement_over_baseline=baseline_diam - best_diam,
            stage_diameters={"pruned_prime_window": best_diam},
            elapsed_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Strategy B: Sutherland / Schinzel-Sierpinski Greedy Sieve
    # ------------------------------------------------------------------

    def _run_sutherland_single(
        self,
        k: int,
        width: int,
        x_min: int,
        prime_cutoff: int,
        primes_le_k: np.ndarray,
    ) -> tuple[int, np.ndarray] | None:
        """Run one vectorized Sutherland sieve pass on [x_min, x_min + width].

        For primes p <= prime_cutoff, sieves out n == 0 (mod p) via boolean slice
        assignment (aligning all small primes at 0, which sits at the center when
        x_min = -width // 2).
        For primes prime_cutoff < p <= k, uses vectorized `np.bincount(arr % p)`
        to greedily remove the residue class with the fewest current survivors
        (skipping any prime that already has an empty residue class).
        """
        mask = np.ones(width + 1, dtype=bool)
        cutoff_idx = int(np.searchsorted(primes_le_k, prime_cutoff, side="right"))

        # Phase 1: Fixed residue 0 (mod p) for p <= prime_cutoff.
        for i in range(cutoff_idx):
            p = int(primes_le_k[i])
            start = (-x_min) % p
            mask[start::p] = False

        # Extract surviving integers in [x_min, x_min + width].
        if abs(x_min) + width + 1 <= np.iinfo(np.int32).max:
            arr = np.flatnonzero(mask).astype(np.int32) + np.int32(x_min)
        else:
            arr = np.flatnonzero(mask).astype(np.int64) + np.int64(x_min)

        if arr.size < k:
            return None

        # Phase 2: Vectorized greedy minimum-hit residue removal for p > prime_cutoff.
        for i in range(cutoff_idx, int(primes_le_k.size)):
            p = int(primes_le_k[i])
            rem = arr % p
            counts = np.bincount(rem, minlength=p)
            best_r = int(np.argmin(counts))
            min_hits = int(counts[best_r])
            if min_hits == 0:
                continue
            arr = arr[rem != best_r]
            if arr.size < k:
                return None

        # Scan all contiguous windows of k survivors for minimum diameter.
        diffs = arr[k - 1 :] - arr[: arr.size - k + 1]
        best_idx = int(np.argmin(diffs))
        best_win = arr[best_idx : best_idx + k]
        normalized = (best_win - best_win[0]).astype(np.int64)
        diam = int(normalized[-1])
        return diam, normalized

    def compress_sutherland_sieve(
        self,
        k: int,
        x_min: int = 0,
        window_margin: float = 1.15,
        prime_cutoff: int | None = None,
        *,
        centered: bool = False,
        window_width: int | None = None,
    ) -> LargeKCompressionResult:
        """Strategy B: Sutherland / Schinzel-Sierpinski greedy residue-avoidance sieve.

        Initializes a survivor interval of length W (auto-expanded if too narrow to
        yield k survivors), sieves primes p <= prime_cutoff at residue 0 (mod p),
        and greedily removes the minimum-multiplicity residue class for every
        remaining prime p <= k. Scans all contiguous k-windows and deterministically
        verifies admissibility.
        """
        if k < 2:
            raise ValueError("k must be >= 2.")
        if window_margin <= 0:
            raise ValueError("window_margin must be > 0.")

        t0 = time.perf_counter()
        primes_le_k = self._get_primes_up_to(k)

        if prime_cutoff is None:
            # Default: pure greedy when uncentered, or light central alignment when centered.
            cutoff = max(0, int(k / max(1.0, math.log(k + 2.0)) * 0.5)) if centered else 0
        else:
            cutoff = max(0, int(prime_cutoff))

        if window_width is not None:
            width = max(2 * k, int(window_width))
        else:
            est = self._estimate_target_width(k)
            width = max(2 * k, int(est * window_margin))

        result: tuple[int, np.ndarray] | None = None
        used_x_min = -(width // 2) if centered else int(x_min)

        for _ in range(8):
            used_x_min = -(width // 2) if centered else int(x_min)
            result = self._run_sutherland_single(
                k=k,
                width=width,
                x_min=used_x_min,
                prime_cutoff=cutoff,
                primes_le_k=primes_le_k,
            )
            if result is not None:
                break
            width = int(width * 1.15) + max(64, k // 10)

        if result is None:
            raise RuntimeError(
                f"Sutherland sieve failed to find {k} survivors even at width={width}."
            )

        diam, best_tuple_arr = result
        admissible, blocking = verify_admissible_large_k(best_tuple_arr)
        baseline_diam = self._consecutive_prime_window_baseline(k)
        elapsed = time.perf_counter() - t0
        return LargeKCompressionResult(
            k=k,
            diameter=diam,
            admissible=admissible,
            blocking_primes=blocking,
            best_tuple=best_tuple_arr.tolist(),
            strategy=(
                f"sutherland_sieve(x_min={used_x_min}, W={width}, "
                f"cutoff={cutoff}, centered={centered})"
            ),
            baseline_prime_window_diameter=baseline_diam,
            improvement_over_baseline=baseline_diam - diam,
            stage_diameters={"sutherland_sieve": diam},
            elapsed_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Unified Compressor
    # ------------------------------------------------------------------

    def compress(self, k: int) -> LargeKCompressionResult:
        """Run Strategy A + multi-seed Strategy B and return the narrowest certified k-tuple."""
        if k < 2:
            raise ValueError("k must be >= 2.")

        t0 = time.perf_counter()
        primes_le_k = self._get_primes_up_to(k)
        stage_diams: dict[str, int] = {}

        # Strategy A: Pruned shifted prime window.
        res_a = self.compress_pruned_prime_window(k)
        baseline_diam = res_a.baseline_prime_window_diameter
        stage_diams["pruned_prime_window"] = res_a.diameter

        best_diam = res_a.diameter
        best_tuple_arr = np.asarray(res_a.best_tuple, dtype=np.int64)
        best_strategy = res_a.strategy

        # Strategy B: Multi-seed Sutherland / Schinzel-Sierpinski sieve.
        # Centered intervals [-W/2, W/2] capture both +p and -p plus rough composites,
        # giving substantially higher density than [0, W].
        scale = k / max(1.0, math.log(k + 2.0))
        cutoff_candidates = sorted(
            {
                0,
                max(2, int(scale * 0.20)),
                max(2, int(scale * 0.45)),
                max(2, int(scale * 0.80)),
                max(2, int(scale * 1.25)),
            }
        )

        # Initial width slightly above res_a.diameter so centered sieve has plenty of survivors.
        init_width = max(2 * k, int(res_a.diameter * 1.04))
        suth_best_diam = 10**18
        best_cutoff = 0

        # Pass 1: Sweep prime_cutoff on centered interval [-W/2, W/2].
        for cutoff in cutoff_candidates:
            res = self._run_sutherland_single(
                k=k,
                width=init_width,
                x_min=-(init_width // 2),
                prime_cutoff=cutoff,
                primes_le_k=primes_le_k,
            )
            if res is None:
                # Retry slightly wider if needed.
                wider = int(init_width * 1.15) + 64
                res = self._run_sutherland_single(
                    k=k,
                    width=wider,
                    x_min=-(wider // 2),
                    prime_cutoff=cutoff,
                    primes_le_k=primes_le_k,
                )
            if res is not None:
                d, arr = res
                if d < suth_best_diam:
                    suth_best_diam = d
                    best_cutoff = cutoff
                if d < best_diam:
                    best_diam = d
                    best_tuple_arr = arr
                    best_strategy = (
                        f"sutherland_sieve(centered, W={init_width}, cutoff={cutoff})"
                    )

        # Pass 2: Also try uncentered [0, W] pure greedy (often strong for smaller k).
        res_uncentered = self._run_sutherland_single(
            k=k,
            width=init_width,
            x_min=0,
            prime_cutoff=0,
            primes_le_k=primes_le_k,
        )
        if res_uncentered is not None:
            d, arr = res_uncentered
            if d < suth_best_diam:
                suth_best_diam = d
            if d < best_diam:
                best_diam = d
                best_tuple_arr = arr
                best_strategy = f"sutherland_sieve(x_min=0, W={init_width}, cutoff=0)"

        # Pass 3: Adaptive width tightening around the best centered diameter.
        # Optimizing greedy choices on a tighter interval tailored to the target width
        # focuses survivor retention inside the final window.
        if suth_best_diam < 10**18:
            tight_cutoffs = sorted(
                {
                    best_cutoff,
                    max(0, int(best_cutoff * 0.75)),
                    int(best_cutoff * 1.25),
                }
            )
            for mult in (1.03, 1.005, 0.99, 0.975):
                w_tight = max(2 * k, int(best_diam * mult))
                for cutoff in tight_cutoffs:
                    res = self._run_sutherland_single(
                        k=k,
                        width=w_tight,
                        x_min=-(w_tight // 2),
                        prime_cutoff=cutoff,
                        primes_le_k=primes_le_k,
                    )
                    if res is not None:
                        d, arr = res
                        if d < suth_best_diam:
                            suth_best_diam = d
                        if d < best_diam:
                            best_diam = d
                            best_tuple_arr = arr
                            best_strategy = (
                                f"sutherland_sieve(centered_tight, W={w_tight}, cutoff={cutoff})"
                            )

        if suth_best_diam < 10**18:
            stage_diams["sutherland_sieve"] = suth_best_diam

        admissible, blocking = verify_admissible_large_k(best_tuple_arr)
        elapsed = time.perf_counter() - t0
        return LargeKCompressionResult(
            k=k,
            diameter=best_diam,
            admissible=admissible,
            blocking_primes=blocking,
            best_tuple=best_tuple_arr.tolist(),
            strategy=best_strategy,
            baseline_prime_window_diameter=baseline_diam,
            improvement_over_baseline=(
                (baseline_diam - best_diam) if baseline_diam is not None else None
            ),
            stage_diameters=stage_diams,
            elapsed_seconds=elapsed,
        )
