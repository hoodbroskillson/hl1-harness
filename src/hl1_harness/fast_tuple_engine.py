"""Phase 11 Workstream 3 ("KAIOKEN x100"): Bit-Packed uint64 Vectorized Sutherland & Engelsma H(k) Engine.

Pure-NumPy high-speed admissible k-tuple engine (zero external dependencies beyond NumPy):
  1. `FastBitpackedSutherlandSieve`:
     - Precomputed bit-packed `np.uint64` small-prime wheel ({2, 3, 5, 7, 11}, exact
       64-bit word period of 1,155 `uint64` words = 73,920 bits) with bitwise `&`
       and `uint64` LUT popcount.
     - Incremental multi-cutoff & multi-offset batch sweeping across `(W, x_min, cutoff)`
       configurations so small primes are sieved only once per `(W, x_min)` window.
  2. `IncrementalTabuPolisher`:
     - Maintains exact `hit_count[idx]` (number of sieving primes p <= k hitting position
       `x_min + idx`) and `chosen_residue[p]`.
     - Performs fast vectorized strided O(W/p)-slice updates (`hit_count[old_start::p] -= 1`,
       `hit_count[new_start::p] += 1`) with tabu memory (preventing cycling) and
       simulated annealing acceptance to escape local minima.
     - Always verifies the final tuple 100% deterministically via `verify_admissible_large_k`.
  3. `sweep_fast_tuples` & `FastTupleBenchmark`:
     - Multi-k benchmark and record sweeper comparing `FastBitpackedSutherlandSieve` +
       `IncrementalTabuPolisher` against baseline `LargeKTupleCompressor` on both
       wall-clock speedup (`speedup_factor`) and diameter improvement (`diameter_gain`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from hl1_harness.large_k_tuples import (
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.singular_series import primes_up_to


# ---------------------------------------------------------------------------
# Bit-Packed uint64 Utilities & Precomputed Small-Prime Wheel
# ---------------------------------------------------------------------------

# 256-entry lookup table for fast vectorized uint64 popcount via byte view.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Small-prime wheel: primes (2, 3, 5, 7, 11) have product M = 2310.
# lcm(2310, 64) = 73,920 bits = 1,155 exact uint64 words (~9.2 KB, fits in L1 cache).
_WHEEL_PRIMES = (2, 3, 5, 7, 11)
_WHEEL_PERIOD = 2310
_WHEEL_BIT_PERIOD = 73920  # lcm(2310, 64)
_WHEEL_WORD_PERIOD = _WHEEL_BIT_PERIOD // 64  # 1155


def _build_wheel_u64() -> tuple[np.ndarray, np.ndarray]:
    """Build the periodic alive mask for primes {2, 3, 5, 7, 11} in uint8 and bit-packed uint64."""
    base_u8 = np.ones(_WHEEL_BIT_PERIOD, dtype=np.uint8)
    for p in _WHEEL_PRIMES:
        base_u8[0::p] = 0
    # Pack 8 bits per byte (little-endian bit order) and view as uint64 words.
    packed_u64 = np.packbits(base_u8, bitorder="little").view(np.uint64).copy()
    return base_u8[:_WHEEL_PERIOD].copy(), packed_u64


_WHEEL_U8, _WHEEL_U64 = _build_wheel_u64()


def pack_mask_u64(alive: np.ndarray) -> np.ndarray:
    """Pack a 1D boolean/uint8 alive mask into bit-packed np.uint64 words."""
    n = int(alive.size)
    n_words = (n + 63) // 64
    pad = n_words * 64 - n
    u8 = alive.astype(np.uint8, copy=False)
    if pad:
        u8 = np.concatenate((u8, np.zeros(pad, dtype=np.uint8)))
    return np.packbits(u8, bitorder="little").view(np.uint64)


def unpack_mask_u64(words: np.ndarray, length: int) -> np.ndarray:
    """Unpack bit-packed np.uint64 words into a 1D np.uint8 (0/1) mask of given length."""
    return np.unpackbits(words.view(np.uint8), bitorder="little")[:length]


def popcount_u64(words: np.ndarray) -> int:
    """Fast pure-NumPy popcount over a 1D array of np.uint64 words."""
    if words.size == 0:
        return 0
    return int(_POPCOUNT_LUT[words.view(np.uint8)].sum(dtype=np.int64))


def tile_wheel_u64(length: int, x_min: int) -> np.ndarray:
    """Generate a bit-packed np.uint64 alive mask for [x_min, x_min + length - 1]
    avoiding residue 0 (mod p) for all p in {2, 3, 5, 7, 11}.

    Uses bit-shifted uint64 word tiling with zero per-prime Python loops.
    """
    n_words = (length + 63) // 64
    bit_offset = x_min % _WHEEL_BIT_PERIOD
    word_shift = bit_offset >> 6
    intra_shift = bit_offset & 63

    # Need n_words + 1 source words when intra_shift > 0 to combine across word boundaries.
    need_words = n_words + (1 if intra_shift else 0)
    reps = (word_shift + need_words + _WHEEL_WORD_PERIOD - 1) // _WHEEL_WORD_PERIOD
    tiled = np.tile(_WHEEL_U64, reps)
    window = tiled[word_shift : word_shift + need_words]

    if intra_shift == 0:
        out = window[:n_words].copy()
    else:
        lo = window[:-1] >> np.uint64(intra_shift)
        hi = window[1:] << np.uint64(64 - intra_shift)
        out = lo | hi

    # Clear trailing padding bits beyond `length`.
    rem_bits = length & 63
    if rem_bits:
        tail_mask = (np.uint64(1) << np.uint64(rem_bits)) - np.uint64(1)
        out[-1] &= tail_mask
    return out


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class SieveState:
    """Exact sieve state for a window [x_min, x_min + width] ready for incremental polishing."""

    k: int
    width: int
    x_min: int
    cutoff: int
    diameter: int
    best_tuple: np.ndarray  # normalized to start at 0, dtype=int64
    chosen_residue: np.ndarray  # avoided residue mod primes_le_k[i], dtype=int32
    win_start: int  # unshifted start integer of best k-window
    win_end: int  # unshifted end integer of best k-window


@dataclass
class FastTupleResult:
    """Deterministically verified admissible k-tuple from the Phase 11 fast engine."""

    k: int
    diameter: int
    admissible: bool
    blocking_primes: list[int]
    best_tuple: list[int]
    strategy: str
    sieve_diameter: int
    polish_gain: int
    swaps_evaluated: int
    swaps_accepted: int
    configs_swept: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FastTupleComparisonRow:
    """Single-k benchmark comparison row between fast engine and baseline compressor."""

    k: int
    fast_diameter: int
    baseline_diameter: int | None
    diameter_gain: int | None
    fast_seconds: float
    baseline_seconds: float | None
    speedup_factor: float | None
    fast_admissible: bool
    baseline_admissible: bool | None
    swaps_accepted: int
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FastTupleBenchmark:
    """Multi-k benchmark report comparing fast bit-packed engine against baseline."""

    seed: int
    k_values: list[int]
    rows: list[FastTupleComparisonRow]
    mean_speedup: float | None
    total_diameter_gain: int
    all_admissible: bool
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "k_values": list(self.k_values),
            "rows": [r.to_dict() for r in self.rows],
            "mean_speedup": self.mean_speedup,
            "total_diameter_gain": self.total_diameter_gain,
            "all_admissible": self.all_admissible,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        lines = [
            "# Phase 11 Fast Bit-Packed Sutherland & Tabu H(k) Benchmark",
            "",
            f"- **Seed**: `{self.seed}`",
            f"- **All Admissible (100% Verified)**: `{self.all_admissible}`",
            f"- **Total Diameter Gain vs Baseline**: `{self.total_diameter_gain:+d}`",
        ]
        if self.mean_speedup is not None:
            lines.append(f"- **Mean Speedup Factor**: `{self.mean_speedup:.2f}x`")
        lines.extend(
            [
                f"- **Total Benchmark Time**: `{self.elapsed_seconds:.3f}s`",
                "",
                "| k | Fast H(k) | Baseline H(k) | Gain | Fast (s) | Base (s) | Speedup | Swaps | Admissible |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for r in self.rows:
            base_d = str(r.baseline_diameter) if r.baseline_diameter is not None else "—"
            gain_s = f"{r.diameter_gain:+d}" if r.diameter_gain is not None else "—"
            base_t = f"{r.baseline_seconds:.4f}" if r.baseline_seconds is not None else "—"
            spd_s = f"{r.speedup_factor:.2f}x" if r.speedup_factor is not None else "—"
            adm_s = "YES" if r.fast_admissible else "NO"
            lines.append(
                f"| {r.k} | {r.fast_diameter} | {base_d} | {gain_s} | "
                f"{r.fast_seconds:.4f} | {base_t} | {spd_s} | {r.swaps_accepted} | {adm_s} |"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Bit-Packed Vectorized Sutherland Sieve
# ---------------------------------------------------------------------------


class FastBitpackedSutherlandSieve:
    """High-speed pure-NumPy bit-packed uint64 Sutherland residue-avoidance sieve.

    Features:
      - Precomputed bit-packed `uint64` wheel for primes {2, 3, 5, 7, 11}.
      - Incremental multi-cutoff sweeping per `(W, x_min)` window (small primes
        are sieved only once across all cutoffs in a batch).
      - Multi-offset & adaptive-width batch sweeping to minimize sliding k-window
        diameter `h_{i+k-1} - h_i`.
    """

    def __init__(self) -> None:
        self._prime_cache_limit: int = 0
        self._prime_cache: np.ndarray = np.empty(0, dtype=np.int64)

    def get_primes_up_to(self, limit: int) -> np.ndarray:
        """Cached primes <= limit."""
        if limit > self._prime_cache_limit:
            self._prime_cache = primes_up_to(limit)
            self._prime_cache_limit = limit
            return self._prime_cache
        idx = int(np.searchsorted(self._prime_cache, limit, side="right"))
        return self._prime_cache[:idx]

    @staticmethod
    def estimate_initial_width(k: int) -> int:
        """Tight asymptotic initial width estimate W_0(k) slightly above optimal H(k)."""
        if k <= 4:
            return max(16, 5 * k)
        if k <= 20:
            return max(48, int(k * (math.log(k) + 2.2)) + 24)
        ln_k = math.log(k)
        ln_ln_k = math.log(max(2.0, ln_k))
        # Engelsma/Sutherland scaling: H(k) ~ k * (ln k + ln ln k - 1).
        # Add a modest margin (+0.25) so centered sieve comfortably yields >= k survivors.
        return max(2 * k, int(k * (ln_k + ln_ln_k + 0.25)) + 64)

    def _finish_greedy_phase(
        self,
        k: int,
        width: int,
        x_min: int,
        cutoff: int,
        cutoff_idx: int,
        arr: np.ndarray,
        primes_le_k: np.ndarray,
    ) -> SieveState | None:
        """Run Phase 2 vectorized greedy minimum-hit residue removal for primes > cutoff."""
        if arr.size < k:
            return None

        n_primes = int(primes_le_k.size)
        chosen = np.zeros(n_primes, dtype=np.int32)

        for i in range(cutoff_idx, n_primes):
            p = int(primes_le_k[i])
            rem = arr % p
            counts = np.bincount(rem, minlength=p)
            best_r = int(np.argmin(counts))
            chosen[i] = best_r
            min_hits = int(counts[best_r])
            if min_hits == 0:
                continue
            if arr.size - min_hits < k:
                return None
            arr = arr[rem != best_r]

        diffs = arr[k - 1 :] - arr[: arr.size - k + 1]
        best_idx = int(np.argmin(diffs))
        best_win = arr[best_idx : best_idx + k]
        normalized = (best_win - best_win[0]).astype(np.int64)
        diam = int(normalized[-1])
        return SieveState(
            k=k,
            width=width,
            x_min=x_min,
            cutoff=cutoff,
            diameter=diam,
            best_tuple=normalized,
            chosen_residue=chosen,
            win_start=int(best_win[0]),
            win_end=int(best_win[-1]),
        )

    def sweep_cutoffs_incremental(
        self,
        k: int,
        width: int,
        x_min: int,
        cutoffs: Sequence[int],
        primes_le_k: np.ndarray | None = None,
    ) -> tuple[SieveState | None, int]:
        """Sweep a batch of cutoffs on a fixed window `[x_min, x_min + width]` incrementally.

        Advances the alive mask monotonically across sorted cutoffs so each fixed-0
        prime is sieved at most once. Uses the bit-packed `uint64` wheel for
        {2, 3, 5, 7, 11} whenever a cutoff >= 11 is reached.

        Returns `(best_state, configs_evaluated)`.
        """
        if primes_le_k is None:
            primes_le_k = self.get_primes_up_to(k)

        sorted_cutoffs = sorted({max(0, int(c)) for c in cutoffs})
        length = width + 1
        use_int32 = abs(x_min) + width + 1 <= np.iinfo(np.int32).max

        # Decide whether we can initialize straight from the bit-packed uint64 wheel.
        wheel_used = False
        if sorted_cutoffs and sorted_cutoffs[0] >= 11:
            wheel_u64 = tile_wheel_u64(length, x_min)
            # Fast uint64 popcount pre-check before unpacking!
            if popcount_u64(wheel_u64) < k:
                return None, len(sorted_cutoffs)
            alive_u8 = unpack_mask_u64(wheel_u64, length)
            prev_idx = int(np.searchsorted(primes_le_k, 11, side="right"))
            wheel_used = True
        else:
            alive_u8 = np.ones(length, dtype=np.uint8)
            prev_idx = 0

        best_state: SieveState | None = None
        evaluated = 0

        for cutoff in sorted_cutoffs:
            evaluated += 1
            cutoff_idx = int(np.searchsorted(primes_le_k, cutoff, side="right"))

            # If transitioning across the wheel threshold from cutoff=0, apply wheel via uint64 &!
            if not wheel_used and prev_idx == 0 and cutoff >= 11:
                wheel_u64 = tile_wheel_u64(length, x_min)
                if popcount_u64(wheel_u64) < k:
                    break
                alive_u8 = unpack_mask_u64(wheel_u64, length)
                prev_idx = int(np.searchsorted(primes_le_k, 11, side="right"))
                wheel_used = True

            # Incrementally sieve only new primes in [prev_idx, cutoff_idx).
            for i in range(prev_idx, cutoff_idx):
                p = int(primes_le_k[i])
                start = (-x_min) % p
                alive_u8[start::p] = 0
            prev_idx = cutoff_idx

            offsets = np.flatnonzero(alive_u8)
            if offsets.size < k:
                # Larger cutoffs only remove more elements, so we can break early!
                break

            if use_int32:
                arr = offsets.astype(np.int32) + np.int32(x_min)
            else:
                arr = offsets.astype(np.int64) + np.int64(x_min)

            state = self._finish_greedy_phase(
                k=k,
                width=width,
                x_min=x_min,
                cutoff=cutoff,
                cutoff_idx=cutoff_idx,
                arr=arr,
                primes_le_k=primes_le_k,
            )
            if state is not None:
                if best_state is None or state.diameter < best_state.diameter:
                    best_state = state

        return best_state, evaluated

    def run_single(
        self,
        k: int,
        width: int,
        x_min: int,
        cutoff: int,
        primes_le_k: np.ndarray | None = None,
    ) -> SieveState | None:
        """Run a single bit-packed Sutherland sieve pass on `[x_min, x_min + width]`."""
        state, _ = self.sweep_cutoffs_incremental(
            k=k,
            width=width,
            x_min=x_min,
            cutoffs=(cutoff,),
            primes_le_k=primes_le_k,
        )
        return state

    def sweep_batch(
        self,
        k: int,
        *,
        width_override: int | None = None,
        extra_shifts: Sequence[float] = (-0.01, 0.0, 0.01),
    ) -> tuple[SieveState, int]:
        """Multi-offset & multi-cutoff batch sweep for k-tuple diameter minimization.

        Stage 1: Incremental multi-cutoff sweep on centered `[-W/2, W/2]` (plus uncentered
                 `[0, W]` for smaller k) with auto-expansion if initial width is too narrow.
        Stage 2: Adaptive tight-width & multi-offset refinement around the best Stage 1
                 `(diameter, cutoff)`.

        Returns `(best_state, total_configs_swept)`.
        """
        if k < 2:
            raise ValueError("k must be >= 2.")

        primes_le_k = self.get_primes_up_to(k)
        scale = k / max(1.0, math.log(k + 2.0))
        if k < 100:
            init_cutoffs = sorted(
                {
                    0,
                    max(2, int(scale * 0.25)),
                    max(2, int(scale * 0.55)),
                    max(2, int(scale * 0.95)),
                }
            )
        else:
            # Start at >= 11 so the bit-packed uint64 wheel {2,3,5,7,11} applies immediately.
            init_cutoffs = sorted(
                {
                    max(11, int(scale * 0.22)),
                    max(11, int(scale * 0.45)),
                    max(11, int(scale * 0.80)),
                    max(11, int(scale * 1.15)),
                }
            )

        width = (
            max(2 * k, int(width_override))
            if width_override is not None
            else self.estimate_initial_width(k)
        )

        best_state: SieveState | None = None
        total_swept = 0

        # Stage 1: Centered incremental cutoff sweep (with auto-expansion safeguard).
        for _attempt in range(6):
            st, n_eval = self.sweep_cutoffs_incremental(
                k=k,
                width=width,
                x_min=-(width // 2),
                cutoffs=init_cutoffs,
                primes_le_k=primes_le_k,
            )
            total_swept += n_eval
            if st is not None:
                best_state = st
                break
            width = int(width * 1.15) + max(64, k // 10)

        # For small k <= 150, also check uncentered [0, W] pure greedy.
        if k <= 150:
            st_unc, n_eval_unc = self.sweep_cutoffs_incremental(
                k=k,
                width=width,
                x_min=0,
                cutoffs=(0,),
                primes_le_k=primes_le_k,
            )
            total_swept += n_eval_unc
            if st_unc is not None and (best_state is None or st_unc.diameter < best_state.diameter):
                best_state = st_unc

        if best_state is None:
            raise RuntimeError(
                f"FastBitpackedSutherlandSieve failed to find {k} survivors even at width={width}."
            )

        # Stage 2: Tight-width & multi-offset refinement around best Stage 1 configuration.
        best_cutoff = best_state.cutoff
        tight_cutoffs = sorted(
            {
                best_cutoff,
                max(11 if k >= 100 else 0, int(best_cutoff * 0.80)),
            }
        )
        base_diam = best_state.diameter
        tight_mults = (1.005, 0.985)

        for mult in tight_mults:
            w_tight = max(2 * k, int(base_diam * mult))
            for shift_frac in extra_shifts:
                x_min = -(w_tight // 2) + int(w_tight * shift_frac)
                st_t, n_eval_t = self.sweep_cutoffs_incremental(
                    k=k,
                    width=w_tight,
                    x_min=x_min,
                    cutoffs=tight_cutoffs,
                    primes_le_k=primes_le_k,
                )
                total_swept += n_eval_t
                if st_t is not None and st_t.diameter < best_state.diameter:
                    best_state = st_t

        return best_state, total_swept


# ---------------------------------------------------------------------------
# 2. O(1)-Delta Incremental Tabu / Simulated-Annealing Residue-Swap Polisher
# ---------------------------------------------------------------------------


class IncrementalTabuPolisher:
    """Exact `hit_count` incremental tabu + simulated annealing residue-swap polisher.

    Maintains the exact invariant:
        hit_count[idx] == sum_{i=0}^{pi(k)-1} [(x_min + idx) % primes[i] == chosen_residue[i]]
    at every step using vectorized strided updates:
        hit_count[old_start::p] -= 1
        hit_count[new_start::p] += 1

    Because `hit_count[idx] == 0` iff `x_min + idx` avoids `chosen_residue[i] (mod primes[i])`
    for all primes `p <= k`, every k-element subset of zeros is guaranteed admissible.
    """

    def __init__(
        self,
        state: SieveState,
        primes_le_k: np.ndarray,
        *,
        tabu_tenure: int = 12,
        initial_temp: float = 4.0,
        cooling_rate: float = 0.96,
        top_alt_residues: int = 4,
        seed: int = 42,
    ) -> None:
        self.k = int(state.k)
        self.width = int(state.width)
        self.x_min = int(state.x_min)
        self.cutoff = int(state.cutoff)
        self.primes = np.asarray(primes_le_k, dtype=np.int64)
        self.n_primes = int(self.primes.size)
        self.chosen_residue = state.chosen_residue.astype(np.int32, copy=True)

        self.tabu_tenure = max(1, int(tabu_tenure))
        self.initial_temp = max(0.0, float(initial_temp))
        self.cooling_rate = float(cooling_rate)
        self.top_alt_residues = max(1, int(top_alt_residues))
        self.rng = np.random.default_rng(seed)

        # Build initial exact hit_count array.
        self.hit_count = self.recompute_hit_count()

        # Current state (may temporarily move uphill under simulated annealing).
        self.current_diam = int(state.diameter)
        self.current_win_start = int(state.win_start)
        self.current_win_end = int(state.win_end)

        # Global best state (monotonically non-increasing diameter).
        self.best_diam = int(state.diameter)
        self.best_tuple = state.best_tuple.astype(np.int64, copy=True)
        self.best_chosen_residue = self.chosen_residue.copy()

        # Tabu memory: (prime_idx, residue) -> iteration until tabu expires.
        self._tabu_until: dict[tuple[int, int], int] = {}
        self.step_count: int = 0
        self.swaps_evaluated: int = 0
        self.swaps_accepted: int = 0

    def recompute_hit_count(self) -> np.ndarray:
        """Compute exact hit_count[0..width] from scratch from `self.chosen_residue`."""
        hc = np.zeros(self.width + 1, dtype=np.uint16)
        x_min = self.x_min
        for i in range(self.n_primes):
            p = int(self.primes[i])
            r = int(self.chosen_residue[i])
            start = (r - x_min) % p
            hc[start::p] += 1
        return hc

    def verify_hit_count_invariant(self) -> bool:
        """Return True iff incremental `self.hit_count` matches from-scratch recomputation exactly."""
        expected = self.recompute_hit_count()
        return bool(np.array_equal(self.hit_count, expected))

    def _select_candidate_prime_indices(self, n_boundary_primes: int) -> list[int]:
        """Select prime indices near the cutoff boundary prioritized by hit_count==1 blockers
        inside the current best window `[current_win_start, current_win_end]`.
        """
        if self.n_primes == 0:
            return []
        cutoff_idx = int(np.searchsorted(self.primes, self.cutoff, side="right"))
        half = max(1, n_boundary_primes // 2)
        lo_i = max(0, cutoff_idx - half)
        hi_i = min(self.n_primes, lo_i + n_boundary_primes)
        pool = list(range(lo_i, hi_i))
        for small_i in range(min(6, self.n_primes)):
            if small_i not in pool:
                pool.append(small_i)

        # Prioritize primes that actually block >= 1 single-hit position inside the active window.
        w_lo = max(0, self.current_win_start - self.x_min)
        w_hi = min(self.width + 1, self.current_win_end - self.x_min + 1)
        if w_hi > w_lo:
            ones_in_win = np.flatnonzero(self.hit_count[w_lo:w_hi] == 1) + w_lo + self.x_min
            if ones_in_win.size > 0:
                scored: list[tuple[int, int]] = []
                for idx in pool:
                    p = int(self.primes[idx])
                    r = int(self.chosen_residue[idx])
                    hits = int(np.count_nonzero((ones_in_win % p) == r))
                    scored.append((-hits, idx))
                scored.sort()
                return [idx for _, idx in scored]
        return pool

    def step_prime(self, prime_idx: int, temperature: float) -> bool:
        """Evaluate candidate residue swaps for `self.primes[prime_idx]` with incremental hit_count update.

        Returns True if a residue swap was accepted, False otherwise.
        Maintains exact `self.hit_count` invariant in both accepted and rejected branches.
        """
        if prime_idx < 0 or prime_idx >= self.n_primes:
            return False

        self.step_count += 1
        p = int(self.primes[prime_idx])
        old_r = int(self.chosen_residue[prime_idx])
        old_start = (old_r - self.x_min) % p

        # O(W/p) strided decrement: temporarily lift prime p's constraint.
        self.hit_count[old_start::p] -= 1

        cand_offsets = np.flatnonzero(self.hit_count == 0)
        if cand_offsets.size < self.k:
            self.hit_count[old_start::p] += 1
            return False

        use_int32 = abs(self.x_min) + self.width + 1 <= np.iinfo(np.int32).max
        if use_int32:
            cand_vals = cand_offsets.astype(np.int32) + np.int32(self.x_min)
        else:
            cand_vals = cand_offsets.astype(np.int64) + np.int64(self.x_min)
        rem_all = (cand_vals % p).astype(np.int32)

        # Score alternative residues by fewest hits inside the active best window.
        in_win = (cand_vals >= self.current_win_start) & (cand_vals <= self.current_win_end)
        win_counts = np.bincount(rem_all[in_win], minlength=p)
        order = np.argsort(win_counts, kind="stable")

        best_r_cand = -1
        best_d_cand = 10**18
        best_win_cand: np.ndarray | None = None

        tested = 0
        for r_try_np in order:
            r_try = int(r_try_np)
            if r_try == old_r:
                continue
            tested += 1
            if tested > self.top_alt_residues:
                break

            self.swaps_evaluated += 1
            surv = cand_vals[rem_all != r_try]
            if surv.size < self.k:
                continue

            diffs = surv[self.k - 1 :] - surv[: surv.size - self.k + 1]
            pos = int(np.argmin(diffs))
            d_try = int(diffs[pos])

            # Tabu check with aspiration criterion (strictly beats global best).
            is_tabu = self._tabu_until.get((prime_idx, r_try), 0) > self.step_count
            if is_tabu and d_try >= self.best_diam:
                continue

            if d_try < best_d_cand:
                best_d_cand = d_try
                best_r_cand = r_try
                best_win_cand = surv[pos : pos + self.k]

        if best_r_cand < 0 or best_win_cand is None:
            # Restore original residue.
            self.hit_count[old_start::p] += 1
            return False

        delta = best_d_cand - self.current_diam
        accept = False
        if delta < 0:
            accept = True
        elif delta == 0:
            # Allow neutral sideways exploration with small probability when temperature > 0.
            accept = temperature > 1e-6 and float(self.rng.random()) < 0.15
        elif temperature > 1e-9:
            # Simulated annealing Metropolis acceptance.
            prob = math.exp(-delta / temperature)
            accept = float(self.rng.random()) < prob

        if accept:
            self.chosen_residue[prime_idx] = best_r_cand
            new_start = (best_r_cand - self.x_min) % p
            # O(W/p) strided increment for new residue.
            self.hit_count[new_start::p] += 1
            self._tabu_until[(prime_idx, old_r)] = self.step_count + self.tabu_tenure

            self.current_diam = best_d_cand
            self.current_win_start = int(best_win_cand[0])
            self.current_win_end = int(best_win_cand[-1])
            self.swaps_accepted += 1

            if best_d_cand < self.best_diam:
                self.best_diam = best_d_cand
                self.best_tuple = (best_win_cand - best_win_cand[0]).astype(np.int64)
                self.best_chosen_residue = self.chosen_residue.copy()
            return True

        # Rejected: restore original residue in hit_count.
        self.hit_count[old_start::p] += 1
        return False

    def polish(
        self,
        *,
        max_steps: int = 60,
        n_boundary_primes: int = 24,
        sieve_strategy: str = "fast_bitpacked_sutherland",
        configs_swept: int = 1,
        t_start: float | None = None,
    ) -> FastTupleResult:
        """Run incremental tabu + simulated annealing polishing and return a verified `FastTupleResult`."""
        t0 = time.perf_counter() if t_start is None else t_start
        sieve_diam = self.best_diam

        candidates = self._select_candidate_prime_indices(n_boundary_primes)
        if candidates and max_steps > 0:
            temp = self.initial_temp
            n_cand = len(candidates)
            for step in range(max_steps):
                # Deterministic round-robin with slight RNG shuffle per epoch.
                if step % n_cand == 0 and step > 0:
                    self.rng.shuffle(candidates)
                p_idx = candidates[step % n_cand]
                self.step_prime(p_idx, temperature=temp)
                temp *= self.cooling_rate

        admissible, blocking = verify_admissible_large_k(self.best_tuple)
        elapsed = time.perf_counter() - t0
        strat = (
            f"{sieve_strategy}+tabu_sa(swaps={self.swaps_accepted}/{self.swaps_evaluated})"
            if self.swaps_accepted > 0
            else sieve_strategy
        )
        return FastTupleResult(
            k=self.k,
            diameter=self.best_diam,
            admissible=admissible,
            blocking_primes=blocking,
            best_tuple=self.best_tuple.tolist(),
            strategy=strat,
            sieve_diameter=sieve_diam,
            polish_gain=sieve_diam - self.best_diam,
            swaps_evaluated=self.swaps_evaluated,
            swaps_accepted=self.swaps_accepted,
            configs_swept=configs_swept,
            elapsed_seconds=elapsed,
        )


# ---------------------------------------------------------------------------
# 3. Unified Entry Point & Multi-k Benchmark Sweeper
# ---------------------------------------------------------------------------


def compress_fast_tuple(
    k: int,
    *,
    polish_steps: int = 24,
    n_boundary_primes: int = 16,
    seed: int = 42,
    extra_shifts: Sequence[float] = (-0.01, 0.0, 0.01),
    sieve: FastBitpackedSutherlandSieve | None = None,
) -> FastTupleResult:
    """Run `FastBitpackedSutherlandSieve` + `IncrementalTabuPolisher` for a given k.

    Always deterministically verifies admissibility via `verify_admissible_large_k`.
    """
    t0 = time.perf_counter()
    engine = sieve if sieve is not None else FastBitpackedSutherlandSieve()
    best_state, configs_swept = engine.sweep_batch(k, extra_shifts=extra_shifts)
    primes_le_k = engine.get_primes_up_to(k)

    sieve_strategy = (
        f"fast_bitpacked_sutherland(W={best_state.width}, "
        f"x_min={best_state.x_min}, cutoff={best_state.cutoff})"
    )

    polisher = IncrementalTabuPolisher(
        state=best_state,
        primes_le_k=primes_le_k,
        seed=seed,
    )
    return polisher.polish(
        max_steps=polish_steps,
        n_boundary_primes=n_boundary_primes,
        sieve_strategy=sieve_strategy,
        configs_swept=configs_swept,
        t_start=t0,
    )


def sweep_fast_tuples(
    k_values: Sequence[int] = (50, 100, 500, 2000),
    *,
    seed: int = 42,
    polish_steps: int = 24,
    n_boundary_primes: int = 16,
    compare_baseline: bool = True,
    extra_shifts: Sequence[float] = (-0.01, 0.0, 0.01),
) -> FastTupleBenchmark:
    """Run multi-k sweep comparing `FastBitpackedSutherlandSieve` + `IncrementalTabuPolisher`
    against baseline `LargeKTupleCompressor`.

    Returns a `FastTupleBenchmark` with `to_dict()` and `render_markdown()`.
    """
    t_total = time.perf_counter()
    sieve = FastBitpackedSutherlandSieve()
    baseline_comp = LargeKTupleCompressor() if compare_baseline else None

    rows: list[FastTupleComparisonRow] = []
    speedups: list[float] = []
    total_gain = 0
    all_adm = True

    for k in k_values:
        k_int = int(k)
        fast_res = compress_fast_tuple(
            k_int,
            polish_steps=polish_steps,
            n_boundary_primes=n_boundary_primes,
            seed=seed,
            extra_shifts=extra_shifts,
            sieve=sieve,
        )
        all_adm = all_adm and fast_res.admissible

        base_diam: int | None = None
        gain: int | None = None
        base_sec: float | None = None
        spd: float | None = None
        base_adm: bool | None = None

        if baseline_comp is not None:
            t_b0 = time.perf_counter()
            base_res = baseline_comp.compress(k_int)
            base_sec = time.perf_counter() - t_b0
            base_diam = base_res.diameter
            base_adm = base_res.admissible
            gain = base_diam - fast_res.diameter
            total_gain += gain
            spd = base_sec / max(fast_res.elapsed_seconds, 1e-9)
            speedups.append(spd)

        rows.append(
            FastTupleComparisonRow(
                k=k_int,
                fast_diameter=fast_res.diameter,
                baseline_diameter=base_diam,
                diameter_gain=gain,
                fast_seconds=fast_res.elapsed_seconds,
                baseline_seconds=base_sec,
                speedup_factor=spd,
                fast_admissible=fast_res.admissible,
                baseline_admissible=base_adm,
                swaps_accepted=fast_res.swaps_accepted,
                strategy=fast_res.strategy,
            )
        )

    mean_spd = float(sum(speedups) / len(speedups)) if speedups else None
    elapsed = time.perf_counter() - t_total
    return FastTupleBenchmark(
        seed=seed,
        k_values=[int(k) for k in k_values],
        rows=rows,
        mean_speedup=mean_spd,
        total_diameter_gain=total_gain,
        all_admissible=all_adm,
        elapsed_seconds=elapsed,
    )
