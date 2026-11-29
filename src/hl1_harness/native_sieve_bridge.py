"""Phase 13 ("Ultra Instinct Speedup"): Rust PyO3/rayon Bridge & Zero-Allocation NumPy Sieve.

Transparently loads the compiled `hl1_rust_sieve` PyO3/rayon extension when available,
and otherwise falls back to an ultra-fast preallocated zero-allocation NumPy bitset +
incremental `hit_count` tabu polishing engine.

Public API:
  - `has_rust_extension() -> bool`
  - `active_backend() -> str`  (`"rust_pyo3"` or `"numpy_prealloc"`)
  - `NativeSieveEngine`: unified Sutherland sweeper + incremental tabu polisher using
    preallocated reusable `np.uint8`/`np.uint16` buffers and 100% deterministic
    `verify_admissible_large_k` verification on every result.
  - `NativeSieveResult`, `NativeSieveBenchmarkRow`, `NativeSieveBenchmark`
  - `benchmark_native_vs_baseline(k_values=(100, 500, 2000), seed=42)`
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from hl1_harness.fast_tuple_engine import (
    SieveState,
    _WHEEL_PERIOD,
    _WHEEL_U8,
    compress_fast_tuple,
)
from hl1_harness.large_k_tuples import (
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.singular_series import primes_up_to

# Attempt to import the compiled Rust PyO3/rayon extension transparently.
try:
    import hl1_rust_sieve as _rust_ext  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised when Rust crate is not built locally
    _rust_ext = None


def has_rust_extension() -> bool:
    """Return True if the compiled `hl1_rust_sieve` PyO3 extension is importable."""
    return _rust_ext is not None


def active_backend() -> str:
    """Return the active execution backend name: `'rust_pyo3'` or `'numpy_prealloc'`."""
    return "rust_pyo3" if _rust_ext is not None else "numpy_prealloc"


# ---------------------------------------------------------------------------
# Result & Benchmark Data Structures
# ---------------------------------------------------------------------------


@dataclass
class NativeSieveResult:
    """Deterministically verified admissible k-tuple from `NativeSieveEngine`."""

    k: int
    diameter: int
    admissible: bool
    blocking_primes: list[int]
    best_tuple: list[int]
    backend: str
    strategy: str
    sieve_diameter: int
    polish_gain: int
    swaps_evaluated: int
    swaps_accepted: int
    configs_swept: int
    buffer_allocations: int
    buffer_reuses: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NativeSieveBenchmarkRow:
    """Single-k benchmark row comparing `NativeSieveEngine` vs fast and baseline engines."""

    k: int
    native_diameter: int
    fast_diameter: int | None
    baseline_diameter: int | None
    diameter_gain_vs_baseline: int | None
    diameter_gain_vs_fast: int | None
    native_seconds: float
    fast_seconds: float | None
    baseline_seconds: float | None
    speedup_vs_baseline: float | None
    speedup_vs_fast: float | None
    native_admissible: bool
    baseline_admissible: bool | None
    swaps_accepted: int
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NativeSieveBenchmark:
    """Multi-k benchmark report comparing `NativeSieveEngine` against baselines."""

    backend: str
    has_rust_extension: bool
    seed: int
    k_values: list[int]
    rows: list[NativeSieveBenchmarkRow]
    mean_speedup_vs_baseline: float | None
    mean_speedup_vs_fast: float | None
    total_diameter_gain_vs_baseline: int
    all_admissible: bool
    buffer_allocations: int
    buffer_reuses: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "has_rust_extension": self.has_rust_extension,
            "seed": self.seed,
            "k_values": list(self.k_values),
            "rows": [r.to_dict() for r in self.rows],
            "mean_speedup_vs_baseline": self.mean_speedup_vs_baseline,
            "mean_speedup_vs_fast": self.mean_speedup_vs_fast,
            "total_diameter_gain_vs_baseline": self.total_diameter_gain_vs_baseline,
            "all_admissible": self.all_admissible,
            "buffer_allocations": self.buffer_allocations,
            "buffer_reuses": self.buffer_reuses,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        lines = [
            "# Phase 13 Native / Preallocated Sutherland Sieve Benchmark",
            "",
            f"- **Active Backend**: `{self.backend}` (Rust PyO3 loaded: `{self.has_rust_extension}`)",
            f"- **Seed**: `{self.seed}`",
            f"- **All Admissible (100% Verified)**: `{self.all_admissible}`",
            f"- **Total Diameter Gain vs Baseline**: `{self.total_diameter_gain_vs_baseline:+d}`",
            f"- **Workspace Buffer Allocations / Reuses**: `{self.buffer_allocations}` / `{self.buffer_reuses}`",
        ]
        if self.mean_speedup_vs_baseline is not None:
            lines.append(
                f"- **Mean Speedup vs Baseline**: `{self.mean_speedup_vs_baseline:.2f}x`"
            )
        if self.mean_speedup_vs_fast is not None:
            lines.append(
                f"- **Mean Speedup vs Phase 11 Fast Engine**: `{self.mean_speedup_vs_fast:.2f}x`"
            )
        lines.extend(
            [
                f"- **Total Benchmark Time**: `{self.elapsed_seconds:.3f}s`",
                "",
                "| k | Native H(k) | Fast H(k) | Base H(k) | Gain vs Base | Native (s) | Fast (s) | Base (s) | Speedup (Base) | Admissible |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for r in self.rows:
            fast_d = str(r.fast_diameter) if r.fast_diameter is not None else "—"
            base_d = str(r.baseline_diameter) if r.baseline_diameter is not None else "—"
            gain_s = (
                f"{r.diameter_gain_vs_baseline:+d}"
                if r.diameter_gain_vs_baseline is not None
                else "—"
            )
            fast_t = f"{r.fast_seconds:.4f}" if r.fast_seconds is not None else "—"
            base_t = f"{r.baseline_seconds:.4f}" if r.baseline_seconds is not None else "—"
            spd_s = (
                f"{r.speedup_vs_baseline:.2f}x"
                if r.speedup_vs_baseline is not None
                else "—"
            )
            adm_s = "YES" if r.native_admissible else "NO"
            lines.append(
                f"| {r.k} | {r.native_diameter} | {fast_d} | {base_d} | {gain_s} | "
                f"{r.native_seconds:.4f} | {fast_t} | {base_t} | {spd_s} | {adm_s} |"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Unified Native / Zero-Allocation Preallocated NumPy Sieve Engine
# ---------------------------------------------------------------------------


class NativeSieveEngine:
    """High-speed Sutherland sweeper + incremental tabu polisher.

    When `hl1_rust_sieve` is compiled and installed, dispatches sweeps and polishing
    to the Rust PyO3/rayon extension (`"rust_pyo3"`). Otherwise executes the
    preallocated zero-allocation NumPy fallback (`"numpy_prealloc"`), reusing
    `np.uint8` alive masks, pre-tiled `{2, 3, 5, 7, 11}` wheel strips, and
    `np.uint16` incremental `hit_count` buffers across all sweeps.
    """

    def __init__(
        self,
        *,
        initial_capacity: int = 65_536,
        force_numpy: bool = False,
    ) -> None:
        self._force_numpy = bool(force_numpy)
        self._prime_cache_limit: int = 0
        self._prime_cache: np.ndarray = np.empty(0, dtype=np.int64)

        # Preallocated workspace buffers (eliminating per-sweep heap allocations).
        self._buf_capacity: int = 0
        self._alive_buf: np.ndarray = np.empty(0, dtype=np.uint8)
        self._hit_count_buf: np.ndarray = np.empty(0, dtype=np.uint16)
        self._wheel_u8_tiled: np.ndarray = np.empty(0, dtype=np.uint8)
        self._buffer_allocations: int = 0
        self._buffer_reuses: int = 0

        if initial_capacity > 0:
            self._ensure_buffers(int(initial_capacity))

    @property
    def backend(self) -> str:
        """Backend used by this engine instance."""
        if not self._force_numpy and _rust_ext is not None:
            return "rust_pyo3"
        return "numpy_prealloc"

    def buffer_stats(self) -> dict[str, int]:
        """Return workspace buffer capacity and allocation/reuse counters."""
        return {
            "capacity": self._buf_capacity,
            "buffer_allocations": self._buffer_allocations,
            "buffer_reuses": self._buffer_reuses,
            "alive_bytes": int(self._alive_buf.nbytes),
            "hit_count_bytes": int(self._hit_count_buf.nbytes),
            "wheel_bytes": int(self._wheel_u8_tiled.nbytes),
        }

    def _ensure_buffers(self, needed_length: int) -> None:
        """Ensure reusable `uint8`/`uint16` workspace buffers can hold `needed_length`."""
        if needed_length <= self._buf_capacity:
            self._buffer_reuses += 1
            return

        # Grow geometrically to amortize growth to O(1) allocations.
        new_cap = (
            max(int(needed_length), self._buf_capacity * 2)
            if self._buf_capacity > 0
            else int(needed_length)
        )
        self._alive_buf = np.empty(new_cap, dtype=np.uint8)
        self._hit_count_buf = np.empty(new_cap, dtype=np.uint16)

        # Pre-tile the {2, 3, 5, 7, 11} wheel once so every sweep copies via np.copyto
        # with zero per-sweep heap allocation.
        wheel_len = new_cap + _WHEEL_PERIOD
        reps = (wheel_len + _WHEEL_PERIOD - 1) // _WHEEL_PERIOD
        self._wheel_u8_tiled = np.tile(_WHEEL_U8, reps)[:wheel_len].copy()

        self._buf_capacity = new_cap
        self._buffer_allocations += 1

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
        return max(2 * k, int(k * (ln_k + ln_ln_k + 0.25)) + 64)

    # ------------------------------------------------------------------
    # Single & Batch Sutherland Sweepers
    # ------------------------------------------------------------------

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
        """Phase 2 vectorized greedy minimum-hit residue elimination for p > cutoff."""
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
        """Sweep sorted cutoffs on `[x_min, x_min + width]` using preallocated zero-alloc buffers."""
        if primes_le_k is None:
            primes_le_k = self.get_primes_up_to(k)

        sorted_cutoffs = sorted({max(0, int(c)) for c in cutoffs})
        if not sorted_cutoffs:
            return None, 0

        # Dispatch directly to Rust rayon batch_sweep_rs when extension is loaded.
        if self.backend == "rust_pyo3" and _rust_ext is not None:
            configs = [(int(width), int(x_min), int(c)) for c in sorted_cutoffs]
            res = _rust_ext.batch_sweep_rs(int(k), configs)
            if res is None:
                return None, len(sorted_cutoffs)
            diam, tup, chosen, ws, we, rw, rx, rc = res
            return (
                SieveState(
                    k=int(k),
                    width=int(rw),
                    x_min=int(rx),
                    cutoff=int(rc),
                    diameter=int(diam),
                    best_tuple=np.asarray(tup, dtype=np.int64),
                    chosen_residue=np.asarray(chosen, dtype=np.int32),
                    win_start=int(ws),
                    win_end=int(we),
                ),
                len(sorted_cutoffs),
            )

        length = int(width) + 1
        self._ensure_buffers(length)
        alive_view = self._alive_buf[:length]
        use_int32 = abs(x_min) + width + 1 <= np.iinfo(np.int32).max

        wheel_used = False
        if sorted_cutoffs[0] >= 11:
            off = x_min % _WHEEL_PERIOD
            np.copyto(alive_view, self._wheel_u8_tiled[off : off + length])
            if int(np.count_nonzero(alive_view)) < k:
                return None, len(sorted_cutoffs)
            prev_idx = int(np.searchsorted(primes_le_k, 11, side="right"))
            wheel_used = True
        else:
            alive_view.fill(1)
            prev_idx = 0

        best_state: SieveState | None = None
        evaluated = 0

        for cutoff in sorted_cutoffs:
            evaluated += 1
            cutoff_idx = int(np.searchsorted(primes_le_k, cutoff, side="right"))

            if not wheel_used and prev_idx == 0 and cutoff >= 11:
                off = x_min % _WHEEL_PERIOD
                np.copyto(alive_view, self._wheel_u8_tiled[off : off + length])
                if int(np.count_nonzero(alive_view)) < k:
                    break
                prev_idx = int(np.searchsorted(primes_le_k, 11, side="right"))
                wheel_used = True

            for i in range(prev_idx, cutoff_idx):
                p = int(primes_le_k[i])
                start = (-x_min) % p
                alive_view[start::p] = 0
            prev_idx = cutoff_idx

            if int(np.count_nonzero(alive_view)) < k:
                break

            offsets = np.flatnonzero(alive_view)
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

    def sutherland_sweep(
        self,
        k: int,
        width: int,
        x_min: int,
        cutoff: int,
        primes_le_k: np.ndarray | None = None,
    ) -> SieveState | None:
        """Run a single Sutherland sweep on `[x_min, x_min + width]`."""
        if self.backend == "rust_pyo3" and _rust_ext is not None:
            res = _rust_ext.sutherland_sweep_rs(int(k), int(width), int(x_min), int(cutoff))
            if res is None:
                return None
            diam, tup, chosen, ws, we = res
            return SieveState(
                k=int(k),
                width=int(width),
                x_min=int(x_min),
                cutoff=int(cutoff),
                diameter=int(diam),
                best_tuple=np.asarray(tup, dtype=np.int64),
                chosen_residue=np.asarray(chosen, dtype=np.int32),
                win_start=int(ws),
                win_end=int(we),
            )
        state, _ = self.sweep_cutoffs_incremental(
            k=k,
            width=width,
            x_min=x_min,
            cutoffs=(cutoff,),
            primes_le_k=primes_le_k,
        )
        return state

    def batch_sweep(
        self,
        k: int,
        configs: Sequence[tuple[int, int, int]],
    ) -> SieveState | None:
        """Sweep a batch of `(width, x_min, cutoff)` configurations and return the narrowest state."""
        if not configs:
            return None

        if self.backend == "rust_pyo3" and _rust_ext is not None:
            rs_configs = [(int(w), int(xm), int(c)) for w, xm, c in configs]
            res = _rust_ext.batch_sweep_rs(int(k), rs_configs)
            if res is None:
                return None
            diam, tup, chosen, ws, we, rw, rx, rc = res
            return SieveState(
                k=int(k),
                width=int(rw),
                x_min=int(rx),
                cutoff=int(rc),
                diameter=int(diam),
                best_tuple=np.asarray(tup, dtype=np.int64),
                chosen_residue=np.asarray(chosen, dtype=np.int32),
                win_start=int(ws),
                win_end=int(we),
            )

        # Group by (width, x_min) so each window shares incremental small-prime sieving.
        grouped: dict[tuple[int, int], list[int]] = {}
        for w, xm, c in configs:
            grouped.setdefault((int(w), int(xm)), []).append(int(c))

        primes_le_k = self.get_primes_up_to(k)
        best_state: SieveState | None = None
        for (w, xm), cutoffs in grouped.items():
            st, _ = self.sweep_cutoffs_incremental(
                k=k,
                width=w,
                x_min=xm,
                cutoffs=cutoffs,
                primes_le_k=primes_le_k,
            )
            if st is not None and (best_state is None or st.diameter < best_state.diameter):
                best_state = st
        return best_state

    def sweep_adaptive(
        self,
        k: int,
        *,
        width_override: int | None = None,
        extra_shifts: Sequence[float] = (-0.01, 0.0, 0.01),
    ) -> tuple[SieveState, int]:
        """Two-stage multi-offset & multi-cutoff adaptive sweep for minimum diameter."""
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

        # Stage 1: Centered incremental cutoff sweep with auto-expansion safeguard.
        for _ in range(6):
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
            if st_unc is not None and (
                best_state is None or st_unc.diameter < best_state.diameter
            ):
                best_state = st_unc

        if best_state is None:
            raise RuntimeError(
                f"NativeSieveEngine failed to find {k} survivors even at width={width}."
            )

        # Stage 2: Tight-width & multi-offset refinement around Stage 1 winner.
        best_cutoff = best_state.cutoff
        tight_cutoffs = sorted(
            {
                best_cutoff,
                max(11 if k >= 100 else 0, int(best_cutoff * 0.80)),
            }
        )
        base_diam = best_state.diameter
        tight_mults = (1.005, 0.985)

        if self.backend == "rust_pyo3" and _rust_ext is not None:
            stage2_configs: list[tuple[int, int, int]] = []
            for mult in tight_mults:
                w_tight = max(2 * k, int(base_diam * mult))
                for shift_frac in extra_shifts:
                    xm = -(w_tight // 2) + int(w_tight * shift_frac)
                    for c in tight_cutoffs:
                        stage2_configs.append((w_tight, xm, c))
            st2 = self.batch_sweep(k, stage2_configs)
            total_swept += len(stage2_configs)
            if st2 is not None and st2.diameter < best_state.diameter:
                best_state = st2
        else:
            for mult in tight_mults:
                w_tight = max(2 * k, int(base_diam * mult))
                for shift_frac in extra_shifts:
                    xm = -(w_tight // 2) + int(w_tight * shift_frac)
                    st_t, n_eval_t = self.sweep_cutoffs_incremental(
                        k=k,
                        width=w_tight,
                        x_min=xm,
                        cutoffs=tight_cutoffs,
                        primes_le_k=primes_le_k,
                    )
                    total_swept += n_eval_t
                    if st_t is not None and st_t.diameter < best_state.diameter:
                        best_state = st_t

        return best_state, total_swept

    # ------------------------------------------------------------------
    # Preallocated Zero-Allocation Incremental Tabu Polisher
    # ------------------------------------------------------------------

    def polish_state(
        self,
        state: SieveState,
        *,
        max_steps: int = 24,
        n_boundary_primes: int = 16,
        tabu_tenure: int = 12,
        initial_temp: float = 4.0,
        cooling_rate: float = 0.96,
        top_alt_residues: int = 4,
        seed: int = 42,
        configs_swept: int = 1,
        t_start: float | None = None,
    ) -> NativeSieveResult:
        """Polish a `SieveState` using incremental `hit_count` tabu search on preallocated buffers."""
        t0 = time.perf_counter() if t_start is None else t_start
        k = int(state.k)
        width = int(state.width)
        x_min = int(state.x_min)
        cutoff = int(state.cutoff)
        sieve_diam = int(state.diameter)

        sieve_strategy = (
            f"native_sieve[{self.backend}](W={width}, x_min={x_min}, cutoff={cutoff})"
        )

        # Rust PyO3 fast path for tabu polishing.
        if self.backend == "rust_pyo3" and _rust_ext is not None and max_steps > 0:
            best_diam, best_tup, _, swaps_eval, swaps_acc = _rust_ext.tabu_polish_rs(
                k,
                width,
                x_min,
                cutoff,
                state.chosen_residue.astype(np.int32).tolist(),
                int(max_steps),
                int(n_boundary_primes),
                int(seed),
            )
            best_arr = np.asarray(best_tup, dtype=np.int64)
            admissible, blocking = verify_admissible_large_k(best_arr)
            elapsed = time.perf_counter() - t0
            strat = (
                f"{sieve_strategy}+tabu_sa(swaps={swaps_acc}/{swaps_eval})"
                if swaps_acc > 0
                else sieve_strategy
            )
            return NativeSieveResult(
                k=k,
                diameter=int(best_diam),
                admissible=admissible,
                blocking_primes=blocking,
                best_tuple=best_arr.tolist(),
                backend=self.backend,
                strategy=strat,
                sieve_diameter=sieve_diam,
                polish_gain=sieve_diam - int(best_diam),
                swaps_evaluated=int(swaps_eval),
                swaps_accepted=int(swaps_acc),
                configs_swept=configs_swept,
                buffer_allocations=self._buffer_allocations,
                buffer_reuses=self._buffer_reuses,
                elapsed_seconds=elapsed,
            )

        primes = self.get_primes_up_to(k)
        n_primes = int(primes.size)
        chosen_residue = state.chosen_residue.astype(np.int32, copy=True)

        best_diam = int(state.diameter)
        best_tuple = state.best_tuple.astype(np.int64, copy=True)
        current_diam = best_diam
        current_win_start = int(state.win_start)
        current_win_end = int(state.win_end)

        swaps_evaluated = 0
        swaps_accepted = 0

        if max_steps > 0 and n_primes > 0:
            length = width + 1
            self._ensure_buffers(length)
            hit_count = self._hit_count_buf[:length]
            hit_count.fill(0)

            for i in range(n_primes):
                p = int(primes[i])
                r = int(chosen_residue[i])
                start = (r - x_min) % p
                hit_count[start::p] += 1

            # Select candidate primes near the cutoff boundary prioritized by single-hit blockers.
            cutoff_idx = int(np.searchsorted(primes, cutoff, side="right"))
            half = max(1, n_boundary_primes // 2)
            lo_i = max(0, cutoff_idx - half)
            hi_i = min(n_primes, lo_i + n_boundary_primes)
            pool = list(range(lo_i, hi_i))
            for small_i in range(min(6, n_primes)):
                if small_i not in pool:
                    pool.append(small_i)

            w_lo = max(0, current_win_start - x_min)
            w_hi = min(length, current_win_end - x_min + 1)
            candidates = pool
            if w_hi > w_lo:
                ones_in_win = np.flatnonzero(hit_count[w_lo:w_hi] == 1) + w_lo + x_min
                if ones_in_win.size > 0:
                    scored: list[tuple[int, int]] = []
                    for idx in pool:
                        p = int(primes[idx])
                        r = int(chosen_residue[idx])
                        hits = int(np.count_nonzero((ones_in_win % p) == r))
                        scored.append((-hits, idx))
                    scored.sort()
                    candidates = [idx for _, idx in scored]

            rng = np.random.default_rng(seed)
            tabu_until: dict[tuple[int, int], int] = {}
            temp = max(0.0, float(initial_temp))
            use_int32 = abs(x_min) + width + 1 <= np.iinfo(np.int32).max
            n_cand = len(candidates)

            for step in range(1, max_steps + 1):
                if (step - 1) % n_cand == 0 and step > 1:
                    rng.shuffle(candidates)
                prime_idx = candidates[(step - 1) % n_cand]
                p = int(primes[prime_idx])
                old_r = int(chosen_residue[prime_idx])
                old_start = (old_r - x_min) % p

                # O(W/p) strided decrement in preallocated buffer.
                hit_count[old_start::p] -= 1
                cand_offsets = np.flatnonzero(hit_count == 0)
                if cand_offsets.size < k:
                    hit_count[old_start::p] += 1
                    temp *= cooling_rate
                    continue

                if use_int32:
                    cand_vals = cand_offsets.astype(np.int32) + np.int32(x_min)
                else:
                    cand_vals = cand_offsets.astype(np.int64) + np.int64(x_min)
                rem_all = (cand_vals % p).astype(np.int32)

                in_win = (cand_vals >= current_win_start) & (cand_vals <= current_win_end)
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
                    if tested > top_alt_residues:
                        break

                    swaps_evaluated += 1
                    surv = cand_vals[rem_all != r_try]
                    if surv.size < k:
                        continue

                    diffs = surv[k - 1 :] - surv[: surv.size - k + 1]
                    pos = int(np.argmin(diffs))
                    d_try = int(diffs[pos])

                    is_tabu = tabu_until.get((prime_idx, r_try), 0) > step
                    if is_tabu and d_try >= best_diam:
                        continue

                    if d_try < best_d_cand:
                        best_d_cand = d_try
                        best_r_cand = r_try
                        best_win_cand = surv[pos : pos + k]

                accept = False
                if best_r_cand >= 0 and best_win_cand is not None:
                    delta = best_d_cand - current_diam
                    if delta < 0:
                        accept = True
                    elif delta == 0:
                        accept = temp > 1e-6 and float(rng.random()) < 0.15
                    elif temp > 1e-9:
                        accept = float(rng.random()) < math.exp(-delta / temp)

                if accept and best_win_cand is not None:
                    chosen_residue[prime_idx] = best_r_cand
                    new_start = (best_r_cand - x_min) % p
                    hit_count[new_start::p] += 1
                    tabu_until[(prime_idx, old_r)] = step + max(1, tabu_tenure)

                    current_diam = best_d_cand
                    current_win_start = int(best_win_cand[0])
                    current_win_end = int(best_win_cand[-1])
                    swaps_accepted += 1

                    if best_d_cand < best_diam:
                        best_diam = best_d_cand
                        best_tuple = (best_win_cand - best_win_cand[0]).astype(np.int64)
                else:
                    hit_count[old_start::p] += 1

                temp *= cooling_rate

        admissible, blocking = verify_admissible_large_k(best_tuple)
        elapsed = time.perf_counter() - t0
        strat = (
            f"{sieve_strategy}+tabu_sa(swaps={swaps_accepted}/{swaps_evaluated})"
            if swaps_accepted > 0
            else sieve_strategy
        )
        return NativeSieveResult(
            k=k,
            diameter=best_diam,
            admissible=admissible,
            blocking_primes=blocking,
            best_tuple=best_tuple.tolist(),
            backend=self.backend,
            strategy=strat,
            sieve_diameter=sieve_diam,
            polish_gain=sieve_diam - best_diam,
            swaps_evaluated=swaps_evaluated,
            swaps_accepted=swaps_accepted,
            configs_swept=configs_swept,
            buffer_allocations=self._buffer_allocations,
            buffer_reuses=self._buffer_reuses,
            elapsed_seconds=elapsed,
        )

    def compress(
        self,
        k: int,
        *,
        polish_steps: int = 24,
        n_boundary_primes: int = 16,
        seed: int = 42,
        extra_shifts: Sequence[float] = (-0.01, 0.0, 0.01),
    ) -> NativeSieveResult:
        """Full unified Sutherland sweep + incremental tabu polish with deterministic verification."""
        t0 = time.perf_counter()
        best_state, configs_swept = self.sweep_adaptive(k, extra_shifts=extra_shifts)
        return self.polish_state(
            best_state,
            max_steps=polish_steps,
            n_boundary_primes=n_boundary_primes,
            seed=seed,
            configs_swept=configs_swept,
            t_start=t0,
        )


# ---------------------------------------------------------------------------
# Multi-k Benchmark Utility
# ---------------------------------------------------------------------------


def benchmark_native_vs_baseline(
    k_values: Sequence[int] = (100, 500, 2000),
    seed: int = 42,
    *,
    polish_steps: int = 24,
    n_boundary_primes: int = 16,
    include_fast_comparison: bool = True,
) -> NativeSieveBenchmark:
    """Benchmark `NativeSieveEngine` against `LargeKTupleCompressor` and Phase 11 fast engine."""
    t_total = time.perf_counter()
    engine = NativeSieveEngine()
    baseline_comp = LargeKTupleCompressor()

    rows: list[NativeSieveBenchmarkRow] = []
    speedups_base: list[float] = []
    speedups_fast: list[float] = []
    total_gain_base = 0
    all_adm = True

    for k in k_values:
        k_int = int(k)
        native_res = engine.compress(
            k_int,
            polish_steps=polish_steps,
            n_boundary_primes=n_boundary_primes,
            seed=seed,
        )
        all_adm = all_adm and native_res.admissible

        fast_diam: int | None = None
        fast_sec: float | None = None
        gain_fast: int | None = None
        spd_fast: float | None = None
        if include_fast_comparison:
            fast_res = compress_fast_tuple(
                k_int,
                polish_steps=polish_steps,
                n_boundary_primes=n_boundary_primes,
                seed=seed,
            )
            fast_diam = fast_res.diameter
            fast_sec = fast_res.elapsed_seconds
            gain_fast = fast_diam - native_res.diameter
            spd_fast = fast_sec / max(native_res.elapsed_seconds, 1e-9)
            speedups_fast.append(spd_fast)

        t_b0 = time.perf_counter()
        base_res = baseline_comp.compress(k_int)
        base_sec = time.perf_counter() - t_b0
        base_diam = base_res.diameter
        gain_base = base_diam - native_res.diameter
        total_gain_base += gain_base
        spd_base = base_sec / max(native_res.elapsed_seconds, 1e-9)
        speedups_base.append(spd_base)

        rows.append(
            NativeSieveBenchmarkRow(
                k=k_int,
                native_diameter=native_res.diameter,
                fast_diameter=fast_diam,
                baseline_diameter=base_diam,
                diameter_gain_vs_baseline=gain_base,
                diameter_gain_vs_fast=gain_fast,
                native_seconds=native_res.elapsed_seconds,
                fast_seconds=fast_sec,
                baseline_seconds=base_sec,
                speedup_vs_baseline=spd_base,
                speedup_vs_fast=spd_fast,
                native_admissible=native_res.admissible,
                baseline_admissible=base_res.admissible,
                swaps_accepted=native_res.swaps_accepted,
                strategy=native_res.strategy,
            )
        )

    stats = engine.buffer_stats()
    elapsed = time.perf_counter() - t_total
    return NativeSieveBenchmark(
        backend=engine.backend,
        has_rust_extension=has_rust_extension(),
        seed=seed,
        k_values=[int(k) for k in k_values],
        rows=rows,
        mean_speedup_vs_baseline=(
            float(sum(speedups_base) / len(speedups_base)) if speedups_base else None
        ),
        mean_speedup_vs_fast=(
            float(sum(speedups_fast) / len(speedups_fast)) if speedups_fast else None
        ),
        total_diameter_gain_vs_baseline=total_gain_base,
        all_admissible=all_adm,
        buffer_allocations=stats["buffer_allocations"],
        buffer_reuses=stats["buffer_reuses"],
        elapsed_seconds=elapsed,
    )
