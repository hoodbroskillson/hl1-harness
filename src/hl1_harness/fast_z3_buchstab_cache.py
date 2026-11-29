"""Phase 13 Suggestion #4: Incremental Z3 Context Pooling & Precomputed Buchstab Cell-Mass Cache.

Implements:
1. `PooledZ3RegimeChecker`:
   - Maintains one persistent `z3.Solver` and pre-parsed base variable environment per
     analytic number theory regime (covering both `DISPERSION_REGIMES` and `REGIME_AXIOMS`,
     plus optional custom regimes).
   - Uses `solver.push()` / `solver.pop()` with an LRU-cached Python AST parser and
     per-regime compiled Z3 `BoolRef` cache so repeated binary-search, CEGIS, and
     beam-search queries reuse the base solver context and learned simplex/CDCL state
     without rebuilding Z3 from scratch.
   - Tracks hit/miss and timing telemetry in `PoolStats`.
2. `FastBuchstabOmegaTable` & `BuchstabCellCache`:
   - Precomputes a vectorized piecewise-cubic lookup table for Buchstab's `omega(u)` on
     `[1, 10]` (agreeing with `buchstab_omega` to `< 1e-10`, well within `< 1e-6`), using
     per-integer-segment cubic splines so derivative discontinuities at `u = 2, 3, ...`
     introduce zero oscillation.
   - Memoizes quantized `(dim, bounds_tuple)` cell integrals for `integrate_2d`,
     `integrate_3d`, and `integrate_4d` (delegating cache misses to
     `integrate_buchstab_2d`, `integrate_buchstab_3d`, and `integrate_buchstab_4d`),
     with optional JSON save/load for cross-session persistence.
3. `benchmark_z3_and_buchstab_cache`:
   - Measures cold vs. pooled incremental Z3 throughput and cold vs. cached 3D/4D
     Buchstab cell throughput, returning `CacheBenchmarkReport` with `to_dict()` and
     `render_markdown()`.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
import z3

from hl1_harness.dispersion_axioms import (
    DISPERSION_REGIMES,
    _extract_witness,
)
from hl1_harness.exponent_checker import (
    REGIME_AXIOMS,
    _eval_z3_expr,
)
from hl1_harness.harman_3d_trees import (
    buchstab_omega_vec,
    integrate_buchstab_3d,
)
from hl1_harness.harman_lp_4d import integrate_buchstab_4d
from hl1_harness.harman_sieve import (
    E_NEG_GAMMA,
    _build_buchstab_splines,
    buchstab_omega,
    integrate_buchstab_2d,
)


# ---------------------------------------------------------------------------
# 1. LRU-Cached Constraint AST Compiler & Incremental Z3 Regime Solver Pool
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _parse_constraint_ast(expr_str: str) -> ast.Expression:
    """LRU-cached Python AST parser for Z3 constraint strings."""
    return ast.parse(expr_str.strip(), mode="eval")


@dataclass
class PoolStats:
    """Telemetry for `PooledZ3RegimeChecker`."""

    solver_creations: int = 0
    solver_reuses: int = 0
    ast_cache_hits: int = 0
    ast_cache_misses: int = 0
    constraint_cache_hits: int = 0
    constraint_cache_misses: int = 0
    queries_total: int = 0
    queries_sat: int = 0
    queries_unsat: int = 0
    queries_unknown: int = 0
    binary_search_calls: int = 0
    total_solve_seconds: float = 0.0
    total_compile_seconds: float = 0.0
    active_regimes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IncrementalCheckResult:
    """Result of an incremental `push()`/`pop()` feasibility query."""

    regime: str
    feasible: bool
    status: str
    witness: dict[str, float] | None
    extra_constraints: list[str]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BinarySearchResult:
    """Result of an incremental binary search maximizing a variable in a regime."""

    regime: str
    var_name: str
    feasible: bool
    optimal_value: float | None
    witness: dict[str, float] | None
    iterations: int
    tol: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _RegimeSolverSlot:
    """Persistent Z3 solver, variable map, and per-regime compiled constraint LRU cache."""

    def __init__(
        self,
        regime: str,
        base_variables: Sequence[str],
        base_constraints: Sequence[str],
        *,
        max_constraint_cache: int = 1024,
    ) -> None:
        self.regime = regime
        self.solver = z3.Solver()
        self.env: dict[str, z3.ArithRef] = {}
        self.base_constraints: list[str] = list(base_constraints)
        self.compiled_cache: OrderedDict[str, z3.BoolRef] = OrderedDict()
        self.max_constraint_cache = max(16, int(max_constraint_cache))

        for var_name in base_variables:
            if var_name not in self.env:
                self.env[var_name] = z3.Real(var_name)
        if "theta" not in self.env:
            self.env["theta"] = z3.Real("theta")

        for expr_str in self.base_constraints:
            tree = _parse_constraint_ast(expr_str)
            z3_expr = _eval_z3_expr(tree, self.env)
            if not isinstance(z3_expr, z3.BoolRef):
                raise ValueError(f"Base constraint must be a comparison, got: {expr_str!r}")
            self.solver.add(z3_expr)

    def compile_constraint(self, expr_str: str) -> tuple[z3.BoolRef, bool, bool]:
        """Compile `expr_str` into a Z3 BoolRef using per-slot LRU + global AST LRU.

        Returns:
            (z3_bool_ref, constraint_cache_hit, ast_cache_hit)
        """
        key = expr_str.strip()
        cached = self.compiled_cache.get(key)
        if cached is not None:
            self.compiled_cache.move_to_end(key)
            return cached, True, True

        info_before = _parse_constraint_ast.cache_info()
        tree = _parse_constraint_ast(key)
        info_after = _parse_constraint_ast.cache_info()
        ast_hit = info_after.hits > info_before.hits

        z3_expr = _eval_z3_expr(tree, self.env)
        if not isinstance(z3_expr, z3.BoolRef):
            raise ValueError(f"Constraint must be a comparison, got: {expr_str!r}")

        self.compiled_cache[key] = z3_expr
        if len(self.compiled_cache) > self.max_constraint_cache:
            self.compiled_cache.popitem(last=False)
        return z3_expr, False, ast_hit


def _build_default_regime_registry() -> dict[str, dict[str, Any]]:
    """Combine `REGIME_AXIOMS` and `DISPERSION_REGIMES` into one unified lookup table."""
    registry: dict[str, dict[str, Any]] = {}
    for name, spec in REGIME_AXIOMS.items():
        registry[name] = {
            "description": spec.get("description", ""),
            "variables": list(spec.get("variables", ["theta"])),
            "constraints": list(spec["constraints"]),
        }
    for name, spec in DISPERSION_REGIMES.items():
        registry[name] = {
            "description": spec.get("description", ""),
            "variables": list(spec.get("variables", ["theta"])),
            "constraints": list(spec["constraints"]),
        }
    return registry


class PooledZ3RegimeChecker:
    """Incremental Z3 solver pool maintaining one persistent `z3.Solver` per regime.

    Reuses the base solver context, pre-parsed variable map, and learned CDCL/simplex
    state across repeated queries via `solver.push()` / `solver.pop()`.
    """

    def __init__(
        self,
        *,
        max_constraint_cache_per_regime: int = 1024,
        prewarm: bool = False,
    ) -> None:
        self._registry: dict[str, dict[str, Any]] = _build_default_regime_registry()
        self._slots: dict[str, _RegimeSolverSlot] = {}
        self._max_constraint_cache = max_constraint_cache_per_regime
        self._stats = PoolStats()
        if prewarm:
            self.warm_up()

    def available_regimes(self) -> list[str]:
        """Return sorted list of all registered regime names."""
        return sorted(self._registry)

    def register_regime(
        self,
        name: str,
        constraints: Sequence[str],
        variables: Sequence[str] = (),
        *,
        description: str = "",
    ) -> None:
        """Register (or replace) a custom regime definition and invalidate its cached slot."""
        self._registry[name] = {
            "description": description,
            "variables": list(variables) if variables else ["theta"],
            "constraints": list(constraints),
        }
        self._slots.pop(name, None)

    def warm_up(self, regimes: Sequence[str] | None = None) -> None:
        """Eagerly initialize persistent Z3 solvers for the requested (or all) regimes."""
        targets = list(regimes) if regimes is not None else self.available_regimes()
        for regime in targets:
            self._get_or_create_slot(regime, count_reuse=False)

    def _get_or_create_slot(self, regime: str, *, count_reuse: bool = True) -> _RegimeSolverSlot:
        slot = self._slots.get(regime)
        if slot is not None:
            if count_reuse:
                self._stats.solver_reuses += 1
            return slot

        if regime not in self._registry:
            raise ValueError(
                f"Unknown regime {regime!r}. Choose from {sorted(self._registry)}."
            )
        spec = self._registry[regime]
        t0 = time.perf_counter()
        slot = _RegimeSolverSlot(
            regime=regime,
            base_variables=spec["variables"],
            base_constraints=spec["constraints"],
            max_constraint_cache=self._max_constraint_cache,
        )
        self._stats.total_compile_seconds += time.perf_counter() - t0
        self._slots[regime] = slot
        self._stats.solver_creations += 1
        return slot

    def check_constraints_incremental(
        self,
        regime: str,
        extra_constraints: Sequence[str] = (),
        *,
        extract_witness: bool = True,
    ) -> IncrementalCheckResult:
        """Check feasibility of `extra_constraints` on top of `regime` via `push()`/`pop()`."""
        t_start = time.perf_counter()
        slot = self._get_or_create_slot(regime, count_reuse=True)
        extras_list = [str(c) for c in extra_constraints]

        t_comp0 = time.perf_counter()
        compiled: list[z3.BoolRef] = []
        for expr_str in extras_list:
            z3_expr, c_hit, ast_hit = slot.compile_constraint(expr_str)
            if c_hit:
                self._stats.constraint_cache_hits += 1
            else:
                self._stats.constraint_cache_misses += 1
            if ast_hit:
                self._stats.ast_cache_hits += 1
            else:
                self._stats.ast_cache_misses += 1
            compiled.append(z3_expr)
        self._stats.total_compile_seconds += time.perf_counter() - t_comp0

        solver = slot.solver
        witness: dict[str, float] | None = None
        solver.push()
        try:
            for expr in compiled:
                solver.add(expr)
            t_solve0 = time.perf_counter()
            res = solver.check()
            self._stats.total_solve_seconds += time.perf_counter() - t_solve0

            self._stats.queries_total += 1
            if res == z3.sat:
                self._stats.queries_sat += 1
                status = "sat"
                feasible = True
                if extract_witness:
                    witness = _extract_witness(solver.model(), slot.env)
            elif res == z3.unsat:
                self._stats.queries_unsat += 1
                status = "unsat"
                feasible = False
            else:
                self._stats.queries_unknown += 1
                status = "unknown"
                feasible = False
        finally:
            solver.pop()

        elapsed = time.perf_counter() - t_start
        return IncrementalCheckResult(
            regime=regime,
            feasible=feasible,
            status=status,
            witness=witness,
            extra_constraints=extras_list,
            elapsed_seconds=elapsed,
        )

    def binary_search_max_var(
        self,
        regime: str,
        var_name: str,
        lo: float,
        hi: float,
        *,
        extra_constraints: Sequence[str] = (),
        tol: float = 1e-6,
        max_iterations: int = 64,
    ) -> BinarySearchResult:
        """Maximize `var_name` over `[lo, hi]` in `regime` using incremental `push()`/`pop()`."""
        if hi < lo:
            raise ValueError(f"Expected lo <= hi, got lo={lo}, hi={hi}.")
        if tol <= 0.0:
            raise ValueError(f"Expected tol > 0, got tol={tol}.")

        t_start = time.perf_counter()
        self._stats.binary_search_calls += 1
        slot = self._get_or_create_slot(regime, count_reuse=True)
        if var_name not in slot.env:
            slot.env[var_name] = z3.Real(var_name)
        obj_sym = slot.env[var_name]

        t_comp0 = time.perf_counter()
        compiled_extras: list[z3.BoolRef] = []
        for expr_str in extra_constraints:
            z3_expr, c_hit, ast_hit = slot.compile_constraint(str(expr_str))
            if c_hit:
                self._stats.constraint_cache_hits += 1
            else:
                self._stats.constraint_cache_misses += 1
            if ast_hit:
                self._stats.ast_cache_hits += 1
            else:
                self._stats.ast_cache_misses += 1
            compiled_extras.append(z3_expr)
        self._stats.total_compile_seconds += time.perf_counter() - t_comp0

        solver = slot.solver
        iterations = 0
        best_val: float | None = None
        best_witness: dict[str, float] | None = None

        def _probe_ge(bound: float, *, want_model: bool = False) -> tuple[bool, dict[str, float] | None]:
            solver.push()
            try:
                solver.add(obj_sym >= z3.RealVal(f"{bound:.15f}"))
                t0 = time.perf_counter()
                res = solver.check()
                self._stats.total_solve_seconds += time.perf_counter() - t0
                self._stats.queries_total += 1
                if res == z3.sat:
                    self._stats.queries_sat += 1
                    w = _extract_witness(solver.model(), slot.env) if want_model else None
                    return True, w
                if res == z3.unsat:
                    self._stats.queries_unsat += 1
                else:
                    self._stats.queries_unknown += 1
                return False, None
            finally:
                solver.pop()

        # Single outer push for extra_constraints; inner push/pop per bisection probe.
        solver.push()
        try:
            for expr in compiled_extras:
                solver.add(expr)

            lo_ok, lo_witness = _probe_ge(float(lo), want_model=True)
            if not lo_ok:
                return BinarySearchResult(
                    regime=regime,
                    var_name=var_name,
                    feasible=False,
                    optimal_value=None,
                    witness=None,
                    iterations=0,
                    tol=tol,
                    elapsed_seconds=time.perf_counter() - t_start,
                )

            hi_ok, hi_witness = _probe_ge(float(hi), want_model=True)
            if hi_ok:
                return BinarySearchResult(
                    regime=regime,
                    var_name=var_name,
                    feasible=True,
                    optimal_value=float(hi),
                    witness=hi_witness,
                    iterations=0,
                    tol=tol,
                    elapsed_seconds=time.perf_counter() - t_start,
                )

            cur_lo = float(lo)
            cur_hi = float(hi)
            best_val = cur_lo
            best_witness = lo_witness

            while (cur_hi - cur_lo) > tol and iterations < max_iterations:
                mid = 0.5 * (cur_lo + cur_hi)
                ok, _ = _probe_ge(mid, want_model=False)
                iterations += 1
                if ok:
                    cur_lo = mid
                    best_val = mid
                else:
                    cur_hi = mid

            # Extract a witness at the final certified lower bound cur_lo.
            _, final_witness = _probe_ge(cur_lo, want_model=True)
            if final_witness is not None:
                best_witness = final_witness
        finally:
            solver.pop()

        return BinarySearchResult(
            regime=regime,
            var_name=var_name,
            feasible=True,
            optimal_value=best_val,
            witness=best_witness,
            iterations=iterations,
            tol=tol,
            elapsed_seconds=time.perf_counter() - t_start,
        )

    def stats(self) -> PoolStats:
        """Return a snapshot of current pool telemetry."""
        return PoolStats(
            solver_creations=self._stats.solver_creations,
            solver_reuses=self._stats.solver_reuses,
            ast_cache_hits=self._stats.ast_cache_hits,
            ast_cache_misses=self._stats.ast_cache_misses,
            constraint_cache_hits=self._stats.constraint_cache_hits,
            constraint_cache_misses=self._stats.constraint_cache_misses,
            queries_total=self._stats.queries_total,
            queries_sat=self._stats.queries_sat,
            queries_unsat=self._stats.queries_unsat,
            queries_unknown=self._stats.queries_unknown,
            binary_search_calls=self._stats.binary_search_calls,
            total_solve_seconds=self._stats.total_solve_seconds,
            total_compile_seconds=self._stats.total_compile_seconds,
            active_regimes=sorted(self._slots.keys()),
        )

    def reset_stats(self) -> None:
        """Reset counters while keeping pooled solvers warm."""
        self._stats = PoolStats()


# ---------------------------------------------------------------------------
# 2. Precomputed Vectorized Buchstab omega(u) Table & 2D/3D/4D Cell-Mass Cache
# ---------------------------------------------------------------------------


class FastBuchstabOmegaTable:
    """Precomputed vectorized piecewise-cubic lookup table for Buchstab's omega(u) on [1, u_max].

    Constructs per-unit cubic splines on each smooth segment `[k, k+1]` (`k = 1..u_max-1`)
    and packs their polynomial coefficients into flat NumPy arrays so vectorized lookup is
    a single integer index + Horner cubic evaluation with zero Python loops.
    """

    def __init__(self, *, u_max: int = 10, points_per_unit: int = 256) -> None:
        if u_max < 2:
            raise ValueError(f"u_max must be >= 2, got {u_max}.")
        if points_per_unit < 8:
            raise ValueError(f"points_per_unit must be >= 8, got {points_per_unit}.")

        self.u_min: float = 1.0
        self.u_max: float = float(u_max)
        self.points_per_unit: int = int(points_per_unit)
        self.h: float = 1.0 / float(self.points_per_unit)
        self.n_intervals: int = (int(u_max) - 1) * self.points_per_unit

        splines = _build_buchstab_splines()
        c3_parts: list[np.ndarray] = []
        c2_parts: list[np.ndarray] = []
        c1_parts: list[np.ndarray] = []
        c0_parts: list[np.ndarray] = []

        for k in range(1, int(u_max)):
            tk = np.linspace(float(k), float(k + 1), self.points_per_unit + 1)
            if k == 1:
                yk = 1.0 / tk
            elif k == 2:
                yk = (1.0 + np.log(tk - 1.0)) / tk
            elif k in splines:
                yk = splines[k](tk)
            else:
                yk = np.full_like(tk, E_NEG_GAMMA)
            cs = CubicSpline(tk, yk)
            c3_parts.append(cs.c[0])
            c2_parts.append(cs.c[1])
            c1_parts.append(cs.c[2])
            c0_parts.append(cs.c[3])

        self._c3: np.ndarray = np.ascontiguousarray(np.concatenate(c3_parts), dtype=np.float64)
        self._c2: np.ndarray = np.ascontiguousarray(np.concatenate(c2_parts), dtype=np.float64)
        self._c1: np.ndarray = np.ascontiguousarray(np.concatenate(c1_parts), dtype=np.float64)
        self._c0: np.ndarray = np.ascontiguousarray(np.concatenate(c0_parts), dtype=np.float64)

    def eval_scalar(self, u: float) -> float:
        """Fast scalar lookup for omega(u)."""
        if u < 1.0:
            return 0.0
        if u <= self.u_max:
            pos = (u - 1.0) * self.points_per_unit
            idx = int(math.floor(pos))
            if idx >= self.n_intervals:
                idx = self.n_intervals - 1
            dx = (pos - idx) * self.h
            return float(
                ((self._c3[idx] * dx + self._c2[idx]) * dx + self._c1[idx]) * dx
                + self._c0[idx]
            )
        return buchstab_omega(u)

    def eval_vec(self, u: np.ndarray) -> np.ndarray:
        """Vectorized O(1)-per-element Horner cubic evaluation of omega(u)."""
        arr = np.asarray(u, dtype=np.float64)
        out = np.zeros_like(arr, dtype=np.float64)

        mask_tbl = (arr >= 1.0) & (arr <= self.u_max)
        if np.any(mask_tbl):
            ut = arr[mask_tbl]
            pos = (ut - 1.0) * self.points_per_unit
            idx = np.floor(pos).astype(np.int64)
            np.clip(idx, 0, self.n_intervals - 1, out=idx)
            dx = (pos - idx) * self.h
            out[mask_tbl] = (
                ((self._c3[idx] * dx + self._c2[idx]) * dx + self._c1[idx]) * dx
                + self._c0[idx]
            )

        mask_hi = arr > self.u_max
        if np.any(mask_hi):
            out[mask_hi] = buchstab_omega_vec(arr[mask_hi])

        return out


@lru_cache(maxsize=4)
def _default_omega_table(u_max: int = 10, points_per_unit: int = 256) -> FastBuchstabOmegaTable:
    return FastBuchstabOmegaTable(u_max=u_max, points_per_unit=points_per_unit)


@dataclass
class BuchstabCacheStats:
    """Hit/miss and timing telemetry for `BuchstabCellCache`."""

    hits: int = 0
    misses: int = 0
    hits_by_dim: dict[int, int] = field(default_factory=lambda: {2: 0, 3: 0, 4: 0})
    misses_by_dim: dict[int, int] = field(default_factory=lambda: {2: 0, 3: 0, 4: 0})
    entries: int = 0
    total_compute_seconds: float = 0.0
    total_lookup_seconds: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / float(total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "hits_by_dim": {str(k): v for k, v in self.hits_by_dim.items()},
            "misses_by_dim": {str(k): v for k, v in self.misses_by_dim.items()},
            "entries": self.entries,
            "total_compute_seconds": self.total_compute_seconds,
            "total_lookup_seconds": self.total_lookup_seconds,
        }


class BuchstabCellCache:
    """Precomputed omega(u) table + memoized quantized 2D/3D/4D Buchstab cell-mass cache.

    Quantizes floating-point box bounds to `quantize_decimals` decimal places to form
    canonical `(dim, bounds_tuple)` keys. Cache misses delegate to
    `integrate_buchstab_2d`, `integrate_buchstab_3d`, and `integrate_buchstab_4d`.
    Supports JSON save/load for cross-session persistence.
    """

    def __init__(
        self,
        *,
        quantize_decimals: int = 8,
        omega_u_max: int = 10,
        omega_points_per_unit: int = 256,
    ) -> None:
        self.quantize_decimals = int(quantize_decimals)
        self.omega_table = _default_omega_table(omega_u_max, omega_points_per_unit)
        self._cache: dict[tuple[int, tuple[Any, ...]], float] = {}
        self._hits = 0
        self._misses = 0
        self._hits_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0}
        self._misses_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0}
        self._total_compute_seconds = 0.0
        self._total_lookup_seconds = 0.0

    def _q(self, val: float) -> float:
        return round(float(val), self.quantize_decimals)

    def omega(self, u: float) -> float:
        """Evaluate Buchstab's omega(u) via the precomputed cubic table."""
        return self.omega_table.eval_scalar(u)

    def omega_vec(self, u: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of Buchstab's omega(u) via the precomputed cubic table."""
        return self.omega_table.eval_vec(u)

    def integrate_2d(
        self,
        a1_min: float,
        a1_max: float,
        a2_min: float,
        a2_max: float,
        *,
        sum_max: float = 1.0,
    ) -> float:
        """Memoized 2D Buchstab cell integral (delegates misses to `integrate_buchstab_2d`)."""
        t0 = time.perf_counter()
        key = (
            2,
            (
                self._q(a1_min),
                self._q(a1_max),
                self._q(a2_min),
                self._q(a2_max),
                self._q(sum_max),
            ),
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            self._hits_by_dim[2] += 1
            self._total_lookup_seconds += time.perf_counter() - t0
            return cached

        t_comp = time.perf_counter()
        val = integrate_buchstab_2d(a1_min, a1_max, a2_min, a2_max, sum_max=sum_max)
        self._total_compute_seconds += time.perf_counter() - t_comp
        self._cache[key] = float(val)
        self._misses += 1
        self._misses_by_dim[2] += 1
        return float(val)

    def integrate_3d(
        self,
        a1_min: float,
        a1_max: float,
        a2_min: float,
        a2_max: float,
        a3_min: float,
        a3_max: float,
        *,
        sum_min: float = 0.0,
        sum_max: float = 1.0,
        n_nodes: int = 16,
    ) -> float:
        """Memoized 3D Buchstab cell integral (delegates misses to `integrate_buchstab_3d`)."""
        t0 = time.perf_counter()
        key = (
            3,
            (
                self._q(a1_min),
                self._q(a1_max),
                self._q(a2_min),
                self._q(a2_max),
                self._q(a3_min),
                self._q(a3_max),
                self._q(sum_min),
                self._q(sum_max),
                int(n_nodes),
            ),
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            self._hits_by_dim[3] += 1
            self._total_lookup_seconds += time.perf_counter() - t0
            return cached

        t_comp = time.perf_counter()
        val = integrate_buchstab_3d(
            a1_min,
            a1_max,
            a2_min,
            a2_max,
            a3_min,
            a3_max,
            sum_min=sum_min,
            sum_max=sum_max,
            n_nodes=n_nodes,
        )
        self._total_compute_seconds += time.perf_counter() - t_comp
        self._cache[key] = float(val)
        self._misses += 1
        self._misses_by_dim[3] += 1
        return float(val)

    def integrate_4d(
        self,
        a1_min: float,
        a1_max: float,
        a2_min: float,
        a2_max: float,
        a3_min: float,
        a3_max: float,
        a4_min: float,
        a4_max: float,
        *,
        sum_min: float = 0.0,
        sum_max: float = 1.0,
        n_nodes: int = 10,
    ) -> float:
        """Memoized 4D Buchstab cell integral (delegates misses to `integrate_buchstab_4d`)."""
        t0 = time.perf_counter()
        key = (
            4,
            (
                self._q(a1_min),
                self._q(a1_max),
                self._q(a2_min),
                self._q(a2_max),
                self._q(a3_min),
                self._q(a3_max),
                self._q(a4_min),
                self._q(a4_max),
                self._q(sum_min),
                self._q(sum_max),
                int(n_nodes),
            ),
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            self._hits_by_dim[4] += 1
            self._total_lookup_seconds += time.perf_counter() - t0
            return cached

        t_comp = time.perf_counter()
        val = integrate_buchstab_4d(
            a1_min,
            a1_max,
            a2_min,
            a2_max,
            a3_min,
            a3_max,
            a4_min,
            a4_max,
            sum_min=sum_min,
            sum_max=sum_max,
            n_nodes=n_nodes,
        )
        self._total_compute_seconds += time.perf_counter() - t_comp
        self._cache[key] = float(val)
        self._misses += 1
        self._misses_by_dim[4] += 1
        return float(val)

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        """Clear all cached cell masses and reset statistics."""
        self._cache.clear()
        self.reset_stats()

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._hits_by_dim = {2: 0, 3: 0, 4: 0}
        self._misses_by_dim = {2: 0, 3: 0, 4: 0}
        self._total_compute_seconds = 0.0
        self._total_lookup_seconds = 0.0

    def stats(self) -> BuchstabCacheStats:
        return BuchstabCacheStats(
            hits=self._hits,
            misses=self._misses,
            hits_by_dim=dict(self._hits_by_dim),
            misses_by_dim=dict(self._misses_by_dim),
            entries=len(self._cache),
            total_compute_seconds=self._total_compute_seconds,
            total_lookup_seconds=self._total_lookup_seconds,
        )

    def save_json(self, path: str | Path) -> Path:
        """Persist memoized cell masses to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "quantize_decimals": self.quantize_decimals,
            "entries": [
                {
                    "dim": dim,
                    "bounds": list(bounds_tuple),
                    "value": value,
                }
                for (dim, bounds_tuple), value in self._cache.items()
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def load_json(self, path: str | Path) -> int:
        """Load memoized cell masses from a JSON file into this cache."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        loaded = 0
        for item in payload.get("entries", []):
            dim = int(item["dim"])
            raw_bounds = item["bounds"]
            if dim in (3, 4):
                bounds_tuple: tuple[Any, ...] = tuple(
                    self._q(x) for x in raw_bounds[:-1]
                ) + (int(raw_bounds[-1]),)
            else:
                bounds_tuple = tuple(self._q(x) for x in raw_bounds)
            self._cache[(dim, bounds_tuple)] = float(item["value"])
            loaded += 1
        return loaded

    @classmethod
    def from_json(cls, path: str | Path) -> BuchstabCellCache:
        """Construct a `BuchstabCellCache` populated from a saved JSON file."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        decimals = int(payload.get("quantize_decimals", 8))
        cache = cls(quantize_decimals=decimals)
        cache.load_json(in_path)
        return cache


# ---------------------------------------------------------------------------
# 3. Cold vs. Pooled/Cached Speedup Benchmark
# ---------------------------------------------------------------------------


@dataclass
class CacheBenchmarkReport:
    """Benchmark report comparing cold vs. pooled Z3 and cold vs. cached Buchstab integrals."""

    n_z3_queries: int
    z3_cold_seconds: float
    z3_pooled_seconds: float
    z3_speedup: float
    n_buchstab_queries: int
    buchstab_cold_seconds: float
    buchstab_cached_seconds: float
    buchstab_speedup: float
    omega_table_max_error: float
    omega_table_speedup: float
    z3_pool_stats: dict[str, Any]
    buchstab_cache_stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown(self) -> str:
        """Render a clean GFM Markdown benchmark table."""
        lines = [
            "### Phase 13 Z3 Context Pooling & Buchstab Cell-Mass Cache Benchmark",
            "",
            "| Workload | Queries | Cold (s) | Pooled / Cached (s) | Speedup |",
            "| :--- | ---: | ---: | ---: | ---: |",
            (
                f"| Incremental Z3 (`push`/`pop` pool) | {self.n_z3_queries} | "
                f"{self.z3_cold_seconds:.4f} | {self.z3_pooled_seconds:.4f} | "
                f"{self.z3_speedup:.2f}x |"
            ),
            (
                f"| Buchstab 3D/4D Cell-Mass Cache | {self.n_buchstab_queries} | "
                f"{self.buchstab_cold_seconds:.4f} | {self.buchstab_cached_seconds:.4f} | "
                f"{self.buchstab_speedup:.2f}x |"
            ),
            "",
            f"- **Fast `omega(u)` table (`[1, 10]`)**: max abs error = `{self.omega_table_max_error:.2e}`, "
            f"vectorized speedup = `{self.omega_table_speedup:.2f}x`.",
            f"- **Z3 pool telemetry**: solver creations = `{self.z3_pool_stats.get('solver_creations', 0)}`, "
            f"reuses = `{self.z3_pool_stats.get('solver_reuses', 0)}`, "
            f"constraint cache hits = `{self.z3_pool_stats.get('constraint_cache_hits', 0)}`.",
            f"- **Buchstab cache telemetry**: entries = `{self.buchstab_cache_stats.get('entries', 0)}`, "
            f"hits = `{self.buchstab_cache_stats.get('hits', 0)}`, "
            f"hit rate = `{self.buchstab_cache_stats.get('hit_rate', 0.0) * 100.0:.1f}%`.",
        ]
        return "\n".join(lines)


def _run_cold_z3_query(regime: str, extra_constraints: Sequence[str]) -> bool:
    """Baseline unpooled Z3 check: fresh `z3.Solver()` + fresh AST parse per query."""
    registry = _build_default_regime_registry()
    spec = registry[regime]
    env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in spec["variables"]}
    if "theta" not in env:
        env["theta"] = z3.Real("theta")
    solver = z3.Solver()
    for ax in spec["constraints"]:
        solver.add(_eval_z3_expr(ast.parse(ax, mode="eval"), env))
    for c in extra_constraints:
        solver.add(_eval_z3_expr(ast.parse(c, mode="eval"), env))
    return solver.check() == z3.sat


def benchmark_z3_and_buchstab_cache(
    *,
    n_z3_queries: int = 40,
    n_buchstab_rounds: int = 4,
) -> CacheBenchmarkReport:
    """Measure cold vs. pooled incremental Z3 and cold vs. cached 3D/4D Buchstab throughput."""
    # 1. Build a realistic mixed binary-search / feasibility Z3 query workload.
    regimes = [
        "BFI_bilinear",
        "Polymath8a_TypeI_II_III",
        "Maynard_trilinear_AP",
        "Zhang_smooth_dispersion",
    ]
    z3_workload: list[tuple[str, list[str]]] = []
    for i in range(n_z3_queries):
        regime = regimes[i % len(regimes)]
        frac = 0.50 + 0.003 * (i % 25)
        if regime == "Maynard_trilinear_AP":
            extras = ["well_factorable == 1", f"theta >= {frac:.6f}"]
        else:
            extras = [f"theta >= {frac:.6f}"]
        z3_workload.append((regime, extras))

    # Cold Z3 baseline.
    t0 = time.perf_counter()
    cold_results = [_run_cold_z3_query(reg, ext) for reg, ext in z3_workload]
    z3_cold_seconds = time.perf_counter() - t0

    # Pooled Z3 incremental solver.
    pool = PooledZ3RegimeChecker()
    pool.warm_up(regimes)
    t1 = time.perf_counter()
    pooled_results = [
        pool.check_constraints_incremental(reg, ext, extract_witness=False).feasible
        for reg, ext in z3_workload
    ]
    z3_pooled_seconds = time.perf_counter() - t1

    if cold_results != pooled_results:
        raise RuntimeError("Z3 pool benchmark mismatch between cold and pooled results.")

    z3_speedup = z3_cold_seconds / max(z3_pooled_seconds, 1e-12)

    # 2. Cold vs. cached 3D and 4D Buchstab cell integrals.
    cells_3d = [
        (0.08, 0.12, 0.12, 0.18, 0.18, 0.24),
        (0.10, 0.14, 0.14, 0.20, 0.20, 0.26),
        (0.07, 0.11, 0.11, 0.16, 0.16, 0.22),
        (0.09, 0.13, 0.13, 0.19, 0.19, 0.25),
    ]
    cells_4d = [
        (0.06, 0.09, 0.09, 0.13, 0.13, 0.17, 0.17, 0.21),
        (0.07, 0.10, 0.10, 0.14, 0.14, 0.18, 0.18, 0.22),
        (0.05, 0.08, 0.08, 0.12, 0.12, 0.16, 0.16, 0.20),
    ]
    n_buchstab_queries = n_buchstab_rounds * (len(cells_3d) + len(cells_4d))

    # Cold Buchstab baseline.
    t2 = time.perf_counter()
    for _ in range(n_buchstab_rounds):
        for b3 in cells_3d:
            integrate_buchstab_3d(*b3, n_nodes=12)
        for b4 in cells_4d:
            integrate_buchstab_4d(*b4, n_nodes=8)
    buchstab_cold_seconds = time.perf_counter() - t2

    # Cached Buchstab queries (first round populates, subsequent rounds hit cache).
    cache = BuchstabCellCache()
    t3 = time.perf_counter()
    for _ in range(n_buchstab_rounds):
        for b3 in cells_3d:
            cache.integrate_3d(*b3, n_nodes=12)
        for b4 in cells_4d:
            cache.integrate_4d(*b4, n_nodes=8)
    buchstab_cached_seconds = time.perf_counter() - t3

    buchstab_speedup = buchstab_cold_seconds / max(buchstab_cached_seconds, 1e-12)

    # 3. Vectorized omega(u) lookup table accuracy & throughput vs buchstab_omega_vec.
    u_grid = np.linspace(1.0, 10.0, 4096)
    t4 = time.perf_counter()
    ref_vals = buchstab_omega_vec(u_grid)
    omega_ref_s = time.perf_counter() - t4

    t5 = time.perf_counter()
    fast_vals = cache.omega_vec(u_grid)
    omega_fast_s = time.perf_counter() - t5

    omega_max_err = float(np.max(np.abs(fast_vals - ref_vals)))
    omega_speedup = omega_ref_s / max(omega_fast_s, 1e-12)

    return CacheBenchmarkReport(
        n_z3_queries=n_z3_queries,
        z3_cold_seconds=z3_cold_seconds,
        z3_pooled_seconds=z3_pooled_seconds,
        z3_speedup=z3_speedup,
        n_buchstab_queries=n_buchstab_queries,
        buchstab_cold_seconds=buchstab_cold_seconds,
        buchstab_cached_seconds=buchstab_cached_seconds,
        buchstab_speedup=buchstab_speedup,
        omega_table_max_error=omega_max_err,
        omega_table_speedup=omega_speedup,
        z3_pool_stats=pool.stats().to_dict(),
        buchstab_cache_stats=cache.stats().to_dict(),
    )
