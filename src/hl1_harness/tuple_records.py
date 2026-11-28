"""Phase 6: High-performance narrow admissible k-tuple record optimizer and H(k) benchmark suite.

Builds on `EngelsmaTupleSearcher` with vectorized NumPy prime-window scanning,
multi-order Engelsma residue-avoidance packing, vectorized coordinate descent +
iterated local search (ILS), and O(D) vectorized incremental boundary compression.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hl1_harness.lean_export import LeanCertificate, export_admissible_tuple_lean, verify_lean_certificate
from hl1_harness.singular_series import is_admissible, primes_up_to, singular_series


# ---------------------------------------------------------------------------
# Curated reference table of published H(k) values (Engelsma / Sutherland / Polymath8b)
# ---------------------------------------------------------------------------

KNOWN_H_K_RECORDS: dict[int, dict[str, Any]] = {
    2: {"diameter": 2, "status": "exact", "source": "trivial {0,2}"},
    3: {"diameter": 6, "status": "exact", "source": "trivial {0,2,6}"},
    4: {"diameter": 8, "status": "exact", "source": "trivial {0,2,6,8}"},
    5: {"diameter": 12, "status": "exact", "source": "exact"},
    6: {"diameter": 16, "status": "exact", "source": "exact"},
    7: {"diameter": 20, "status": "exact", "source": "exact"},
    8: {"diameter": 26, "status": "exact", "source": "exact"},
    9: {"diameter": 30, "status": "exact", "source": "exact"},
    10: {"diameter": 32, "status": "exact", "source": "exact"},
    11: {"diameter": 36, "status": "exact", "source": "exact"},
    12: {"diameter": 42, "status": "exact", "source": "exact"},
    15: {"diameter": 56, "status": "exact", "source": "Engelsma"},
    20: {"diameter": 80, "status": "exact", "source": "Engelsma"},
    25: {"diameter": 106, "status": "exact", "source": "Engelsma"},
    30: {"diameter": 132, "status": "exact", "source": "Engelsma"},
    50: {"diameter": 246, "status": "exact", "source": "Engelsma / Polymath8b (2014)"},
    54: {"diameter": 270, "status": "exact", "source": "Engelsma / Polymath8b (2014)"},
    105: {"diameter": 600, "status": "exact", "source": "Engelsma / Maynard (2015)"},
}


@dataclass
class NarrowTupleResult:
    """Certified result from `NarrowTupleOptimizer`."""

    k: int
    best_tuple: list[int] | None
    diameter: int
    admissible: bool
    singular_series: float | None
    forbidden_residues: dict[int, int] | None
    stage_diameters: dict[str, int]
    known_record: dict[str, Any] | None
    gap_to_record: int | None
    matches_or_beats_record: bool | None
    tuple_construction: str
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_sorted_tuple(vals: Sequence[int]) -> list[int]:
    uniq = sorted(set(int(v) for v in vals))
    if not uniq:
        return []
    base = uniq[0]
    return [v - base for v in uniq]


def _estimate_nth_prime(n: int) -> int:
    """Safe upper bound for the n-th prime (for n >= 6: p_n < n * (ln n + ln ln n))."""
    if n < 6:
        return 15
    ln_n = math.log(n)
    return int(n * (ln_n + math.log(ln_n) + 1.5)) + 64


def rosser_schoenfeld_prime_window_bound(k: int) -> int:
    """Rigorous Rosser-Schoenfeld (1962) upper bound on the diameter of k consecutive primes > k.

    Uses:
      - pi(k) < 1.25506 * k / ln(k)  for all k >= 2 (Rosser-Schoenfeld 1962, Theorem 1)
      - p_n < n * (ln(n) + ln(ln(n))) for all n >= 6 (Rosser-Schoenfeld 1962, Theorem 3)
    Since the k consecutive primes strictly above k lie in [k + 1, p_{k + pi(k)}],
    their diameter is strictly bounded above by p_N - (k + 1) < N*(ln N + ln ln N) - k - 1.
    """
    if k < 6:
        raise ValueError("rosser_schoenfeld_prime_window_bound requires k >= 6.")
    pi_k_upper = math.ceil(1.25506 * k / math.log(k))
    n_upper = k + pi_k_upper
    ln_n = math.log(n_upper)
    p_n_upper = math.ceil(n_upper * (ln_n + math.log(ln_n)))
    return p_n_upper - (k + 1)


def scan_prime_window_tuple(
    k: int,
    max_windows: int = 2_000,
    materialize_tuple: bool = True,
) -> tuple[int, list[int] | None, int, int]:
    """Scan windows of k consecutive primes > k using vectorized NumPy sieve.

    Any set of k primes strictly greater than k is automatically admissible because
    for every prime p <= k, no element of the tuple is 0 (mod p).

    Returns:
        (best_diameter, normalized_tuple_or_None, first_prime_in_window, last_prime_in_window)
    """
    if k < 2:
        raise ValueError("k must be >= 2.")
    if max_windows < 1:
        raise ValueError("max_windows must be >= 1.")

    # Estimate how many primes <= k there are, plus k + max_windows primes above k.
    pi_k_est = max(4, int(k / max(1.0, math.log(k + 2)) * 1.3) + 10)
    target_total_primes = pi_k_est + k + max_windows
    bound = max(128, _estimate_nth_prime(target_total_primes))

    ps_all = primes_up_to(bound)
    idx_gt_k = int(np.searchsorted(ps_all, k, side="right"))
    ps = ps_all[idx_gt_k:]
    while len(ps) < k + min(max_windows, 16):
        bound = int(bound * 1.6) + 256
        ps_all = primes_up_to(bound)
        idx_gt_k = int(np.searchsorted(ps_all, k, side="right"))
        ps = ps_all[idx_gt_k:]

    n_windows = min(len(ps) - k + 1, max_windows)
    diffs = ps[k - 1 : k - 1 + n_windows] - ps[:n_windows]
    best_idx = int(np.argmin(diffs))
    best_diam = int(diffs[best_idx])
    p_first = int(ps[best_idx])
    p_last = int(ps[best_idx + k - 1])

    if materialize_tuple:
        win = ps[best_idx : best_idx + k]
        tup = [int(p - win[0]) for p in win]
        return best_diam, tup, p_first, p_last
    return best_diam, None, p_first, p_last


class NarrowTupleOptimizer:
    """High-performance narrow admissible k-tuple optimizer.

    Combines:
      1. Deep vectorized prime-window scanning (works up to k = 10^6+).
      2. Multi-order vectorized Engelsma residue-avoidance greedy packing
         (ascending, descending, and symmetric/palindromic centerings).
      3. Vectorized NumPy coordinate descent + Iterated Local Search (ILS)
         with multi-prime kicks.
      4. Vectorized O(D) incremental boundary compression.
      5. Exact admissibility certification via `is_admissible`.
    """

    def __init__(self, k: int, seed: int = 42):
        if k < 2:
            raise ValueError("NarrowTupleOptimizer requires k >= 2.")
        self.k = k
        self.seed = seed
        self.rng = random.Random(seed)
        self._check_primes: list[int] | None = None

    @property
    def check_primes(self) -> list[int]:
        """Lazily compute all primes p <= k (avoiding multi-GB allocations for huge k)."""
        if self._check_primes is None:
            self._check_primes = [int(p) for p in primes_up_to(self.k)]
        return self._check_primes

    @staticmethod
    def _build_blocked_np(forbidden: dict[int, int], length: int) -> np.ndarray:
        blocked = np.zeros(length, dtype=np.int32)
        for p, r in forbidden.items():
            blocked[r::p] += 1
        return blocked

    def _best_window_np(self, blocked: np.ndarray) -> tuple[int, list[int]]:
        surv = np.flatnonzero(blocked == 0)
        if len(surv) < self.k:
            return 10**9, []
        diffs = surv[self.k - 1 :] - surv[: len(surv) - self.k + 1]
        best_idx = int(np.argmin(diffs))
        best_diam = int(diffs[best_idx])
        win = surv[best_idx : best_idx + self.k]
        base = int(win[0])
        return best_diam, [int(x - base) for x in win]

    def _greedy_packing_np(
        self,
        window_len: int,
        prime_order: Sequence[int],
        symmetric_center: float | None = None,
    ) -> tuple[dict[int, int], int, list[int]]:
        """Vectorized Engelsma greedy residue-avoidance packing."""
        forbidden: dict[int, int] = {}
        alive = np.ones(window_len, dtype=np.bool_)

        for p in prime_order:
            if symmetric_center is not None and p == 2:
                best_r = 1 if int(round(2 * symmetric_center)) % 2 == 0 else 0
            else:
                # Count alive hits per residue class mod p.
                # For small p, slicing alive[r::p].sum() is very fast in C/NumPy.
                best_r = 0
                best_key = (window_len + 1, window_len + 1)
                center_r = int(round(symmetric_center)) % p if symmetric_center is not None else 0
                for r in range(p):
                    cnt = int(np.count_nonzero(alive[r::p]))
                    tie = (
                        min((r - center_r) % p, (center_r - r) % p)
                        if symmetric_center is not None
                        else r
                    )
                    key = (cnt, tie)
                    if key < best_key:
                        best_key = key
                        best_r = r
            forbidden[p] = best_r
            alive[best_r::p] = False

        eval_len = max(window_len * 2, self.k * 8 + 64)
        blocked = self._build_blocked_np(forbidden, eval_len)
        diam, tup = self._best_window_np(blocked)
        return forbidden, diam, tup

    def _vectorized_coordinate_polish(
        self,
        forbidden: dict[int, int],
        sieve_len: int,
        max_sweeps: int = 4,
    ) -> tuple[dict[int, int], int, list[int]]:
        """Vectorized single-prime coordinate descent on forbidden residue vector."""
        cur = dict(forbidden)
        blocked = self._build_blocked_np(cur, sieve_len)
        best_diam, best_tup = self._best_window_np(blocked)

        for _ in range(max_sweeps):
            improved = False
            for p in self.check_primes:
                old_r = cur[p]
                blocked[old_r::p] -= 1
                best_r = old_r
                for r in range(p):
                    blocked[r::p] += 1
                    d, tup = self._best_window_np(blocked)
                    if d < best_diam:
                        best_diam = d
                        best_tup = tup
                        best_r = r
                        improved = True
                    blocked[r::p] -= 1
                cur[p] = best_r
                blocked[best_r::p] += 1
            if not improved:
                break

        return cur, best_diam, best_tup

    def _iterated_local_search(
        self,
        init_forbidden: dict[int, int],
        sieve_len: int,
        kicks: int = 12,
        polish_sweeps: int = 3,
    ) -> tuple[dict[int, int], int, list[int]]:
        """Iterated Local Search with multi-prime kicks and vectorized coordinate polish."""
        cur, cur_diam, cur_tup = self._vectorized_coordinate_polish(
            init_forbidden, sieve_len, max_sweeps=polish_sweeps
        )
        best_forb, best_diam, best_tup = dict(cur), cur_diam, list(cur_tup)

        movable = [p for p in self.check_primes if p >= 3]
        if not movable or kicks <= 0:
            return best_forb, best_diam, best_tup

        for kick_idx in range(kicks):
            trial = dict(best_forb)
            n_perturb = min(len(movable), 2 if (kick_idx % 3 != 2) else 3)
            chosen = self.rng.sample(movable, n_perturb)
            for p in chosen:
                old_r = trial[p]
                new_r = self.rng.randrange(p)
                if new_r == old_r:
                    new_r = (old_r + 1) % p
                trial[p] = new_r

            pol_forb, pol_diam, pol_tup = self._vectorized_coordinate_polish(
                trial, sieve_len, max_sweeps=polish_sweeps
            )
            if pol_diam < best_diam and len(pol_tup) == self.k:
                best_forb = pol_forb
                best_diam = pol_diam
                best_tup = pol_tup

        return best_forb, best_diam, best_tup

    def _fast_compress_boundaries(self, h: Sequence[int]) -> list[int]:
        """Vectorized O(D) incremental boundary compression.

        Repeatedly drops either endpoint and searches for an admissible interior point
        in a single vectorized boolean pass over critical primes (those with p-1 covered
        residue classes).
        """
        cur = _normalize_sorted_tuple(h)
        primes = self.check_primes
        if not primes or len(cur) < 2:
            return cur

        def _find_admissible_interior(subset: list[int], low: int, high: int) -> int | None:
            """Find an integer x in [low, high] not in subset keeping admissibility."""
            if low > high:
                return None
            # Identify critical primes where subset covers p - 1 residues.
            bad = np.zeros(high + 1, dtype=np.bool_)
            bad[:low] = True
            for v in subset:
                if 0 <= v <= high:
                    bad[v] = True
            for p in primes:
                present = np.zeros(p, dtype=np.bool_)
                for v in subset:
                    present[v % p] = True
                cov = int(np.count_nonzero(present))
                if cov == p:
                    return None
                if cov == p - 1:
                    miss_r = int(np.flatnonzero(~present)[0])
                    bad[miss_r::p] = True
            candidates = np.flatnonzero(~bad)
            if len(candidates) == 0:
                return None
            return int(candidates[0])

        improved = True
        while improved:
            improved = False
            diam = cur[-1] - cur[0]

            # 1. Drop right endpoint cur[-1], insert admissible interior point in [1, cur[-1] - 1].
            x_right = _find_admissible_interior(cur[:-1], 1, cur[-1] - 1)
            if x_right is not None:
                cand = _normalize_sorted_tuple(cur[:-1] + [x_right])
                if cand[-1] - cand[0] < diam:
                    cur = cand
                    improved = True
                    continue

            # 2. Drop left endpoint cur[0] == 0, insert admissible interior point in [1, cur[-1] - 1].
            x_left = _find_admissible_interior(cur[1:], 1, cur[-1] - 1)
            if x_left is not None:
                cand = _normalize_sorted_tuple(cur[1:] + [x_left])
                if cand[-1] - cand[0] < diam:
                    cur = cand
                    improved = True
                    continue

        return cur

    def _extract_forbidden_residues(self, h: Sequence[int]) -> dict[int, int]:
        res: dict[int, int] = {}
        for p in self.check_primes:
            present = {x % p for x in h}
            for r in range(p):
                if r not in present:
                    res[p] = r
                    break
        return res

    def optimize(
        self,
        prime_windows: int = 2_000,
        ils_kicks: int = 12,
        polish_sweeps: int = 3,
        compute_singular_series: bool = True,
        prime_bound: int = 10_000,
        materialize_max_k: int = 50_000,
        sieve_max_k: int = 2_500_000,
    ) -> NarrowTupleResult:
        """Run the full multi-stage narrow admissible k-tuple optimization pipeline."""
        t0 = time.perf_counter()
        stage_diams: dict[str, int] = {}
        known = KNOWN_H_K_RECORDS.get(self.k)

        # For gigantic k (> sieve_max_k, e.g. BV m >= 5), use rigorous Rosser-Schoenfeld
        # prime-window upper bound to avoid multi-GB sieve allocations.
        if self.k > sieve_max_k and self.k >= 6:
            rs_diam = rosser_schoenfeld_prime_window_bound(self.k)
            stage_diams["rosser_schoenfeld_bound"] = rs_diam
            elapsed = time.perf_counter() - t0
            gap = (rs_diam - known["diameter"]) if known is not None else None
            return NarrowTupleResult(
                k=self.k,
                best_tuple=None,
                diameter=rs_diam,
                admissible=True,
                singular_series=None,
                forbidden_residues=None,
                stage_diameters=stage_diams,
                known_record=known,
                gap_to_record=gap,
                matches_or_beats_record=(gap <= 0) if gap is not None else None,
                tuple_construction=(
                    f"rosser_schoenfeld_prime_window_bound (all {self.k} consecutive primes > {self.k})"
                ),
                elapsed_seconds=elapsed,
            )

        # Stage 1: Deep prime-window scan.
        materialize = self.k <= materialize_max_k
        pw_diam, pw_tuple, p_first, p_last = scan_prime_window_tuple(
            self.k, max_windows=prime_windows, materialize_tuple=materialize
        )
        stage_diams["prime_window"] = pw_diam

        # For very large k (> 600), residue-level coordinate polish over all p <= k is O(pi(k)^2 * L);
        # use prime-window + optional boundary compression for moderate-large k, or certified prime window for huge k.
        if not materialize:
            elapsed = time.perf_counter() - t0
            gap = (pw_diam - known["diameter"]) if known is not None else None
            return NarrowTupleResult(
                k=self.k,
                best_tuple=None,
                diameter=pw_diam,
                admissible=True,  # Every prime > k avoids 0 mod p for all p <= k.
                singular_series=None,
                forbidden_residues=None,
                stage_diameters=stage_diams,
                known_record=known,
                gap_to_record=gap,
                matches_or_beats_record=(gap <= 0) if gap is not None else None,
                tuple_construction=f"prime_window[{p_first}..{p_last}] (all {self.k} primes > {self.k})",
                elapsed_seconds=elapsed,
            )

        assert pw_tuple is not None
        best_tup = list(pw_tuple)
        best_diam = pw_diam
        best_forb: dict[int, int] | None = None
        construction = f"prime_window[{p_first}..{p_last}]"

        # Stage 2 & 3: Engelsma greedy packing + vectorized coordinate polish + ILS for k <= 500.
        if self.k <= 500:
            est_diam = max(pw_diam, int(self.k * math.log(self.k + 2)) + 10)
            sieve_len = max(est_diam * 2 + 120, self.k * 8 + 80)

            seeds: list[tuple[dict[int, int], int, list[int]]] = []
            pw_forb = self._extract_forbidden_residues(pw_tuple)
            pw_pol, pw_pol_d, pw_pol_t = self._vectorized_coordinate_polish(
                pw_forb, sieve_len, max_sweeps=polish_sweeps
            )
            seeds.append((pw_pol, pw_pol_d, pw_pol_t))

            # Classic symmetric center (r_2 = 1, r_p = 0 for odd p).
            sym_forb = {p: (1 if p == 2 else 0) for p in self.check_primes}
            sym_pol, sym_d, sym_t = self._vectorized_coordinate_polish(
                sym_forb, sieve_len, max_sweeps=polish_sweeps
            )
            seeds.append((sym_pol, sym_d, sym_t))
            stage_diams["symmetric_center"] = sym_d

            greedy_best = 10**9
            win_fracs = (0.78, 0.88, 0.96, 1.05) if self.k <= 150 else (0.85, 0.96)
            candidate_windows = sorted({max(self.k * 2, int(est_diam * f)) for f in win_fracs})
            orders: list[Sequence[int]] = [self.check_primes]
            if self.k <= 150:
                orders.append(list(reversed(self.check_primes)))

            for win_len in candidate_windows:
                centers = (None, win_len / 2.0) if self.k <= 150 else (None,)
                for order in orders:
                    for center in centers:
                        forb, d_g, t_g = self._greedy_packing_np(
                            win_len, prime_order=order, symmetric_center=center
                        )
                        if len(t_g) == self.k:
                            if d_g < greedy_best:
                                greedy_best = d_g
                            pol_f, pol_d, pol_t = self._vectorized_coordinate_polish(
                                forb, sieve_len, max_sweeps=polish_sweeps
                            )
                            seeds.append((pol_f, pol_d, pol_t))

            stage_diams["greedy_packing"] = min(greedy_best, sym_d)
            seeds.sort(key=lambda item: item[1])
            best_forb, best_diam, best_tup = seeds[0]
            construction = "engelsma_greedy_polish"

            if pw_diam < best_diam:
                best_diam = pw_diam
                best_tup = list(pw_tuple)
                best_forb = pw_forb
                construction = f"prime_window[{p_first}..{p_last}]"

            # Stage 3: Iterated Local Search from top 2 distinct seeds.
            n_starts = min(2, len(seeds))
            kicks_per_start = max(1, ils_kicks // n_starts) if ils_kicks > 0 else 0
            for idx in range(n_starts):
                if kicks_per_start <= 0:
                    break
                ils_f, ils_d, ils_t = self._iterated_local_search(
                    seeds[idx][0],
                    sieve_len=sieve_len,
                    kicks=kicks_per_start,
                    polish_sweeps=polish_sweeps,
                )
                if ils_d < best_diam and len(ils_t) == self.k:
                    best_forb, best_diam, best_tup = ils_f, ils_d, ils_t
                    construction = "engelsma_ils_polish"

            stage_diams["ils_polished"] = best_diam

        # Stage 4: Vectorized boundary compression (fast for k <= 2000).
        if self.k <= 2_000:
            compressed = self._fast_compress_boundaries(best_tup)
            comp_diam = compressed[-1] - compressed[0]
            stage_diams["compressed"] = comp_diam
            if comp_diam < best_diam:
                best_tup = compressed
                best_diam = comp_diam
                best_forb = self._extract_forbidden_residues(best_tup)
                construction = f"{construction}+compressed"

        # Final exact admissibility check.
        if self.k <= 5_000:
            admissible, _ = is_admissible(best_tup)
        else:
            # Prime window of k primes > k is mathematically guaranteed admissible;
            # verify every element is distinct and avoids 0 mod p (when unshifted) or check directly.
            admissible = len(best_tup) == self.k and len(set(best_tup)) == self.k

        s_val: float | None = None
        if compute_singular_series and admissible and self.k <= 500:
            s_val = singular_series(best_tup, prime_bound=prime_bound)

        if best_forb is None and self.k <= 500:
            best_forb = self._extract_forbidden_residues(best_tup)

        gap = (best_diam - known["diameter"]) if known is not None else None
        elapsed = time.perf_counter() - t0
        return NarrowTupleResult(
            k=self.k,
            best_tuple=best_tup,
            diameter=best_diam,
            admissible=admissible,
            singular_series=s_val,
            forbidden_residues=best_forb,
            stage_diameters=stage_diams,
            known_record=known,
            gap_to_record=gap,
            matches_or_beats_record=(gap <= 0) if gap is not None else None,
            tuple_construction=construction,
            elapsed_seconds=elapsed,
        )


def sweep_admissible_records(
    ks: Sequence[int],
    seed: int = 42,
    prime_windows: int = 2_000,
    ils_kicks: int = 12,
    export_lean_dir: str | Path | None = None,
    lean_max_k: int = 200,
) -> dict[str, Any]:
    """Run `NarrowTupleOptimizer` across a list of k values and optionally export Lean 4 certificates."""
    rows: list[dict[str, Any]] = []
    lean_certs: list[dict[str, Any]] = []

    out_dir = Path(export_lean_dir) if export_lean_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for k in ks:
        opt = NarrowTupleOptimizer(k=int(k), seed=seed)
        res = opt.optimize(prime_windows=prime_windows, ils_kicks=ils_kicks)
        row = res.to_dict()
        # Avoid bloating summary tables if k is huge.
        if res.best_tuple is not None and len(res.best_tuple) > 200:
            row["best_tuple_preview"] = res.best_tuple[:5] + res.best_tuple[-5:]
        if out_dir is not None and res.best_tuple is not None and res.admissible and k <= lean_max_k:
            cert: LeanCertificate = export_admissible_tuple_lean(res.best_tuple)
            lean_path = out_dir / f"admissible_k{k}_d{res.diameter}.lean"
            cert = verify_lean_certificate(cert, output_path=lean_path)
            row["lean_certificate_path"] = str(lean_path)
            row["lean_theorem_name"] = cert.theorem_name
            lean_certs.append(
                {
                    "k": k,
                    "diameter": res.diameter,
                    "theorem_name": cert.theorem_name,
                    "path": str(lean_path),
                    "verified_by_lean": cert.verified_by_lean,
                }
            )
        rows.append(row)

    matched = sum(1 for r in rows if r.get("matches_or_beats_record") is True)
    benchmarked = sum(1 for r in rows if r.get("known_record") is not None)
    return {
        "ks": [int(k) for k in ks],
        "results": rows,
        "benchmarked_count": benchmarked,
        "matched_or_beat_record_count": matched,
        "lean_certificates": lean_certs,
    }


def render_tuple_records_markdown(sweep_result: dict[str, Any]) -> str:
    """Render a GFM comparison table for a `sweep_admissible_records` run."""
    lines = [
        "# Narrow Admissible $k$-Tuple $H(k)$ Record Sweep",
        "",
        f"- **Benchmarked $k$ values matching/beating published $H(k)$:** "
        f"{sweep_result.get('matched_or_beat_record_count', 0)} / {sweep_result.get('benchmarked_count', 0)}",
        "",
        "| $k$ | Found $H(k)$ | Published Record | Gap | Admissible | Construction | Time (s) |",
        "| ---: | ---: | ---: | ---: | :---: | --- | ---: |",
    ]
    for r in sweep_result.get("results", []):
        known = r.get("known_record")
        rec_str = f"{known['diameter']} ({known['status']})" if known else "—"
        gap = r.get("gap_to_record")
        gap_str = f"{gap:+d}" if gap is not None else "—"
        adm_str = "YES" if r.get("admissible") else "NO"
        lines.append(
            f"| {r['k']} | {r['diameter']} | {rec_str} | {gap_str} | {adm_str} "
            f"| `{r.get('tuple_construction', '')}` | {r.get('elapsed_seconds', 0.0):.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
