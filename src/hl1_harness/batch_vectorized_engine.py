"""Phase 13 Ultra Instinct Speedup: Batch-Vectorized Sieve Proxy & Real-FFT Circle Method Lab.

Provides two drop-in accelerated engines matching the reference implementations to machine precision:
1. `BatchSieveProxy`:
   Evaluates an entire population batch of P candidate (A, B, beta, T) single-pole sieve
   parameter tuples simultaneously in a single 2D/3D NumPy broadcast pass (computing G(u_m),
   gamma_2, MGF Lambda(theta) on a shared grid, and layer-cake Chernoff lower bounds for all
   P candidates at once with zero per-candidate Python loops).
   Includes deterministic batch evolutionary search (`evolve_batch` -> `BatchEvolutionResult`).

2. `FastRealFFTCircleLab`:
   Drop-in accelerated Hardy-Littlewood Circle Method evaluator using `scipy.fft.rfft`,
   exploiting Hermitian symmetry of real-valued arithmetic weights (Lambda, 1 + lambda,
   1 - lambda, pretentious chi twists) for ~2x faster transforms and half the spectral memory
   while matching `CircleMethodLab` Parseval, major-arc, and minor-arc integrals to < 1e-9
   and preserving full parity-honesty auditing.
   Includes `benchmark_rfft_vs_fft` (-> `RFFTBenchmarkResult`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from hl1_harness.adversarial_oracle import compute_spf_and_liouville, real_character_mod_p
from hl1_harness.circle_method import (
    ArcDecompositionResult,
    CircleMethodComparison,
    CircleMethodConfig,
    CircleMethodLab,
)
from hl1_harness.functional_sieve_evolver import (
    FunctionalSieveProgram,
    compute_layers_and_thetas_program,
)
from hl1_harness.singular_series import singular_series


# ---------------------------------------------------------------------------
# 1. Batch-Vectorized Layer-Cake Sieve Proxy
# ---------------------------------------------------------------------------


@dataclass
class BatchEvolutionResult:
    """Result of deterministic batch-vectorized evolutionary search over (A, B, beta, T)."""

    k: int
    generations: int
    pop_size: int
    seed: int
    n_layers: int
    n_quad: int
    total_evals: int
    initial_best_score: float
    best_params: dict[str, float]
    best_score: float
    elapsed_seconds: float
    evals_per_sec: float
    speedup_vs_scalar: float
    history: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown(self) -> str:
        p = self.best_params
        lines = [
            f"## Batch-Vectorized Sieve Evolution (k={self.k})",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Generations | {self.generations} |",
            f"| Population size | {self.pop_size} |",
            f"| Seed | {self.seed} |",
            f"| Grid (`n_layers`, `n_quad`) | ({self.n_layers}, {self.n_quad}) |",
            f"| Total evaluations | {self.total_evals} |",
            f"| Initial best M_k proxy | {self.initial_best_score:.6f} |",
            f"| Final best M_k proxy | {self.best_score:.6f} |",
            f"| Throughput (evals/sec) | {self.evals_per_sec:,.1f} |",
            f"| Speedup vs scalar loop | {self.speedup_vs_scalar:.2f}x |",
            f"| Elapsed (s) | {self.elapsed_seconds:.4f} |",
            "",
            "### Best Single-Pole Parameters",
            "",
            f"- `A` = {p['A']:.6g}",
            f"- `B` = {p['B']:.6g}",
            f"- `beta` = {p['beta']:.6g}",
            f"- `T` = {p['T']:.6g}",
        ]
        return "\n".join(lines)


class BatchSieveProxy:
    """Batch-vectorized float64 layer-cake Chernoff proxy for single-pole sieve weights.

    Single-pole weight family on [0, T]:
        g(t) = exp(-B * t) * (1 + A * t)^(-beta),   A > 0, B >= 0, beta > 0, 0 < T < 1.
    """

    def __init__(self) -> None:
        self._gl_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get_gauss_legendre(self, n_quad: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._gl_cache.get(n_quad)
        if cached is not None:
            return cached
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        gl_u01 = 0.5 * (nodes + 1.0)
        gl_w01 = 0.5 * weights
        self._gl_cache[n_quad] = (gl_u01, gl_w01)
        return gl_u01, gl_w01

    def score_batch(
        self,
        k: int,
        params_array: np.ndarray,
        *,
        n_layers: int = 32,
        n_quad: int = 12,
    ) -> np.ndarray:
        """Evaluate M_k layer-cake Chernoff proxy for a batch of P (A, B, beta, T) tuples.

        Parameters
        ----------
        k:
            Tuple size (k >= 2).
        params_array:
            Array of shape (P, 4) with columns [A, B, beta, T].
        n_layers:
            Number of hybrid log+linear layer-cake grid segments.
        n_quad:
            Gauss-Legendre quadrature nodes per segment.

        Returns
        -------
        np.ndarray of shape (P,) with float64 M_k proxy lower bounds (0.0 for invalid entries).
        """
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if n_layers < 4:
            raise ValueError(f"n_layers must be >= 4, got {n_layers}")
        if n_quad < 2:
            raise ValueError(f"n_quad must be >= 2, got {n_quad}")

        params = np.asarray(params_array, dtype=np.float64)
        if params.ndim == 1:
            params = params.reshape(1, -1)
        if params.ndim != 2 or params.shape[1] != 4:
            raise ValueError(
                f"params_array must have shape (P, 4) for (A, B, beta, T), got {params.shape}"
            )

        P = params.shape[0]
        if P == 0:
            return np.empty(0, dtype=np.float64)

        A_raw = params[:, 0]
        B_raw = params[:, 1]
        beta_raw = params[:, 2]
        T_raw = params[:, 3]

        valid = (
            np.isfinite(A_raw)
            & np.isfinite(B_raw)
            & np.isfinite(beta_raw)
            & np.isfinite(T_raw)
            & (A_raw > 0.0)
            & (B_raw >= 0.0)
            & (beta_raw > 0.0)
            & (T_raw > 1e-8)
            & (T_raw < 0.9999)
        )

        # Replace invalid entries with safe placeholders to prevent NaN/Inf warnings.
        A = np.where(valid, A_raw, 1.0)[:, None]       # (P, 1)
        B = np.where(valid, B_raw, 1.0)[:, None]       # (P, 1)
        beta = np.where(valid, beta_raw, 1.0)[:, None] # (P, 1)
        T = np.where(valid, T_raw, 0.1)[:, None]       # (P, 1)

        # 1. Build hybrid log+linear layer grid u_grid of shape (P, n_seg + 1)
        #    matching compute_layers_and_thetas_program exactly.
        half_m = max(4, n_layers // 2)
        lin_m = max(2, n_layers - half_m)

        alpha_ref = np.log1p(A * T)  # (P, 1)
        frac_log = np.linspace(0.0, 1.0, half_m + 1, dtype=np.float64)[1:-1][None, :]
        frac_lin = np.linspace(0.0, 1.0, lin_m + 1, dtype=np.float64)[1:-1][None, :]

        u_log_in = np.expm1(alpha_ref * frac_log) / A  # (P, half_m - 1)
        u_lin_in = T * frac_lin                         # (P, lin_m - 1)
        zeros = np.zeros((P, 1), dtype=np.float64)

        u_grid = np.concatenate((zeros, u_log_in, u_lin_in, T), axis=1)
        u_grid.sort(axis=1)
        u_grid[:, 0] = 0.0
        u_grid[:, -1] = T[:, 0]
        n_seg = u_grid.shape[1] - 1

        # 2. Vectorized Gauss-Legendre quadrature in log-warped coordinate s = log(1 + A*t)
        #    over all (P, n_seg, n_quad) nodes in a single 3D broadcast pass.
        gl_u01, gl_w01 = self._get_gauss_legendre(n_quad)
        s_grid = np.log1p(A * u_grid)              # (P, n_seg + 1)
        s0 = s_grid[:, :-1, None]                  # (P, n_seg, 1)
        ds = s_grid[:, 1:, None] - s0              # (P, n_seg, 1)

        s = s0 + ds * gl_u01[None, None, :]        # (P, n_seg, n_quad)
        A_3d = A[:, :, None]
        B_3d = B[:, :, None]
        beta_3d = beta[:, :, None]

        dt_w = (ds * gl_w01[None, None, :]) * np.exp(s) / A_3d
        t = np.expm1(s) / A_3d
        # g(t) = exp(-B*t) * (1 + A*t)^(-beta) = exp(-B*t - beta*s)
        g = np.exp(-B_3d * t - beta_3d * s)

        seg_G = np.sum(dt_w * g, axis=2)           # (P, n_seg)
        G_pos = np.cumsum(seg_G, axis=1)           # (P, n_seg)
        gamma1 = G_pos[:, -1]                      # (P,)

        Q = n_seg * n_quad
        ts = t.reshape(P, Q)                       # (P, Q)
        g2_raw = (dt_w * (g * g)).reshape(P, Q)    # (P, Q)
        gamma2 = np.sum(g2_raw, axis=1)            # (P,)

        good = (
            valid
            & (gamma1 > 0.0)
            & (gamma2 > 0.0)
            & np.isfinite(gamma1)
            & np.isfinite(gamma2)
        )
        gamma2_safe = np.where(good, gamma2, 1.0)
        g2_w = g2_raw / gamma2_safe[:, None]       # (P, Q)
        ts_g2_w = ts * g2_w                        # (P, Q)
        mean_X = np.sum(ts_g2_w, axis=1)           # (P,)

        # Pack [g2_w, ts * g2_w] into (P, Q, 2) for single BLAS matmul per iteration.
        W = np.stack((g2_w, ts_g2_w), axis=2)      # (P, Q, 2)

        # 3. Vectorized Chernoff tilt optimization across all (P, n_seg) layers simultaneously.
        thresh = 1.0 - u_grid[:, 1:]               # (P, n_seg)
        km1 = float(k - 1)
        active = good[:, None] & (thresh > km1 * mean_X[:, None])
        target_mean = thresh / km1

        th_lo = np.zeros((P, n_seg), dtype=np.float64)
        th_hi = np.ones((P, n_seg), dtype=np.float64)

        # Exponential bracketing (exact vectorized match to scalar doubling loop).
        need_double = active.copy()
        ts_b = ts[:, None, :]                      # (P, 1, Q)
        for _ in range(18):
            if not np.any(need_double):
                break
            mx = th_hi * T                         # (P, n_seg)
            ez = np.exp(th_hi[:, :, None] * ts_b - mx[:, :, None])
            moments = np.matmul(ez, W)             # (P, n_seg, 2)
            denom = moments[:, :, 0]
            numer = moments[:, :, 1]
            still_need = (
                need_double
                & (denom > 0.0)
                & (numer < target_mean * denom)
                & (th_hi <= 1e5)
            )
            th_hi = np.where(still_need, th_hi * 2.0, th_hi)
            need_double = still_need

        # 24-step vectorized bisection matching compute_layers_and_thetas_program.
        if np.any(active):
            for _ in range(24):
                th_mid = 0.5 * (th_lo + th_hi)
                mx = th_mid * T
                ez = np.exp(th_mid[:, :, None] * ts_b - mx[:, :, None])
                moments = np.matmul(ez, W)
                denom = moments[:, :, 0]
                numer = moments[:, :, 1]
                go_right = active & (denom > 0.0) & (numer < target_mean * denom)
                th_lo = np.where(go_right, th_mid, th_lo)
                th_hi = np.where(active & ~go_right, th_mid, th_hi)

        th = np.where(active, 0.5 * (th_lo + th_hi), 0.0)
        mx = th * T
        ez = np.exp(th[:, :, None] * ts_b - mx[:, :, None])
        s_val = np.matmul(ez, g2_w[:, :, None])[:, :, 0]

        valid_q = active & (s_val > 0.0) & np.isfinite(s_val)
        s_val_safe = np.where(valid_q, s_val, 1.0)
        log_mgf = mx + np.log(s_val_safe)
        log_p = -th * thresh + km1 * log_mgf
        p_tail = np.where(log_p >= 0.0, 1.0, np.exp(np.minimum(log_p, 0.0)))
        qs = np.where(valid_q, np.maximum(0.0, 1.0 - p_tail), 0.0)

        # Enforce non-increasing survival probabilities q_1 >= q_2 >= ... >= q_M.
        qs = np.minimum.accumulate(qs, axis=1)

        # 4. Layer-cake summation by parts for all P candidates at once.
        eff = (G_pos[:, -1] ** 2) * qs[:, -1]
        if n_seg > 1:
            eff = eff + np.sum((G_pos[:, :-1] ** 2) * (qs[:, :-1] - qs[:, 1:]), axis=1)

        scores = np.where(good & (eff > 0.0), float(k) * eff / gamma2_safe, 0.0)
        return scores

    @staticmethod
    def score_scalar_reference(
        k: int,
        params_array: np.ndarray,
        *,
        n_layers: int = 32,
        n_quad: int = 12,
    ) -> np.ndarray:
        """Scalar reference loop delegating each candidate to compute_layers_and_thetas_program."""
        params = np.asarray(params_array, dtype=np.float64)
        if params.ndim == 1:
            params = params.reshape(1, -1)
        out = np.zeros(params.shape[0], dtype=np.float64)
        for i in range(params.shape[0]):
            A, B, beta, T = (float(params[i, 0]), float(params[i, 1]), float(params[i, 2]), float(params[i, 3]))
            if A <= 0.0 or B < 0.0 or beta <= 0.0 or T <= 1e-8 or T >= 0.9999:
                out[i] = 0.0
                continue
            prog = FunctionalSieveProgram.from_single_pole(A=A, B=B, beta=beta, T=T)
            mk_est, _, _ = compute_layers_and_thetas_program(
                prog, k, n_layers=n_layers, quad_nodes=n_quad
            )
            out[i] = mk_est
        return out

    def evolve_batch(
        self,
        k: int,
        *,
        generations: int = 10,
        pop_size: int = 32,
        seed: int = 42,
        n_layers: int = 32,
        n_quad: int = 12,
    ) -> BatchEvolutionResult:
        """Deterministic batch-vectorized evolutionary optimization of single-pole (A, B, beta, T).

        Evaluates each generation's entire population in a single `score_batch` call and
        measures throughput and speedup against the scalar reference loop.
        """
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if generations < 1:
            raise ValueError(f"generations must be >= 1, got {generations}")
        if pop_size < 4:
            raise ValueError(f"pop_size must be >= 4, got {pop_size}")

        rng = np.random.default_rng(seed)

        # Bounds: A in [0.5, 500], B in [0.0, 25.0], beta in [0.25, 3.0], T in [0.02, 0.80]
        A_lo, A_hi = 0.5, 500.0
        B_lo, B_hi = 0.0, 25.0
        beta_lo, beta_hi = 0.25, 3.0
        T_lo, T_hi = 0.02, 0.80

        # Initial diverse population (log-uniform A, T; uniform beta, B).
        pop = np.empty((pop_size, 4), dtype=np.float64)
        pop[:, 0] = np.exp(rng.uniform(math.log(2.0), math.log(max(40.0, 2.0 * k)), size=pop_size))
        pop[:, 1] = rng.uniform(0.0, 6.0, size=pop_size)
        pop[:, 2] = rng.uniform(0.5, 2.0, size=pop_size)
        pop[:, 3] = np.exp(rng.uniform(math.log(0.05), math.log(0.55), size=pop_size))

        n_elite = max(2, pop_size // 4)
        history: list[dict[str, float]] = []

        t0 = time.perf_counter()
        scores = self.score_batch(k, pop, n_layers=n_layers, n_quad=n_quad)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        initial_best_score = best_score
        best_vec = pop[best_idx].copy()

        history.append(
            {
                "generation": 0.0,
                "best_score": best_score,
                "mean_score": float(np.mean(scores)),
            }
        )

        for gen in range(1, generations + 1):
            order = np.argsort(scores)[::-1]
            elites = pop[order[:n_elite]]

            # Decaying mutation scale across generations.
            scale = 0.35 * (0.85 ** (gen - 1))
            n_children = pop_size - n_elite
            parent_idx = rng.integers(0, n_elite, size=n_children)
            children = elites[parent_idx].copy()

            # Vectorized multiplicative perturbations on A, beta, T and hybrid on B.
            children[:, 0] = np.clip(
                children[:, 0] * np.exp(rng.normal(0.0, scale, size=n_children)),
                A_lo,
                A_hi,
            )
            children[:, 1] = np.clip(
                children[:, 1] * np.exp(rng.normal(0.0, scale, size=n_children))
                + rng.normal(0.0, 0.25 * scale, size=n_children),
                B_lo,
                B_hi,
            )
            children[:, 2] = np.clip(
                children[:, 2] + rng.normal(0.0, 0.30 * scale, size=n_children),
                beta_lo,
                beta_hi,
            )
            children[:, 3] = np.clip(
                children[:, 3] * np.exp(rng.normal(0.0, 0.45 * scale, size=n_children)),
                T_lo,
                T_hi,
            )

            pop = np.vstack((elites, children))
            scores = self.score_batch(k, pop, n_layers=n_layers, n_quad=n_quad)

            gen_best_idx = int(np.argmax(scores))
            gen_best = float(scores[gen_best_idx])
            if gen_best > best_score:
                best_score = gen_best
                best_vec = pop[gen_best_idx].copy()

            history.append(
                {
                    "generation": float(gen),
                    "best_score": best_score,
                    "mean_score": float(np.mean(scores)),
                }
            )

        elapsed = max(time.perf_counter() - t0, 1e-9)
        total_evals = (generations + 1) * pop_size
        evals_per_sec = total_evals / elapsed

        # Apples-to-apples speedup benchmark on a slice of the final population.
        bench_n = min(pop_size, 16)
        bench_pop = pop[:bench_n]
        t_batch_s = time.perf_counter()
        self.score_batch(k, bench_pop, n_layers=n_layers, n_quad=n_quad)
        t_batch = max(time.perf_counter() - t_batch_s, 1e-9)

        t_scalar_s = time.perf_counter()
        self.score_scalar_reference(k, bench_pop, n_layers=n_layers, n_quad=n_quad)
        t_scalar = max(time.perf_counter() - t_scalar_s, 1e-9)

        speedup_vs_scalar = t_scalar / t_batch

        best_params = {
            "A": float(best_vec[0]),
            "B": float(best_vec[1]),
            "beta": float(best_vec[2]),
            "T": float(best_vec[3]),
        }

        return BatchEvolutionResult(
            k=k,
            generations=generations,
            pop_size=pop_size,
            seed=seed,
            n_layers=n_layers,
            n_quad=n_quad,
            total_evals=total_evals,
            initial_best_score=initial_best_score,
            best_params=best_params,
            best_score=best_score,
            elapsed_seconds=elapsed,
            evals_per_sec=evals_per_sec,
            speedup_vs_scalar=speedup_vs_scalar,
            history=history,
        )


# ---------------------------------------------------------------------------
# 2. Real-FFT (`scipy.fft.rfft`) Circle Method Engine
# ---------------------------------------------------------------------------


@dataclass
class RFFTBenchmarkResult:
    """Timing and numerical exactness comparison between scipy.fft.rfft and np.fft.fft."""

    x: int
    shift_h: int
    fft_size: int
    rfft_bins: int
    repeats: int
    fft_time_ms: float
    rfft_time_ms: float
    speedup: float
    memory_ratio: float
    max_abs_diff_parseval: float
    max_abs_diff_major: float
    max_abs_diff_minor_signed: float
    max_abs_diff_minor_l2: float
    exact_match: bool
    model_diffs: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown(self) -> str:
        lines = [
            f"## Real-FFT (`scipy.fft.rfft`) vs Full-FFT Circle Method Benchmark (x={self.x}, h={self.shift_h})",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Full FFT size N | {self.fft_size:,} |",
            f"| Half-spectrum RFFT bins (N/2 + 1) | {self.rfft_bins:,} |",
            f"| Spectral memory ratio | {self.memory_ratio:.3f}x |",
            f"| Full `np.fft.fft` avg time (ms) | {self.fft_time_ms:.3f} |",
            f"| Real `scipy.fft.rfft` avg time (ms) | {self.rfft_time_ms:.3f} |",
            f"| Speedup | {self.speedup:.2f}x |",
            f"| Max |diff| Parseval total | {self.max_abs_diff_parseval:.3e} |",
            f"| Max |diff| Major arc integral | {self.max_abs_diff_major:.3e} |",
            f"| Max |diff| Minor arc signed | {self.max_abs_diff_minor_signed:.3e} |",
            f"| Max |diff| Minor arc L^2 wall | {self.max_abs_diff_minor_l2:.3e} |",
            f"| Exact match (< 1e-9) | {'PASS' if self.exact_match else 'FAIL'} |",
            "",
            "### Per-Model Maximum Absolute Discrepancies",
            "",
            "| Model | Parseval | Major | Minor Signed | Minor L^2 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for model_name, diffs in self.model_diffs.items():
            lines.append(
                f"| `{model_name}` | {diffs['parseval_total']:.3e} | "
                f"{diffs['major_arc_integral']:.3e} | {diffs['minor_arc_signed']:.3e} | "
                f"{diffs['minor_arc_l2_wall']:.3e} |"
            )
        return "\n".join(lines)


class FastRealFFTCircleLab:
    """Drop-in Real-FFT (`scipy.fft.rfft`) Hardy-Littlewood Circle Method Laboratory.

    Exploits Hermitian symmetry S(N - j) = conj(S(j)) for real-valued weights w(n),
    computing exact Parseval totals, major-arc integrals, minor-arc signed integrals,
    and minor-arc L^2 walls using only the non-negative half-spectrum j in [0, N/2]
    with multiplicity weights [1, 2, 2, ..., 2, 1].
    """

    def __init__(self, config: CircleMethodConfig | None = None):
        self.config = config if config is not None else CircleMethodConfig()
        if self.config.x < 4:
            raise ValueError(f"x must be >= 4, got {self.config.x}")
        if self.config.shift_h < 1 or self.config.shift_h >= self.config.x:
            raise ValueError(f"shift_h must satisfy 1 <= shift_h < x, got {self.config.shift_h}")
        if self.config.major_Q < 1:
            raise ValueError(f"major_Q must be >= 1, got {self.config.major_Q}")
        if self.config.major_delta <= 0.0:
            raise ValueError(f"major_delta must be > 0, got {self.config.major_delta}")
        if self.config.pretentious_q < 3:
            raise ValueError(
                f"pretentious_q must be an odd prime >= 3, got {self.config.pretentious_q}"
            )

        self.x = self.config.x
        self.shift_h = self.config.shift_h
        self.major_Q = self.config.major_Q
        self.major_delta = self.config.major_delta
        self.z_rough = (
            self.config.z_rough
            if self.config.z_rough is not None
            else max(5, int(self.x ** 0.25))
        )
        self.pretentious_q = self.config.pretentious_q

        # Power-of-2 zero-padded FFT size N guarantees zero circular wrap-around and even N.
        self.fft_size = 1 << math.ceil(math.log2(2 * self.x + self.shift_h + 2))
        self.rfft_bins = self.fft_size // 2 + 1

        # Half-spectrum grid alpha_j = j / N for j = 0 .. N/2.
        self.alpha_half = np.arange(self.rfft_bins, dtype=np.float64) / self.fft_size
        self.phase_cos_half = np.cos(2.0 * np.pi * self.shift_h * self.alpha_half)

        # Hermitian multiplicity weights: 1 at DC (j=0) and Nyquist (j=N/2), 2 for interior bins.
        self.multiplicity = np.full(self.rfft_bins, 2.0, dtype=np.float64)
        self.multiplicity[0] = 1.0
        self.multiplicity[-1] = 1.0
        self._norm_mult = self.multiplicity / float(self.fft_size)

        self.major_mask_half = self._build_major_arc_mask_half()
        self.major_fraction = float(np.sum(self.multiplicity[self.major_mask_half])) / self.fft_size

        self.singular_series_val = singular_series([0, self.shift_h])
        self.hl1_prediction = self.singular_series_val * self.x

        # Precompute arithmetic sequences up to x (exact match to CircleMethodLab).
        self.spf, self.omega, self.liouville = compute_spf_and_liouville(self.x)
        self.von_mangoldt = self._build_von_mangoldt()
        self.parity_even, self.parity_odd = self._build_parity_models()
        self.pretentious_chi = self._build_pretentious_model()

    def _build_major_arc_mask_half(self) -> np.ndarray:
        """Build boolean major-arc mask on the half-spectrum [0, N/2] exploiting symmetry."""
        n_fft = self.fft_size
        half_n = n_fft // 2
        mask = np.zeros(self.rfft_bins, dtype=bool)
        for q in range(1, self.major_Q + 1):
            half_width = self.major_delta / (q * self.x)
            half_bins = half_width * n_fft
            # Only a in [0, q // 2] needed; conjugate arcs (q - a)/q fold onto the same half-bins.
            for a in range(q // 2 + 1):
                if math.gcd(a, q) != 1:
                    continue
                center = (a * n_fft) / q
                lo = int(math.ceil(center - half_bins - 1e-12))
                hi = int(math.floor(center + half_bins + 1e-12))
                if hi >= lo:
                    idx_mod = np.arange(lo, hi + 1, dtype=np.int64) % n_fft
                    alpha_raw = idx_mod.astype(np.float64) / n_fft
                    dist = np.abs(alpha_raw - (a / q))
                    dist = np.minimum(dist, 1.0 - dist)
                    keep = dist <= half_width + 1e-15
                    idx_keep = idx_mod[keep]
                    idx_half = np.where(idx_keep <= half_n, idx_keep, n_fft - idx_keep)
                    mask[idx_half] = True
        return mask

    def _build_von_mangoldt(self) -> np.ndarray:
        lam = np.zeros(self.x + 1, dtype=np.float64)
        primes = np.flatnonzero(self.spf[2:] == np.arange(2, self.x + 1)) + 2
        for p in primes:
            p_int = int(p)
            log_p = math.log(p_int)
            pk = p_int
            while pk <= self.x:
                lam[pk] = log_p
                pk *= p_int
        return lam

    def _build_parity_models(self) -> tuple[np.ndarray, np.ndarray]:
        rough = np.zeros(self.x + 1, dtype=bool)
        rough[2:] = self.spf[2:] >= self.z_rough

        even_raw = (rough & (self.liouville == 1)).astype(np.float64)
        odd_raw = (rough & (self.liouville == -1)).astype(np.float64)

        target_mass = float(np.sum(self.von_mangoldt))
        even_sum = float(np.sum(even_raw))
        odd_sum = float(np.sum(odd_raw))

        even_weights = even_raw * (target_mass / even_sum) if even_sum > 0.0 else even_raw
        odd_weights = odd_raw * (target_mass / odd_sum) if odd_sum > 0.0 else odd_raw
        return even_weights, odd_weights

    def _build_pretentious_model(self) -> np.ndarray:
        chi = real_character_mod_p(self.x, self.pretentious_q)
        return self.von_mangoldt * (1.0 - chi) * 0.5

    def _normalize_weight_array(self, weights: np.ndarray) -> np.ndarray:
        arr = np.asarray(weights, dtype=np.float64).ravel()
        if arr.shape[0] == self.x:
            out = np.zeros(self.x + 1, dtype=np.float64)
            out[1:] = arr
            return out
        if arr.shape[0] >= self.x + 1:
            out = arr[: self.x + 1].copy()
            out[0] = 0.0
            return out
        raise ValueError(f"weights length {arr.shape[0]} < x = {self.x}")

    def analyze_sequence(
        self,
        weights: np.ndarray,
        model_name: str = "custom",
        hl1_prediction: float | None = None,
    ) -> ArcDecompositionResult:
        """Decompose shift-h correlation into major and minor arcs using scipy.fft.rfft."""
        w = self._normalize_weight_array(weights)
        h = self.shift_h

        exact_corr = float(np.dot(w[1 : self.x - h + 1], w[1 + h : self.x + 1]))

        spectrum = sp_fft.rfft(w, n=self.fft_size)
        power_w = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag) * self._norm_mult
        integrand_w = power_w * self.phase_cos_half

        parseval_total = float(np.sum(integrand_w))
        major_integral = float(np.sum(integrand_w[self.major_mask_half]))
        minor_signed = float(np.sum(integrand_w[~self.major_mask_half]))
        minor_l2_wall = float(np.sum(power_w[~self.major_mask_half]))

        phase_cancel = (abs(minor_signed) / minor_l2_wall) if minor_l2_wall > 0.0 else 0.0
        hl1_pred = self.hl1_prediction if hl1_prediction is None else float(hl1_prediction)
        major_to_hl1 = (major_integral / hl1_pred) if hl1_pred > 0.0 else 0.0

        return ArcDecompositionResult(
            model_name=model_name,
            x=self.x,
            shift_h=h,
            fft_size=self.fft_size,
            major_Q=self.major_Q,
            major_fraction=self.major_fraction,
            exact_correlation=exact_corr,
            parseval_total=parseval_total,
            major_arc_integral=major_integral,
            minor_arc_signed=minor_signed,
            minor_arc_l2_wall=minor_l2_wall,
            phase_cancellation_ratio=phase_cancel,
            hl1_prediction=hl1_pred,
            major_to_hl1_ratio=major_to_hl1,
        )

    def run_adversarial_comparison(
        self,
        custom_weights: np.ndarray | None = None,
        custom_name: str | None = None,
    ) -> CircleMethodComparison:
        """Run circle method arc decomposition across true primes and adversarial models."""
        vm_res = self.analyze_sequence(self.von_mangoldt, model_name="von_mangoldt")
        even_res = self.analyze_sequence(self.parity_even, model_name="parity_even")
        odd_res = self.analyze_sequence(self.parity_odd, model_name="parity_odd")
        pret_res = self.analyze_sequence(self.pretentious_chi, model_name="pretentious_chi")

        custom_res: ArcDecompositionResult | None = None
        if custom_weights is not None:
            name = custom_name if custom_name else "custom"
            custom_res = self.analyze_sequence(custom_weights, model_name=name)

        parseval_barrier_ratio = (
            vm_res.minor_arc_l2_wall / vm_res.hl1_prediction
            if vm_res.hl1_prediction > 0.0
            else 0.0
        )

        diagnostics: list[str] = [
            (
                f"Major arcs (Q={self.major_Q}, delta={self.major_delta}, "
                f"measure={vm_res.major_fraction:.4%}) capture "
                f"{vm_res.major_to_hl1_ratio:.3f}x of HL1 prediction "
                f"S({{0, {self.shift_h}}})*x = {vm_res.hl1_prediction:.1f}."
            ),
            (
                f"L^2 PARSEVAL WALL: unsigned minor-arc mass int_m |S(alpha)|^2 dalpha = "
                f"{vm_res.minor_arc_l2_wall:.1f} is {parseval_barrier_ratio:.2f}x larger than "
                f"the HL1 main term (scales as O(log x)). Triangle inequality fails."
            ),
            (
                f"PHASE CANCELLATION: signed minor-arc integral = {vm_res.minor_arc_signed:.1f} "
                f"(|signed| / L^2 wall = {vm_res.phase_cancellation_ratio:.4f}), proving "
                f"oscillation from e(-{self.shift_h}*alpha) is essential."
            ),
            (
                f"PARITY BARRIER ON CIRCLE METHOD: zero-prime parity_even (z={self.z_rough}) "
                f"achieves exact correlation {even_res.exact_correlation:.1f} and "
                f"major/HL1 ratio {even_res.major_to_hl1_ratio:.3f} vs parity_odd "
                f"major/HL1 ratio {odd_res.major_to_hl1_ratio:.3f}."
            ),
            (
                f"PRETENTIOUS TWIST (mod {self.pretentious_q}): exact correlation "
                f"{pret_res.exact_correlation:.1f}, major/HL1 ratio {pret_res.major_to_hl1_ratio:.3f}."
            ),
        ]

        return CircleMethodComparison(
            config=self.config,
            von_mangoldt=vm_res,
            parity_even=even_res,
            parity_odd=odd_res,
            pretentious_chi=pret_res,
            custom=custom_res,
            parseval_barrier_ratio=parseval_barrier_ratio,
            diagnostics=diagnostics,
        )

    @staticmethod
    def benchmark_rfft_vs_fft(
        x: int = 4096,
        shift_h: int = 2,
        *,
        repeats: int = 5,
    ) -> RFFTBenchmarkResult:
        """Benchmark FastRealFFTCircleLab vs CircleMethodLab for timing and numerical exactness."""
        return benchmark_rfft_vs_fft(x=x, shift_h=shift_h, repeats=repeats)


def benchmark_rfft_vs_fft(
    x: int = 4096,
    shift_h: int = 2,
    *,
    repeats: int = 5,
) -> RFFTBenchmarkResult:
    """Compare timing and numerical exactness of `FastRealFFTCircleLab` vs `CircleMethodLab`."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    cfg = CircleMethodConfig(x=x, shift_h=shift_h)
    ref_lab = CircleMethodLab(cfg)
    fast_lab = FastRealFFTCircleLab(cfg)

    # Exactness audit across all 4 models (Lambda, 1 + lambda, 1 - lambda, pretentious chi).
    ref_cmp = ref_lab.run_adversarial_comparison()
    fast_cmp = fast_lab.run_adversarial_comparison()

    pairs = [
        ("von_mangoldt", ref_cmp.von_mangoldt, fast_cmp.von_mangoldt),
        ("parity_even", ref_cmp.parity_even, fast_cmp.parity_even),
        ("parity_odd", ref_cmp.parity_odd, fast_cmp.parity_odd),
        ("pretentious_chi", ref_cmp.pretentious_chi, fast_cmp.pretentious_chi),
    ]

    model_diffs: dict[str, dict[str, float]] = {}
    max_parseval = 0.0
    max_major = 0.0
    max_minor_signed = 0.0
    max_minor_l2 = 0.0

    for name, r_res, f_res in pairs:
        d_p = abs(r_res.parseval_total - f_res.parseval_total)
        d_m = abs(r_res.major_arc_integral - f_res.major_arc_integral)
        d_ms = abs(r_res.minor_arc_signed - f_res.minor_arc_signed)
        d_ml2 = abs(r_res.minor_arc_l2_wall - f_res.minor_arc_l2_wall)
        model_diffs[name] = {
            "parseval_total": d_p,
            "major_arc_integral": d_m,
            "minor_arc_signed": d_ms,
            "minor_arc_l2_wall": d_ml2,
        }
        max_parseval = max(max_parseval, d_p)
        max_major = max(max_major, d_m)
        max_minor_signed = max(max_minor_signed, d_ms)
        max_minor_l2 = max(max_minor_l2, d_ml2)

    # Timing comparison over repeated full adversarial runs (warm-up already done above).
    t0 = time.perf_counter()
    for _ in range(repeats):
        ref_lab.run_adversarial_comparison()
    fft_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t1 = time.perf_counter()
    for _ in range(repeats):
        fast_lab.run_adversarial_comparison()
    rfft_ms = (time.perf_counter() - t1) * 1000.0 / repeats

    speedup = fft_ms / max(rfft_ms, 1e-9)
    memory_ratio = fast_lab.rfft_bins / float(fast_lab.fft_size)
    exact_match = max(max_parseval, max_major, max_minor_signed, max_minor_l2) < 1e-9

    return RFFTBenchmarkResult(
        x=x,
        shift_h=shift_h,
        fft_size=fast_lab.fft_size,
        rfft_bins=fast_lab.rfft_bins,
        repeats=repeats,
        fft_time_ms=fft_ms,
        rfft_time_ms=rfft_ms,
        speedup=speedup,
        memory_ratio=memory_ratio,
        max_abs_diff_parseval=max_parseval,
        max_abs_diff_major=max_major,
        max_abs_diff_minor_signed=max_minor_signed,
        max_abs_diff_minor_l2=max_minor_l2,
        exact_match=exact_match,
        model_diffs=model_diffs,
    )
