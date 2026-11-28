"""Phase 3 high-precision Maynard-Tao sieve, separable product sieve, and Engelsma tuple searcher."""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import mpmath
import numpy as np

from hl1_harness.sieve_optimizer import MaynardTaoSieve
from hl1_harness.singular_series import is_admissible, primes_up_to, singular_series


# ---------------------------------------------------------------------------
# 1. Arbitrary-Precision Maynard-Tao Polynomial Sieve (mpmath)
# ---------------------------------------------------------------------------


@dataclass
class HighPrecisionSieveResult:
    k: int
    degree: int
    dps: int
    num_basis: int
    mpmath_eigenvalue: float
    mpmath_eigenvalue_str: str
    certified_M_k: float
    certified_M_k_exact: str
    I_k_exact: str
    J_k_exact: str
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    basis_partitions: list[list[int]]
    coefficients_exact: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _forward_substitute_lower(L: mpmath.matrix, rhs: list[mpmath.mpf]) -> list[mpmath.mpf]:
    """Solve L x = rhs where L is lower triangular."""
    n = len(rhs)
    x = [mpmath.mpf(0)] * n
    for i in range(n):
        s = rhs[i]
        for j in range(i):
            s -= L[i, j] * x[j]
        x[i] = s / L[i, i]
    return x


def _back_substitute_upper_from_lower_T(L: mpmath.matrix, rhs: list[mpmath.mpf]) -> list[mpmath.mpf]:
    """Solve L^T x = rhs where L is lower triangular."""
    n = len(rhs)
    x = [mpmath.mpf(0)] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i]
        for j in range(i + 1, n):
            s -= L[j, i] * x[j]
        x[i] = s / L[i, i]
    return x


def _fraction_to_mpf(f: Fraction) -> mpmath.mpf:
    """Convert an exact Fraction to mpmath.mpf at the current working precision."""
    return mpmath.mpf(f.numerator) / mpmath.mpf(f.denominator)


class HighPrecisionMaynardSieve:
    """Arbitrary-precision generalized symmetric eigensolver for the Maynard-Tao polynomial sieve.

    Eliminates float64 underflow (1/k!) and ill-conditioning by scaling exact rational Gram
    matrices by A[0][0], diagonally preconditioning, solving B v = lambda A v via Cholesky +
    mpmath.eigsy at `dps` decimal digits, and certifying the rationalized eigenvector in exact
    `Fraction` arithmetic via `MaynardTaoSieve.evaluate_exact`.
    """

    def __init__(self, k: int, degree: int, dps: int = 80):
        if k < 2:
            raise ValueError("HighPrecisionMaynardSieve requires k >= 2.")
        if degree < 0:
            raise ValueError("Polynomial degree must be >= 0.")
        if dps < 20:
            raise ValueError("Precision dps must be >= 20.")
        self.k = k
        self.degree = degree
        self.dps = dps
        self.sieve = MaynardTaoSieve(k=k, degree=degree)

    def optimize_certified(self, max_denominator: int = 10**6) -> HighPrecisionSieveResult:
        """Solve B v = lambda A v at `dps` precision and certify M_k via exact Fraction arithmetic."""
        if max_denominator < 1:
            raise ValueError("max_denominator must be >= 1.")

        A_exact, B_exact = self.sieve.build_gram_matrices()
        n = self.sieve.n_basis
        ref = A_exact[0][0] if A_exact[0][0] > 0 else Fraction(1)

        with mpmath.workdps(self.dps):
            # Convert A[i][j] / A[0][0] and B[i][j] / A[0][0] to full-precision mpf (no float64 underflow).
            A_mp = mpmath.matrix(n, n)
            B_mp = mpmath.matrix(n, n)
            for i in range(n):
                for j in range(i, n):
                    a_val = _fraction_to_mpf(A_exact[i][j] / ref)
                    b_val = _fraction_to_mpf(B_exact[i][j] / ref)
                    A_mp[i, j] = a_val
                    A_mp[j, i] = a_val
                    B_mp[i, j] = b_val
                    B_mp[j, i] = b_val

            # Diagonal preconditioning D^{-1} A D^{-1}, D_i = sqrt(A_ii) improves Cholesky conditioning.
            diag = [mpmath.sqrt(A_mp[i, i]) for i in range(n)]
            A_hat = mpmath.matrix(n, n)
            B_hat = mpmath.matrix(n, n)
            for i in range(n):
                di = diag[i]
                for j in range(i, n):
                    inv_didj = mpmath.mpf(1) / (di * diag[j])
                    a_ij = A_mp[i, j] * inv_didj
                    b_ij = B_mp[i, j] * inv_didj
                    A_hat[i, j] = a_ij
                    A_hat[j, i] = a_ij
                    B_hat[i, j] = b_ij
                    B_hat[j, i] = b_ij

            # Cholesky factorization A_hat = L L^T.
            L = mpmath.cholesky(A_hat)

            # Step 1: Solve L X = B_hat column-by-column -> X = L^{-1} B_hat.
            X = mpmath.matrix(n, n)
            for j in range(n):
                col = [B_hat[i, j] for i in range(n)]
                sol = _forward_substitute_lower(L, col)
                for i in range(n):
                    X[i, j] = sol[i]

            # Step 2: Solve L Y = X^T column-by-column -> Y = L^{-1} X^T = (X L^{-T})^T.
            C = mpmath.matrix(n, n)
            for i in range(n):
                row_i = [X[i, j] for j in range(n)]
                sol = _forward_substitute_lower(L, row_i)
                for j in range(n):
                    C[i, j] = sol[j]

            # Symmetrize C = 0.5 * (C + C^T) to eliminate sub-ulp rounding asymmetry.
            half = mpmath.mpf("0.5")
            for i in range(n):
                for j in range(i + 1, n):
                    avg = half * (C[i, j] + C[j, i])
                    C[i, j] = avg
                    C[j, i] = avg

            # Symmetric eigendecomposition of C = L^{-1} B_hat L^{-T}.
            eigvals, eigvecs = mpmath.eigsy(C)
            best_idx = max(range(n), key=lambda idx: eigvals[idx])
            best_lambda = eigvals[best_idx]
            u = [eigvecs[i, best_idx] for i in range(n)]

            # Back-substitute L^T w = u, then undo diagonal scaling v = D^{-1} w.
            w = _back_substitute_upper_from_lower_T(L, u)
            v = [w[i] / diag[i] for i in range(n)]

            max_abs = max(abs(x) for x in v)
            if max_abs > 0:
                v = [x / max_abs for x in v]

            eig_float = float(best_lambda)
            eig_str = mpmath.nstr(best_lambda, min(self.dps, 40))

            # Rationalize cleanly without float64 truncation.
            str_digits = min(self.dps, 30)
            exact_coeffs = [
                Fraction(mpmath.nstr(val, str_digits)).limit_denominator(max_denominator)
                for val in v
            ]

        ev = self.sieve.evaluate_exact(exact_coeffs)
        return HighPrecisionSieveResult(
            k=self.k,
            degree=self.degree,
            dps=self.dps,
            num_basis=n,
            mpmath_eigenvalue=eig_float,
            mpmath_eigenvalue_str=eig_str,
            certified_M_k=ev.M_k_float,
            certified_M_k_exact=ev.M_k_exact,
            I_k_exact=ev.I_k_exact,
            J_k_exact=ev.J_k_exact,
            beats_bv_threshold=ev.beats_bv_threshold,
            beats_eh_threshold=ev.beats_eh_threshold,
            basis_partitions=ev.basis_partitions,
            coefficients_exact=ev.coefficients_exact,
        )


# ---------------------------------------------------------------------------
# 2. Maynard (2015) Section 7 Separable Product Sieve
# ---------------------------------------------------------------------------


@dataclass
class SeparableSieveResult:
    k: int
    A: float
    T: float
    alpha: float
    gamma_1: float
    gamma_2: float
    mu: float
    variance: float
    unconstrained_ratio: float
    chebyshev_lower_bound: float
    cantelli_lower_bound: float
    chernoff_lower_bound: float
    certified_lower_bound: float
    numerical_M_k: float
    beats_bv_rigorous: bool
    beats_eh_rigorous: bool
    beats_bv_numerical: bool
    dps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SeparableProductSieve:
    """Maynard (2015) Section 7 non-polynomial separable product sieve ansatz.

    Uses F(t_1, ..., t_k) = prod_{i=1}^k g(t_i) on the simplex Delta_k, with
        g(t) = 1 / (1 + A * t)   for 0 <= t <= T,   and   0 for t > T.

    Computes exact high-precision moments in mpmath and three 100% rigorous lower bounds
    on M_k(F):
      1. Two-sided Chebyshev bound:
           M_k >= (k * gamma_1^2 / gamma_2) * (1 - (k-1)*sigma^2 / delta^2)
      2. One-sided Cantelli bound:
           M_k >= (k * gamma_1^2 / gamma_2) * (delta^2 / (delta^2 + (k-1)*sigma^2))
      3. Analytic Chernoff bound (exact closed-form MGF via exponential integral Ei):
           M_k >= (k * gamma_1^2 / gamma_2) * (1 - inf_{theta>0} exp(-theta*(1-T)) * M_X(theta)^{k-1})
    where delta = 1 - T - (k - 1)*mu > 0, and also evaluates the exact simplex ratio M_k(F)
    numerically via high-resolution FFT convolution.
    """

    def __init__(self, k: int | None = None, dps: int = 80):
        if k is not None and k < 2:
            raise ValueError("SeparableProductSieve requires k >= 2.")
        if dps < 20:
            raise ValueError("Precision dps must be >= 20.")
        self.k = k
        self.dps = dps

    @staticmethod
    def _mgf_exact_mp(A: mpmath.mpf, T: mpmath.mpf, theta: mpmath.mpf) -> mpmath.mpf:
        """Exact closed-form MGF E[exp(theta * X)] for density p(t) = g(t)^2 / gamma_2 on [0, T].

        Integration by parts gives:
          int_0^T exp(theta*t) / (1 + A*t)^2 dt
            = 1/A - exp(theta*T) / (A*(1 + A*T))
              + (theta / A^2) * exp(-theta / A) * (Ei(theta*(1 + A*T)/A) - Ei(theta/A)).
        """
        gamma2 = T / (1 + A * T)
        if theta == 0:
            return mpmath.mpf(1)
        u0 = theta / A
        u1 = theta * (1 + A * T) / A
        integral = (
            1 / A
            - mpmath.exp(theta * T) / (A * (1 + A * T))
            + (theta / (A * A)) * mpmath.exp(-u0) * (mpmath.ei(u1) - mpmath.ei(u0))
        )
        return integral / gamma2

    def _chernoff_tail_mp(
        self, k: int, A: mpmath.mpf, T: mpmath.mpf, theta_hint: float | None = None
    ) -> mpmath.mpf:
        """Compute a rigorous upper bound on P(sum_{i=1}^{k-1} X_i > 1 - T) via Chernoff's inequality."""
        threshold = 1 - T
        if threshold <= 0:
            return mpmath.mpf(1)

        def log_bound(theta_val: mpmath.mpf) -> mpmath.mpf:
            if theta_val <= 0:
                return mpmath.mpf(0)
            mgf = self._mgf_exact_mp(A, T, theta_val)
            return -theta_val * threshold + (k - 1) * mpmath.log(mgf)

        # Coarse log-spaced scan for theta > 0.
        candidates = [mpmath.mpf(0.25) * (mpmath.mpf(1.6) ** i) for i in range(18)]
        if theta_hint is not None and theta_hint > 0:
            candidates.append(mpmath.mpf(theta_hint))

        best_theta = mpmath.mpf(1)
        best_val = mpmath.mpf(0)
        for th in candidates:
            val = log_bound(th)
            if val < best_val:
                best_val = val
                best_theta = th

        if best_val >= 0:
            return mpmath.mpf(1)

        # Golden-section refinement around best_theta (log-bound is strictly convex in theta).
        lo = best_theta / mpmath.mpf(2.5)
        hi = best_theta * mpmath.mpf(2.5)
        phi = (mpmath.sqrt(5) - 1) / 2
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = log_bound(c)
        fd = log_bound(d)
        for _ in range(18):
            if fc < fd:
                hi = d
                d = c
                fd = fc
                c = hi - phi * (hi - lo)
                fc = log_bound(c)
            else:
                lo = c
                c = d
                fc = fd
                d = lo + phi * (hi - lo)
                fd = log_bound(d)

        final_log = min(best_val, fc, fd)
        return mpmath.exp(final_log) if final_log < 0 else mpmath.mpf(1)

    @staticmethod
    def evaluate_numerical_fft(k: int, A: float, T: float, grid_steps: int = 2048) -> float:
        """High-resolution FFT convolution evaluation of the exact simplex ratio M_k(F)."""
        if T <= 0 or A <= 0:
            return 0.0
        dx = 1.0 / grid_steps
        nT = max(2, int(round(T / dx)))
        T_eff = nT * dx
        xs = (np.arange(nT, dtype=np.float64) + 0.5) * dx
        g = 1.0 / (1.0 + A * xs)
        g2 = g * g
        gamma2 = float(np.sum(g2) * dx)
        p = (g2 * dx) / gamma2

        fft_len = 1
        while fft_len < (k + 1) * nT:
            fft_len *= 2

        P = np.fft.rfft(p, fft_len)
        Sk = np.maximum(np.fft.irfft(P**k, fft_len), 0.0)
        prob_Sk_le_1 = float(np.sum(Sk[:grid_steps]))
        if prob_Sk_le_1 <= 1e-300:
            return 0.0

        Sk1 = np.maximum(np.fft.irfft(P ** (k - 1), fft_len), 0.0)
        s_grid = np.arange(grid_steps, dtype=np.float64) * dx
        rem = np.minimum(T_eff, 1.0 - s_grid)
        G_rem = np.log(1.0 + A * rem) / A
        num = float(np.sum(Sk1[:grid_steps] * (G_rem * G_rem)))
        return (k / gamma2) * num / prob_Sk_le_1

    def evaluate_parameters(
        self, k: int, A: float, T: float, compute_fft: bool = True, grid_steps: int = 2048
    ) -> SeparableSieveResult:
        """Evaluate exact mpmath moments, all rigorous lower bounds, and optional FFT M_k."""
        if k < 2:
            raise ValueError("k must be >= 2.")
        if A <= 0 or T <= 0:
            raise ValueError("Parameters A and T must be strictly positive.")

        with mpmath.workdps(self.dps):
            A_mp = mpmath.mpf(str(A))
            T_mp = mpmath.mpf(str(T))
            one_plus = 1 + A_mp * T_mp
            alpha_mp = mpmath.log(one_plus)

            gamma1 = alpha_mp / A_mp
            gamma2 = T_mp / one_plus

            # Exact moments of density p(t) = g(t)^2 / gamma2 on [0, T]:
            # int_0^T t g(t)^2 dt = (log(1+AT) - AT/(1+AT)) / A^2
            # int_0^T t^2 g(t)^2 dt = (AT - 2*log(1+AT) + AT/(1+AT)) / A^3
            ratio_at = (A_mp * T_mp) / one_plus
            m1 = (alpha_mp - ratio_at) / (A_mp * A_mp)
            m2 = (A_mp * T_mp - 2 * alpha_mp + ratio_at) / (A_mp**3)

            mu = m1 / gamma2
            var = m2 / gamma2 - mu * mu
            base = k * (gamma1 * gamma1) / gamma2

            delta = 1 - T_mp - (k - 1) * mu
            if delta > 0:
                total_var = (k - 1) * var
                cheb_factor = max(mpmath.mpf(0), 1 - total_var / (delta * delta))
                cant_factor = (delta * delta) / (delta * delta + total_var)
                tail_chernoff = self._chernoff_tail_mp(k, A_mp, T_mp)
                chern_factor = max(mpmath.mpf(0), 1 - tail_chernoff)
            else:
                cheb_factor = mpmath.mpf(0)
                cant_factor = mpmath.mpf(0)
                chern_factor = mpmath.mpf(0)

            cheb_lb = float(base * cheb_factor)
            cant_lb = float(base * cant_factor)
            chern_lb = float(base * chern_factor)
            cert_lb = max(cheb_lb, cant_lb, chern_lb)

            alpha_f = float(alpha_mp)
            g1_f = float(gamma1)
            g2_f = float(gamma2)
            mu_f = float(mu)
            var_f = float(var)
            base_f = float(base)

        num_mk = (
            self.evaluate_numerical_fft(k, A, T, grid_steps=grid_steps)
            if compute_fft
            else cert_lb
        )
        return SeparableSieveResult(
            k=k,
            A=float(A),
            T=float(T),
            alpha=alpha_f,
            gamma_1=g1_f,
            gamma_2=g2_f,
            mu=mu_f,
            variance=var_f,
            unconstrained_ratio=base_f,
            chebyshev_lower_bound=cheb_lb,
            cantelli_lower_bound=cant_lb,
            chernoff_lower_bound=chern_lb,
            certified_lower_bound=cert_lb,
            numerical_M_k=num_mk,
            beats_bv_rigorous=(cert_lb > 4.0),
            beats_eh_rigorous=(cert_lb > 2.0),
            beats_bv_numerical=(num_mk > 4.0),
            dps=self.dps,
        )

    @staticmethod
    def _fast_chernoff_estimate(k: int, alpha: float, T: float) -> float:
        """Fast float64 log-substituted Gauss-Legendre Chernoff estimate to guide parameter search.

        Uses u = log(1 + A*t) in [0, alpha] so the integrand has no 1/(1+At)^2 peak near t=0:
            M_X(theta) = (e^alpha / (e^alpha - 1)) * int_0^alpha exp(theta * (e^u - 1)/A - u) du.
        """
        ea = math.exp(alpha)
        A = (ea - 1.0) / T
        g1 = alpha / A
        g2 = T / ea
        m1 = (alpha - 1.0 + 1.0 / ea) / (A * A)
        mu = m1 / g2
        delta = 1.0 - T - (k - 1) * mu
        if delta <= 0.0:
            return 0.0

        nodes, weights = np.polynomial.legendre.leggauss(48)
        us = 0.5 * alpha * (nodes + 1.0)
        ws = 0.5 * alpha * weights
        ts = np.expm1(us) / A
        norm_factor = ea / (ea - 1.0)

        best_lt = 0.0
        # Keep theta * T <= 40 so float64 quadrature of exp(theta * t) stays well-conditioned.
        max_theta = min(200.0, 40.0 / max(T, 1e-9))
        for theta in np.geomspace(0.2, max(0.5, max_theta), 32):
            exponent = theta * ts - us
            mgf = float(norm_factor * np.sum(ws * np.exp(exponent)))
            if mgf < 1.0 or not math.isfinite(mgf):
                continue
            lt = -theta * (1.0 - T) + (k - 1) * math.log(mgf)
            if lt < best_lt:
                best_lt = lt
        tail = math.exp(best_lt)
        base = k * g1 * g1 / g2
        return base * max(0.0, 1.0 - tail)

    def optimize_separable(
        self,
        k: int | None = None,
        objective: str = "rigorous",
        grid_steps: int = 2048,
        compute_fft: bool = True,
        refine_mpmath: bool = False,
    ) -> SeparableSieveResult:
        """Search (A, T) to maximize the rigorous lower bound (or exact numerical M_k) and certify in mpmath.

        Args:
            k: Tuple size (defaults to `self.k`).
            objective: 'rigorous' (maximize certified Chernoff/Cantelli/Chebyshev lower bound)
                or 'numerical' (maximize exact FFT simplex M_k).
            grid_steps: Grid resolution for FFT simplex evaluation.
            compute_fft: Whether to compute numerical FFT simplex M_k (set False for very large k
                where T << 1/grid_steps).
            refine_mpmath: If True and objective == 'rigorous', perform additional local coordinate
                refinement directly on the exact mpmath Chernoff lower bound.
        """
        target_k = self.k if k is None else k
        if target_k is None or target_k < 2:
            raise ValueError("optimize_separable requires k >= 2.")

        best_score = -1.0
        best_alpha = max(2.0, math.log(target_k))
        best_T = 0.05

        if objective == "numerical":
            alphas = np.linspace(max(1.5, math.log(target_k) - 1.5), math.log(target_k) + 2.5, 16)
            for alpha in alphas:
                ea = math.exp(float(alpha))
                c_mu = ea / ((ea - 1.0) ** 2) * (float(alpha) - 1.0 + 1.0 / ea)
                for mult in (0.75, 0.9, 1.05, 1.2, 1.4):
                    T = min(0.55, mult / (target_k * c_mu))
                    A = (ea - 1.0) / T
                    val = self.evaluate_numerical_fft(target_k, A, T, grid_steps=1024)
                    if val > best_score:
                        best_score = val
                        best_alpha = float(alpha)
                        best_T = T
        else:
            # Coarse search over (alpha, T_frac) where T_max satisfies (k-1)*mu + T = 1.
            alpha_hi = max(8.5, math.log(target_k) + 3.5)
            alphas = np.linspace(1.8, alpha_hi, 34)
            fracs = (0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.89, 0.93)
            for alpha in alphas:
                af = float(alpha)
                ea = math.exp(af)
                c_mu = ea / ((ea - 1.0) ** 2) * (af - 1.0 + 1.0 / ea)
                T_max = 1.0 / (1.0 + (target_k - 1) * c_mu)
                for frac in fracs:
                    T = T_max * frac
                    val = self._fast_chernoff_estimate(target_k, af, T)
                    if val > best_score:
                        best_score = val
                        best_alpha = af
                        best_T = T

            # Local coordinate refinement around best (alpha, T).
            step_a = 0.25
            step_T = best_T * 0.12
            for _ in range(5):
                improved = False
                for da, dT in (
                    (step_a, 0.0),
                    (-step_a, 0.0),
                    (0.0, step_T),
                    (0.0, -step_T),
                    (step_a, step_T),
                    (-step_a, -step_T),
                    (step_a, -step_T),
                    (-step_a, step_T),
                ):
                    na = best_alpha + da
                    nT = best_T + dT
                    if na <= 0.5 or nT <= 1e-6 or nT >= 0.99:
                        continue
                    val = self._fast_chernoff_estimate(target_k, na, nT)
                    if val > best_score:
                        best_score = val
                        best_alpha = na
                        best_T = nT
                        improved = True
                if not improved:
                    step_a *= 0.5
                    step_T *= 0.5

        if refine_mpmath and objective == "rigorous":
            best_A = (math.exp(best_alpha) - 1.0) / best_T
            best_res = self.evaluate_parameters(
                target_k, best_A, best_T, compute_fft=False
            )
            step_a = 0.08
            step_T = best_T * 0.04
            for _ in range(6):
                improved = False
                for da, dT in (
                    (step_a, 0.0),
                    (-step_a, 0.0),
                    (0.0, step_T),
                    (0.0, -step_T),
                    (step_a, step_T),
                    (-step_a, -step_T),
                    (step_a, -step_T),
                    (-step_a, step_T),
                ):
                    na = best_alpha + da
                    nT = best_T + dT
                    if na <= 0.5 or nT <= 1e-9 or nT >= 0.99:
                        continue
                    nA = (math.exp(na) - 1.0) / nT
                    cand = self.evaluate_parameters(target_k, nA, nT, compute_fft=False)
                    if cand.certified_lower_bound > best_res.certified_lower_bound:
                        best_res = cand
                        best_alpha = na
                        best_T = nT
                        improved = True
                if not improved:
                    step_a *= 0.5
                    step_T *= 0.5
            if compute_fft:
                best_A = (math.exp(best_alpha) - 1.0) / best_T
                return self.evaluate_parameters(
                    target_k, best_A, best_T, compute_fft=True, grid_steps=grid_steps
                )
            return best_res

        best_A = (math.exp(best_alpha) - 1.0) / best_T
        return self.evaluate_parameters(
            target_k, best_A, best_T, compute_fft=compute_fft, grid_steps=grid_steps
        )


# ---------------------------------------------------------------------------
# 3. Engelsma Narrow Admissible k-Tuple Searcher
# ---------------------------------------------------------------------------


@dataclass
class EngelsmaSearchResult:
    k: int
    best_tuple: list[int]
    diameter: int
    admissible: bool
    singular_series: float
    forbidden_residues: dict[int, int]
    prime_window_diameter: int
    greedy_packing_diameter: int
    annealed_diameter: int
    compressed_diameter: int
    iterations: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_sorted_tuple(vals: Sequence[int]) -> list[int]:
    uniq = sorted(set(int(v) for v in vals))
    if not uniq:
        return []
    base = uniq[0]
    return [v - base for v in uniq]


class EngelsmaTupleSearcher:
    """Narrow admissible k-tuple searcher combining prime-window seeding, Engelsma
    residue-avoidance greedy packing, simulated annealing over forbidden residues,
    and greedy boundary compression."""

    def __init__(self, k: int, seed: int = 42):
        if k < 2:
            raise ValueError("EngelsmaTupleSearcher requires k >= 2.")
        self.k = k
        self.seed = seed
        self.rng = random.Random(seed)
        self.check_primes: list[int] = [int(p) for p in primes_up_to(k)]

    def _prime_window_seed(self, max_windows: int = 250) -> list[int]:
        """Scan windows of k consecutive primes > k and return the narrowest normalized tuple."""
        bound = max(100, int((self.k + max_windows) * (math.log(self.k + max_windows + 2) + 2.5)))
        ps = [int(p) for p in primes_up_to(bound) if int(p) > self.k]
        while len(ps) < self.k + min(max_windows, 30):
            bound *= 2
            ps = [int(p) for p in primes_up_to(bound) if int(p) > self.k]

        limit = min(len(ps) - self.k + 1, max_windows)
        best_span = ps[self.k - 1] - ps[0]
        best_start = 0
        for i in range(1, limit):
            span = ps[i + self.k - 1] - ps[i]
            if span < best_span:
                best_span = span
                best_start = i
        win = ps[best_start : best_start + self.k]
        base = win[0]
        return [p - base for p in win]

    def _best_window_from_blocked(self, blocked: list[int]) -> tuple[int, list[int]]:
        """Extract the narrowest k-tuple of surviving elements (blocked[x] == 0)."""
        surv = [i for i, b in enumerate(blocked) if b == 0]
        if len(surv) < self.k:
            return 10**9, []
        best_diam = surv[self.k - 1] - surv[0]
        best_idx = 0
        for i in range(1, len(surv) - self.k + 1):
            d = surv[i + self.k - 1] - surv[i]
            if d < best_diam:
                best_diam = d
                best_idx = i
        win = surv[best_idx : best_idx + self.k]
        base = win[0]
        return best_diam, [x - base for x in win]

    def _build_blocked_array(self, forbidden: dict[int, int], length: int) -> list[int]:
        blocked = [0] * length
        for p, r in forbidden.items():
            for x in range(r, length, p):
                blocked[x] += 1
        return blocked

    def _greedy_engelsma_packing(
        self, window_len: int, symmetric_center: float | None = None
    ) -> tuple[dict[int, int], list[int]]:
        """Engelsma-style greedy residue-avoidance packing.

        For each prime p <= k, selects the forbidden residue r_p that eliminates the fewest
        currently surviving integers inside [0, window_len), optionally biasing toward a
        symmetric center.
        """
        forbidden: dict[int, int] = {}
        alive = [True] * window_len

        for p in self.check_primes:
            if symmetric_center is not None:
                # Choose residue closest to symmetric center mod p if tied, or force centered for p=2.
                if p == 2:
                    best_r = 1 if int(round(2 * symmetric_center)) % 2 == 0 else 0
                else:
                    # Count surviving hits per residue; break ties toward center.
                    counts = [0] * p
                    for x in range(window_len):
                        if alive[x]:
                            counts[x % p] += 1
                    center_r = int(round(symmetric_center)) % p
                    best_r = min(
                        range(p),
                        key=lambda r: (counts[r], min((r - center_r) % p, (center_r - r) % p)),
                    )
            else:
                counts = [0] * p
                for x in range(window_len):
                    if alive[x]:
                        counts[x % p] += 1
                best_r = min(range(p), key=lambda r: counts[r])

            forbidden[p] = best_r
            for x in range(best_r, window_len, p):
                alive[x] = False

        # Ensure we have at least k survivors by evaluating on a sufficiently wide sieve array.
        eval_len = max(window_len * 2, self.k * 8 + 64)
        blocked = self._build_blocked_array(forbidden, eval_len)
        _, best_tup = self._best_window_from_blocked(blocked)
        return forbidden, best_tup

    def _coordinate_polish(
        self, forbidden: dict[int, int], sieve_len: int, max_sweeps: int = 4
    ) -> tuple[dict[int, int], int, list[int]]:
        """Greedy single-prime coordinate descent on the forbidden residue vector."""
        cur = dict(forbidden)
        blocked = self._build_blocked_array(cur, sieve_len)
        best_diam, best_tup = self._best_window_from_blocked(blocked)

        for _ in range(max_sweeps):
            improved = False
            for p in self.check_primes:
                old_r = cur[p]
                # Remove old_r contribution
                for x in range(old_r, sieve_len, p):
                    blocked[x] -= 1

                best_r = old_r
                for r in range(p):
                    for x in range(r, sieve_len, p):
                        blocked[x] += 1
                    d, tup = self._best_window_from_blocked(blocked)
                    if d < best_diam:
                        best_diam = d
                        best_tup = tup
                        best_r = r
                        improved = True
                    for x in range(r, sieve_len, p):
                        blocked[x] -= 1

                cur[p] = best_r
                for x in range(best_r, sieve_len, p):
                    blocked[x] += 1

            if not improved:
                break

        return cur, best_diam, best_tup

    def _simulated_annealing(
        self,
        init_forbidden: dict[int, int],
        sieve_len: int,
        iterations: int,
    ) -> tuple[dict[int, int], int, list[int]]:
        """Simulated annealing over forbidden residues r_p (p <= k) with O(L/p) incremental updates."""
        cur = dict(init_forbidden)
        blocked = self._build_blocked_array(cur, sieve_len)
        cur_diam, cur_tup = self._best_window_from_blocked(blocked)

        best_forbidden = dict(cur)
        best_diam = cur_diam
        best_tup = list(cur_tup)

        if not self.check_primes or iterations <= 0:
            return best_forbidden, best_diam, best_tup

        # Only primes p >= 3 need random moves (p=2 just shifts parity); include p=2 with small prob.
        movable_primes = [p for p in self.check_primes if p >= 3] or list(self.check_primes)
        t_start = max(4.0, cur_diam * 0.04)
        t_end = 0.2

        for step in range(iterations):
            temp = t_start * ((t_end / t_start) ** (step / max(1, iterations - 1)))
            p = self.rng.choice(movable_primes)
            old_r = cur[p]
            new_r = self.rng.randrange(p)
            if new_r == old_r:
                new_r = (old_r + 1) % p

            # Apply incremental update in O(sieve_len / p).
            for x in range(old_r, sieve_len, p):
                blocked[x] -= 1
            for x in range(new_r, sieve_len, p):
                blocked[x] += 1

            new_diam, new_tup = self._best_window_from_blocked(blocked)
            delta = new_diam - cur_diam
            if delta <= 0 or self.rng.random() < math.exp(-delta / temp):
                cur[p] = new_r
                cur_diam = new_diam
                cur_tup = new_tup
                if new_diam < best_diam:
                    best_diam = new_diam
                    best_tup = list(new_tup)
                    best_forbidden = dict(cur)
            else:
                # Revert incremental update.
                for x in range(new_r, sieve_len, p):
                    blocked[x] -= 1
                for x in range(old_r, sieve_len, p):
                    blocked[x] += 1

        return best_forbidden, best_diam, best_tup

    def _compress_boundaries(self, h: Sequence[int]) -> list[int]:
        """Repeatedly shrink h_k - h_1 by dropping an endpoint and inserting an admissible interior point."""
        cur = _normalize_sorted_tuple(h)
        primes = self.check_primes

        def is_adm(vals: list[int]) -> bool:
            for p in primes:
                if len({x % p for x in vals}) == p:
                    return False
            return True

        improved = True
        while improved:
            improved = False
            cur_set = set(cur)
            diam = cur[-1] - cur[0]

            # Try dropping right endpoint and inserting an interior point < cur[-1].
            right_trimmed = cur[:-1]
            for x in range(1, cur[-1]):
                if x in cur_set:
                    continue
                trial = right_trimmed + [x]
                if is_adm(trial):
                    cand = _normalize_sorted_tuple(trial)
                    if cand[-1] - cand[0] < diam:
                        cur = cand
                        improved = True
                        break
            if improved:
                continue

            # Try dropping left endpoint and inserting an interior point > cur[0].
            left_trimmed = cur[1:]
            for x in range(cur[-1] - 1, 0, -1):
                if x in cur_set:
                    continue
                trial = left_trimmed + [x]
                if is_adm(trial):
                    cand = _normalize_sorted_tuple(trial)
                    if cand[-1] - cand[0] < diam:
                        cur = cand
                        improved = True
                        break

        return cur

    def _extract_forbidden_residues(self, h: Sequence[int]) -> dict[int, int]:
        """Extract one missing residue mod p for each prime p <= k."""
        res: dict[int, int] = {}
        for p in self.check_primes:
            present = {x % p for x in h}
            for r in range(p):
                if r not in present:
                    res[p] = r
                    break
        return res

    def search(
        self,
        iterations: int = 800,
        restarts: int = 4,
        prime_bound: int = 10_000,
    ) -> EngelsmaSearchResult:
        """Run the full hybrid Engelsma search pipeline and return the narrowest certified k-tuple."""
        t0 = time.perf_counter()

        # 1. Prime-window seed.
        pw_tuple = self._prime_window_seed()
        pw_diam = pw_tuple[-1] - pw_tuple[0]

        # 2. Engelsma greedy residue-avoidance packing across multiple window widths & symmetries.
        est_diam = max(pw_diam, int(self.k * math.log(self.k + 2)) + 10)
        sieve_len = max(est_diam * 2 + 120, self.k * 8 + 80)

        seeds: list[tuple[dict[int, int], int, list[int]]] = []
        # Include prime-window's own forbidden residue vector as a seed!
        pw_forb = self._extract_forbidden_residues(pw_tuple)
        pw_forb_pol, pw_pol_d, pw_pol_t = self._coordinate_polish(pw_forb, sieve_len, max_sweeps=3)
        seeds.append((pw_forb_pol, pw_pol_d, pw_pol_t))

        greedy_best_diam = 10**9
        candidate_windows = sorted(
            {
                max(self.k * 2, int(est_diam * frac))
                for frac in (0.75, 0.85, 0.92, 1.0, 1.08)
            }
        )
        for win_len in candidate_windows:
            for center in (None, win_len / 2.0, (win_len - 1) / 2.0):
                forb, tup = self._greedy_engelsma_packing(win_len, symmetric_center=center)
                if len(tup) == self.k:
                    d = tup[-1] - tup[0]
                    if d < greedy_best_diam:
                        greedy_best_diam = d
                    forb_pol, d_pol, t_pol = self._coordinate_polish(forb, sieve_len, max_sweeps=3)
                    seeds.append((forb_pol, d_pol, t_pol))

        # Also try classic symmetric Engelsma center (r_p = 0 for odd p, r_2 = 1).
        sym_forb = {p: (1 if p == 2 else 0) for p in self.check_primes}
        sym_pol, sym_d, sym_t = self._coordinate_polish(sym_forb, sieve_len, max_sweeps=3)
        seeds.append((sym_pol, sym_d, sym_t))
        greedy_best_diam = min(greedy_best_diam, sym_d)

        seeds.sort(key=lambda item: item[1])
        best_forb, best_diam, best_tup = seeds[0]
        if pw_diam < best_diam:
            best_diam = pw_diam
            best_tup = pw_tuple
            best_forb = pw_forb

        # 3. Simulated annealing from top distinct seeds + coordinate polish.
        n_restarts = max(1, min(restarts, len(seeds)))
        iters_per_restart = max(1, iterations // n_restarts)
        for r_idx in range(n_restarts):
            seed_forb = seeds[r_idx][0]
            sa_forb, sa_diam, sa_tup = self._simulated_annealing(
                seed_forb, sieve_len=sieve_len, iterations=iters_per_restart
            )
            pol_forb, pol_diam, pol_tup = self._coordinate_polish(sa_forb, sieve_len, max_sweeps=3)
            if pol_diam < best_diam and len(pol_tup) == self.k:
                best_diam = pol_diam
                best_tup = pol_tup
                best_forb = pol_forb
            elif sa_diam < best_diam and len(sa_tup) == self.k:
                best_diam = sa_diam
                best_tup = sa_tup
                best_forb = sa_forb

        annealed_diam = best_diam

        # 4. Direct greedy boundary compression.
        compressed = self._compress_boundaries(best_tup)
        comp_diam = compressed[-1] - compressed[0]
        if comp_diam < best_diam:
            best_tup = compressed
            best_diam = comp_diam
            best_forb = self._extract_forbidden_residues(best_tup)

        admissible, _ = is_admissible(best_tup)
        s_val = singular_series(best_tup, prime_bound=prime_bound)
        elapsed = time.perf_counter() - t0

        return EngelsmaSearchResult(
            k=self.k,
            best_tuple=best_tup,
            diameter=best_diam,
            admissible=admissible,
            singular_series=s_val,
            forbidden_residues=best_forb,
            prime_window_diameter=pw_diam,
            greedy_packing_diameter=greedy_best_diam,
            annealed_diameter=annealed_diam,
            compressed_diameter=comp_diam,
            iterations=iterations,
            elapsed_seconds=elapsed,
        )
