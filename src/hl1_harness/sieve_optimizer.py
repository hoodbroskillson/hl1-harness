"""Exact rational Maynard-Tao multidimensional sieve variational evaluator and optimizer."""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.linalg import eigh


Partition = tuple[int, ...]


def _safe_fraction_str(value: Fraction) -> str:
    """Convert an arbitrarily large Fraction to str without hitting Python's 4300-digit limit."""
    max_bits = max(abs(value.numerator).bit_length(), abs(value.denominator).bit_length())
    est_digits = int(max_bits * 0.30103) + 16
    get_limit = getattr(sys, "get_int_max_str_digits", None)
    set_limit = getattr(sys, "set_int_max_str_digits", None)
    if get_limit is not None and set_limit is not None:
        old_limit = get_limit()
        if old_limit > 0 and est_digits > old_limit:
            set_limit(est_digits)
            try:
                return str(value)
            finally:
                set_limit(old_limit)
    return str(value)


def generate_partitions(max_degree: int, max_len: int) -> list[Partition]:
    """Generate all integer partitions lambda with |lambda| <= max_degree and len(lambda) <= max_len."""
    result: list[Partition] = [()]

    def backtrack(remaining: int, max_part: int, current: list[int]) -> None:
        if len(current) > max_len:
            return
        if current:
            result.append(tuple(current))
        if remaining == 0 or len(current) == max_len:
            return
        for part in range(min(remaining, max_part), 0, -1):
            current.append(part)
            backtrack(remaining - part, part, current)
            current.pop()

    backtrack(max_degree, max_degree, [])
    result.sort(key=lambda p: (sum(p), len(p), p))
    return result


@lru_cache(maxsize=None)
def _factorial(n: int) -> int:
    return math.factorial(n)


def _orbit_size(lam: Partition, n_vars: int) -> int:
    """Number of distinct monomials in the monomial symmetric polynomial m_lam(t_1, ..., t_{n_vars})."""
    r = len(lam)
    if r > n_vars:
        return 0
    denom = _factorial(n_vars - r)
    for cnt in Counter(lam).values():
        denom *= _factorial(cnt)
    return _factorial(n_vars) // denom


def _simplex_monomial_integral(exponents: Sequence[int], n_vars: int, one_minus_power: int = 0) -> Fraction:
    """Exact integral of (1 - sum t_i)^r * prod t_i^{a_i} over the n_vars-dimensional simplex.

    Formula: r! * prod(a_i!) / (r + sum(a_i) + n_vars)!
    """
    num = _factorial(one_minus_power)
    deg = one_minus_power
    for a in exponents:
        if a > 0:
            num *= _factorial(a)
            deg += a
    return Fraction(num, _factorial(deg + n_vars))


def _integrate_m_lam_m_mu_simplex(
    lam: Partition, mu: Partition, n_vars: int, one_minus_power: int = 0
) -> Fraction:
    """Exact rational integral of (1 - sum t_i)^r * m_lam(t) * m_mu(t) over the n_vars-simplex.

    Uses orbit compression so runtime depends only on len(lam), len(mu) <= degree, NOT on n_vars!
    """
    r_lam = len(lam)
    r_mu = len(mu)
    if r_lam > n_vars or r_mu > n_vars:
        return Fraction(0)

    n_lam = _orbit_size(lam, n_vars)
    if n_lam == 0:
        return Fraction(0)

    # Fix a single representative alpha_0 = (lam[0], ..., lam[r_lam-1], 0, ..., 0).
    # We assign a subset of parts of mu to the first r_lam slots, and place the remaining
    # parts of mu into the (n_vars - r_lam) zero slots.
    mu_counts = Counter(mu)
    mu_vals = sorted(mu_counts.keys())
    zero_slots = n_vars - r_lam

    total = Fraction(0)
    assigned = [0] * r_lam

    def dfs(pos: int, remaining_counts: dict[int, int], remaining_nonzero: int) -> None:
        nonlocal total
        if pos == r_lam:
            if remaining_nonzero > zero_slots:
                return
            # Number of ways to place the remaining nonzero parts into zero_slots.
            denom = _factorial(zero_slots - remaining_nonzero)
            rem_parts: list[int] = []
            for v, c in remaining_counts.items():
                if c > 0:
                    denom *= _factorial(c)
                    rem_parts.extend([v] * c)
            ways = _factorial(zero_slots) // denom
            exps = [lam[i] + assigned[i] for i in range(r_lam)] + rem_parts
            total += ways * _simplex_monomial_integral(exps, n_vars, one_minus_power)
            return

        # Option 1: assign 0 to slot `pos`.
        assigned[pos] = 0
        dfs(pos + 1, remaining_counts, remaining_nonzero)

        # Option 2: assign a positive part v from remaining_counts to slot `pos`.
        for v in mu_vals:
            if remaining_counts[v] > 0:
                remaining_counts[v] -= 1
                assigned[pos] = v
                dfs(pos + 1, remaining_counts, remaining_nonzero - 1)
                remaining_counts[v] += 1

    dfs(0, dict(mu_counts), r_mu)
    return n_lam * total


def _split_first_variable(lam: Partition, k: int) -> list[tuple[int, Partition]]:
    """Decompose m_lam(t_1, ..., t_k) = sum_{(a, sub)} t_1^a * m_sub(t_2, ..., t_k)."""
    terms: list[tuple[int, Partition]] = []
    if len(lam) < k:
        # t_1 gets exponent 0; remaining k-1 variables carry all parts of lam.
        terms.append((0, lam))
    seen: set[int] = set()
    for idx, val in enumerate(lam):
        if val in seen:
            continue
        seen.add(val)
        sub = lam[:idx] + lam[idx + 1 :]
        terms.append((val, sub))
    return terms


@dataclass
class SieveEvaluation:
    k: int
    degree: int
    I_k_exact: str
    J_k_exact: str
    M_k_exact: str
    M_k_float: float
    beats_bv_threshold: bool  # M_k > 4 => bounded prime gaps under Bombieri-Vinogradov
    beats_eh_threshold: bool  # M_k > 2 => bounded prime gaps under Elliott-Halberstam
    basis_partitions: list[list[int]]
    coefficients_exact: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SieveOptimizationResult:
    k: int
    degree: int
    num_basis: int
    certified_M_k: float
    certified_M_k_exact: str
    I_k_exact: str
    J_k_exact: str
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    basis_partitions: list[list[int]]
    coefficients_exact: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class MaynardTaoSieve:
    """Exact rational Maynard-Tao variational sieve evaluator and optimizer for symmetric polynomials."""

    def __init__(self, k: int, degree: int):
        if k < 2:
            raise ValueError("Maynard-Tao sieve requires k >= 2.")
        if degree < 0:
            raise ValueError("Polynomial degree must be >= 0.")
        self.k = k
        self.degree = degree
        self.basis: list[Partition] = generate_partitions(degree, k)
        self.n_basis = len(self.basis)
        self._A_exact: list[list[Fraction]] | None = None
        self._B_exact: list[list[Fraction]] | None = None

    def build_gram_matrices(self) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
        """Compute exact rational Gram matrices A (for I_k) and B (for sum_{m=1}^k J_k^(m))."""
        if self._A_exact is not None and self._B_exact is not None:
            return self._A_exact, self._B_exact

        n = self.n_basis
        A: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]
        B: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]

        splits = [_split_first_variable(lam, self.k) for lam in self.basis]

        for i in range(n):
            for j in range(i, n):
                a_ij = _integrate_m_lam_m_mu_simplex(self.basis[i], self.basis[j], self.k, 0)
                A[i][j] = a_ij
                A[j][i] = a_ij

                # B_ij = k * J_k^(1)(m_i, m_j)
                j1_ij = Fraction(0)
                for a, sub_i in splits[i]:
                    for b, sub_j in splits[j]:
                        coeff = Fraction(1, (a + 1) * (b + 1))
                        integral = _integrate_m_lam_m_mu_simplex(
                            sub_i, sub_j, self.k - 1, one_minus_power=a + b + 2
                        )
                        j1_ij += coeff * integral
                b_ij = self.k * j1_ij
                B[i][j] = b_ij
                B[j][i] = b_ij

        self._A_exact = A
        self._B_exact = B
        return A, B

    def evaluate_exact(self, coefficients: Sequence[Fraction | int | float]) -> SieveEvaluation:
        """Certify M_k(F) = J_k(F) / I_k(F) using exact rational arithmetic."""
        if len(coefficients) != self.n_basis:
            raise ValueError(f"Expected {self.n_basis} coefficients, got {len(coefficients)}.")
        coeffs = [
            c if isinstance(c, Fraction) else Fraction(c).limit_denominator(10**9)
            for c in coefficients
        ]
        A, B = self.build_gram_matrices()

        I_val = Fraction(0)
        J_val = Fraction(0)
        for i in range(self.n_basis):
            ci = coeffs[i]
            if ci == 0:
                continue
            for j in range(self.n_basis):
                cj = coeffs[j]
                if cj == 0:
                    continue
                prod = ci * cj
                I_val += prod * A[i][j]
                J_val += prod * B[i][j]

        if I_val <= 0:
            raise ValueError("Non-positive I_k(F); polynomial must be non-zero on the simplex.")

        M_exact = J_val / I_val
        M_float = float(M_exact)
        return SieveEvaluation(
            k=self.k,
            degree=self.degree,
            I_k_exact=_safe_fraction_str(I_val),
            J_k_exact=_safe_fraction_str(J_val),
            M_k_exact=_safe_fraction_str(M_exact),
            M_k_float=M_float,
            beats_bv_threshold=(M_exact > 4),
            beats_eh_threshold=(M_exact > 2),
            basis_partitions=[list(p) for p in self.basis],
            coefficients_exact=[str(c) for c in coeffs],
        )

    def optimize_certified(self, max_denominator: int = 10_000) -> SieveOptimizationResult:
        """Find the globally optimal symmetric polynomial of degree <= D and certify M_k exactly."""
        A, B = self.build_gram_matrices()
        # Normalize by exact Fraction A[0][0] BEFORE converting to float64 so 1/k! never underflows.
        ref = A[0][0] if A[0][0] > 0 else Fraction(1)
        A_np = np.array([[float(x / ref) for x in row] for row in A], dtype=np.float64)
        B_np = np.array([[float(x / ref) for x in row] for row in B], dtype=np.float64)

        try:
            eigvals, eigvecs = eigh(B_np, A_np)
            best_vec = eigvecs[:, -1]
        except np.linalg.LinAlgError:
            diag = np.sqrt(np.maximum(np.diag(A_np), 1e-300))
            A_pre = A_np / np.outer(diag, diag)
            B_pre = B_np / np.outer(diag, diag)
            eigvals, eigvecs = eigh(B_pre, A_pre + 1e-12 * np.eye(self.n_basis))
            best_vec = eigvecs[:, -1] / diag

        scale = float(np.max(np.abs(best_vec)))
        best_vec = best_vec / scale if scale > 0 else best_vec
        exact_coeffs = [Fraction(float(v)).limit_denominator(max_denominator) for v in best_vec]
        ev = self.evaluate_exact(exact_coeffs)
        return SieveOptimizationResult(
            k=self.k,
            degree=self.degree,
            num_basis=self.n_basis,
            certified_M_k=ev.M_k_float,
            certified_M_k_exact=ev.M_k_exact,
            I_k_exact=ev.I_k_exact,
            J_k_exact=ev.J_k_exact,
            beats_bv_threshold=ev.beats_bv_threshold,
            beats_eh_threshold=ev.beats_eh_threshold,
            basis_partitions=ev.basis_partitions,
            coefficients_exact=ev.coefficients_exact,
        )
