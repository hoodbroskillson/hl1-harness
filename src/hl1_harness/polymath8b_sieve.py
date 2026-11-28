"""Exact rational Polymath8b enlarged-support (R_k) and piecewise radial-shell sieve certifiers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import permutations
from typing import Sequence

import numpy as np
from scipy.linalg import eigh

from hl1_harness.sieve_optimizer import (
    Partition,
    _integrate_m_lam_m_mu_simplex,
    _safe_fraction_str,
    _split_first_variable,
    generate_partitions,
)

# Exact sparse multivariate polynomial over Q: maps exponent tuple -> Fraction coefficient.
Poly = dict[tuple[int, ...], Fraction]


def _poly_add(p: Poly, q: Poly, scale: Fraction = Fraction(1)) -> Poly:
    out = dict(p)
    for exp, c in q.items():
        val = out.get(exp, Fraction(0)) + c * scale
        if val:
            out[exp] = val
        elif exp in out:
            del out[exp]
    return out


def _poly_mul(p: Poly, q: Poly) -> Poly:
    if not p or not q:
        return {}
    out: Poly = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            exp = tuple(a + b for a, b in zip(e1, e2))
            val = out.get(exp, Fraction(0)) + c1 * c2
            if val:
                out[exp] = val
            elif exp in out:
                del out[exp]
    return out


def _linear_poly(n_vars: int, const: Fraction, coeffs: dict[int, Fraction]) -> Poly:
    """Create a linear polynomial const + sum_{i} coeffs[i] * t_i in n_vars variables."""
    out: Poly = {}
    if const:
        out[(0,) * n_vars] = const
    for idx, c in coeffs.items():
        if c:
            e = [0] * n_vars
            e[idx] = 1
            out[tuple(e)] = c
    return out


def _poly_pow(p: Poly, power: int, n_vars: int) -> Poly:
    if power == 0:
        return {(0,) * n_vars: Fraction(1)}
    if power == 1:
        return dict(p)
    result: Poly = {(0,) * n_vars: Fraction(1)}
    base = dict(p)
    exp = power
    while exp > 0:
        if exp & 1:
            result = _poly_mul(result, base)
        exp >>= 1
        if exp:
            base = _poly_mul(base, base)
    return result


def _integrate_var_0(poly: Poly, lower: Poly, upper: Poly) -> Poly:
    """Integrate poly(t_0, t_1, ..., t_{m-1}) w.r.t. t_0 from lower(t_1..) to upper(t_1..).

    Returns a polynomial in the remaining (m - 1) variables (t_1, ..., t_{m-1}).
    """
    if not poly:
        return {}
    m = len(next(iter(poly.keys())))
    rem_vars = m - 1

    # Group terms by power of t_0 so we only compute lower^p and upper^p once per power.
    by_deg0: dict[int, Poly] = {}
    for exp, c in poly.items():
        d0 = exp[0]
        rem_exp = exp[1:]
        bucket = by_deg0.setdefault(d0, {})
        val = bucket.get(rem_exp, Fraction(0)) + c
        if val:
            bucket[rem_exp] = val
        elif rem_exp in bucket:
            del bucket[rem_exp]

    max_p = max(by_deg0.keys()) + 1
    upper_pows: list[Poly] = [{(0,) * rem_vars: Fraction(1)}]
    lower_pows: list[Poly] = [{(0,) * rem_vars: Fraction(1)}]
    for _ in range(max_p):
        upper_pows.append(_poly_mul(upper_pows[-1], upper))
        lower_pows.append(_poly_mul(lower_pows[-1], lower))

    result: Poly = {}
    for d0, coeff_poly in by_deg0.items():
        p = d0 + 1
        diff = _poly_add(upper_pows[p], lower_pows[p], Fraction(-1))
        if not diff:
            continue
        term = _poly_mul(coeff_poly, diff)
        result = _poly_add(result, term, Fraction(1, p))
    return result


def _monomial_symmetric_poly(lam: Partition, k: int) -> Poly:
    """Expand m_lam(t_0, ..., t_{k-1}) into an exact sparse polynomial."""
    if len(lam) > k:
        return {}
    padded = lam + (0,) * (k - len(lam))
    seen: set[tuple[int, ...]] = set()
    poly: Poly = {}
    for perm in permutations(padded):
        if perm not in seen:
            seen.add(perm)
            poly[perm] = Fraction(1)
    return poly


def _integrate_ordered_simplex_like(
    poly: Poly,
    k: int,
    rhs: Fraction,
    outer_low: Fraction,
    outer_high: Fraction,
    drop_last_in_sum: bool,
) -> Fraction:
    """Integrate poly(t_0, ..., t_{k-1}) over:
        t_0 >= t_1 >= ... >= t_{k-1} >= 0,
        outer_low <= t_{k-1} <= outer_high,
        sum_{i=0}^{k-2} t_i <= rhs  (if drop_last_in_sum=True)
        OR sum_{i=0}^{k-1} t_i <= rhs (if drop_last_in_sum=False).

    Integrates variables t_0, t_1, ..., t_{k-1} in order.
    """
    if outer_high <= outer_low or not poly:
        return Fraction(0)

    cur = poly
    # Integrate t_0, ..., t_{k-2} (at step j, cur has k - j variables: t_j, ..., t_{k-1}).
    for j in range(k - 1):
        rem_vars = k - 1 - j  # remaining variables after integrating out t_j: (t_{j+1}, ..., t_{k-1})
        # Lower bound for t_j is t_{j+1} (which is variable index 0 in remaining vars).
        lower = _linear_poly(rem_vars, Fraction(0), {0: Fraction(1)})
        # Upper bound for t_j is (rhs - sum_{i=j+1}^{limit} t_i) / (j + 1).
        denom = Fraction(j + 1)
        limit_count = rem_vars - 1 if drop_last_in_sum else rem_vars
        coeffs = {idx: Fraction(-1, j + 1) for idx in range(limit_count)}
        upper = _linear_poly(rem_vars, rhs / denom, coeffs)
        cur = _integrate_var_0(cur, lower, upper)
        if not cur:
            return Fraction(0)

    # Now cur is a univariate polynomial in t_{k-1} (1 variable).
    lower_last: Poly = {(): outer_low} if outer_low else {}
    upper_last: Poly = {(): outer_high} if outer_high else {}
    res = _integrate_var_0(cur, lower_last, upper_last)
    return res.get((), Fraction(0))


def _integrate_on_Rk_ordered(poly: Poly, k: int, eps: Fraction) -> Fraction:
    """Exact integral of symmetric poly over the ordered chamber of R_k(eps), multiplied by k!."""
    max_eps = Fraction(1, k - 1)
    if eps < 0 or eps > max_eps:
        raise ValueError(f"eps must be in [0, 1/(k-1)] = [0, {max_eps}], got {eps}.")

    total = Fraction(0)
    # Region 1: t_{k-1} in [0, eps], constraint sum_{i=0}^{k-2} t_i <= 1.
    if eps > 0:
        total += _integrate_ordered_simplex_like(
            poly, k=k, rhs=Fraction(1), outer_low=Fraction(0), outer_high=eps, drop_last_in_sum=True
        )
    # Region 2: t_{k-1} in [eps, (1 + eps)/k], constraint sum_{i=0}^{k-1} t_i <= 1 + eps.
    upper_r2 = (Fraction(1) + eps) / Fraction(k)
    if upper_r2 > eps:
        total += _integrate_ordered_simplex_like(
            poly, k=k, rhs=Fraction(1) + eps, outer_low=eps, outer_high=upper_r2, drop_last_in_sum=False
        )
    return Fraction(math.factorial(k)) * total


def _integrate_last_var_from_linear_bounds(poly: Poly, k: int, lower_k: Poly, upper_k: Poly) -> Poly:
    """Integrate poly(t_0, ..., t_{k-1}) w.r.t. t_{k-1} from lower_k(t_0..t_{k-2}) to upper_k(t_0..t_{k-2})."""
    if not poly:
        return {}
    # Move t_{k-1} to index 0, integrate, and return in (t_0, ..., t_{k-2}).
    swapped: Poly = {}
    for exp, c in poly.items():
        swapped[(exp[-1],) + exp[:-1]] = c
    return _integrate_var_0(swapped, lower_k, upper_k)


def _integrate_on_Rk_max_ordered(poly: Poly, k: int) -> Fraction:
    """Exact integral of symmetric poly over the full Polymath8b enlarged support:
        R_k = { t in [0, 1]^k : sum_{i=1}^k t_i - max_i t_i <= 1 }.

    In the ordered Weyl chamber t_0 >= t_1 >= ... >= t_{k-1} >= 0, this is simply:
        t_0 in [t_1, 1],  and  (t_1, ..., t_{k-1}) in ordered Delta_{k-1}.
    """
    if not poly:
        return Fraction(0)
    rem_vars = k - 1
    lower_0 = _linear_poly(rem_vars, Fraction(0), {0: Fraction(1)})  # t_1
    upper_0 = _linear_poly(rem_vars, Fraction(1), {})  # 1
    after_t0 = _integrate_var_0(poly, lower_0, upper_0)
    if not after_t0:
        return Fraction(0)
    val = _integrate_ordered_simplex_like(
        after_t0,
        k=k - 1,
        rhs=Fraction(1),
        outer_low=Fraction(0),
        outer_high=Fraction(1, k - 1),
        drop_last_in_sum=False,
    )
    return Fraction(math.factorial(k)) * val


@dataclass
class Polymath8bEvaluation:
    k: int
    degree: int
    support: str
    eps_exact: str
    eps_float: float
    piecewise_cap: bool
    num_basis: int
    I_k_exact: str
    J_k_exact: str
    M_k_exact: str
    M_k_float: float
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    basis_labels: list[str]
    coefficients_exact: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class Polymath8bSieve:
    """Exact rational Maynard-Tao / Polymath8b sieve on enlarged supports.

    Supports two exact polytope families:
    - support='Rk' (default, full Polymath8b R_k):
        R_k = { t in [0, 1]^k : sum_{i=1}^k t_i - max_i t_i <= 1 }.
        At k=3, M_3(R_3) > 2.0 (proving liminf (p_{n+1} - p_n) <= 6 under GEH).
    - support='Rk_min':
        R_k^{min}(eps) = { t >= 0 : sum t_i <= 1 + eps, and sum_{i != m} t_i <= 1 for all m }
        for eps in [0, 1/(k-1)] (eps = 0 recovers the standard simplex Delta_k).

    Setting piecewise_cap=True allows independent symmetric polynomials on Delta_k and the cap.
    """

    def __init__(
        self,
        k: int,
        degree: int = 2,
        eps: Fraction | float | str | None = None,
        piecewise_cap: bool = True,
        support: str = "Rk",
    ):
        if k < 2:
            raise ValueError("Polymath8bSieve requires k >= 2.")
        if k > 5:
            raise ValueError(
                "Exact Weyl-chamber integration for Polymath8bSieve is intended for 2 <= k <= 5; "
                "use PiecewiseRadialSieve for larger k."
            )
        if degree < 0:
            raise ValueError("degree must be >= 0.")
        if support not in ("Rk", "Rk_min"):
            raise ValueError(f"Unknown support {support!r}. Choose 'Rk' or 'Rk_min'.")

        self.k = k
        self.degree = degree
        self.support = support

        if support == "Rk":
            # Full Polymath8b R_k corresponds to eps = 1 (max sum = 2), unless eps == 0 (Delta_k).
            if eps is None:
                self.eps = Fraction(1)
            elif isinstance(eps, Fraction):
                self.eps = eps
            elif isinstance(eps, str):
                self.eps = Fraction(eps)
            else:
                self.eps = Fraction(eps).limit_denominator(10_000)
            if self.eps == 0:
                self.support = "Rk_min"
            elif self.eps != 1:
                # For intermediate eps in (0, 1/(k-1)], use Rk_min; for eps > 1/(k-1), snap to full Rk.
                if self.eps <= Fraction(1, k - 1):
                    self.support = "Rk_min"
                else:
                    self.eps = Fraction(1)
        else:
            max_eps = Fraction(1, k - 1)
            if eps is None:
                self.eps = max_eps
            elif isinstance(eps, Fraction):
                self.eps = eps
            elif isinstance(eps, str):
                self.eps = Fraction(eps)
            else:
                self.eps = Fraction(eps).limit_denominator(10_000)
            if self.eps < 0 or self.eps > max_eps:
                raise ValueError(f"eps must lie in [0, 1/(k-1)] = [0, {max_eps}], got {self.eps}.")

        self.piecewise_cap = piecewise_cap and (self.eps > 0)
        self.partitions: list[Partition] = generate_partitions(degree, k)
        self._polys: list[Poly] = [_monomial_symmetric_poly(p, k) for p in self.partitions]

        if self.piecewise_cap:
            self.basis_labels = [f"simplex:m_{list(p)}" for p in self.partitions] + [
                f"cap:m_{list(p)}" for p in self.partitions
            ]
        else:
            self.basis_labels = [f"{self.support}:m_{list(p)}" for p in self.partitions]
        self.n_basis = len(self.basis_labels)
        self._A_exact: list[list[Fraction]] | None = None
        self._B_exact: list[list[Fraction]] | None = None

    def build_gram_matrices(self) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
        """Compute exact rational Gram matrices A (I_k) and B (J_k)."""
        if self._A_exact is not None and self._B_exact is not None:
            return self._A_exact, self._B_exact

        k = self.k
        m_part = len(self.partitions)
        zero_poly: Poly = {}
        lim_simplex = _linear_poly(k - 1, Fraction(1), {i: Fraction(-1) for i in range(k - 1)})
        n = self.n_basis
        A = [[Fraction(0)] * n for _ in range(n)]
        B = [[Fraction(0)] * n for _ in range(n)]
        fact_k = Fraction(math.factorial(k))
        upper_outer = Fraction(1, k - 1)

        if self.support == "Rk":
            # Full Polymath8b R_k: t in [0, 1]^k, sum t_i - max_i t_i <= 1.
            lim_one = _linear_poly(k - 1, Fraction(1), {})
            j_funcs: list[Poly] = []
            if self.piecewise_cap:
                for p in self._polys:
                    j_funcs.append(_integrate_last_var_from_linear_bounds(p, k, zero_poly, lim_simplex))
                for p in self._polys:
                    j_funcs.append(_integrate_last_var_from_linear_bounds(p, k, lim_simplex, lim_one))
            else:
                for p in self._polys:
                    j_funcs.append(_integrate_last_var_from_linear_bounds(p, k, zero_poly, lim_one))

            # 1. Exact I_k Gram matrix A.
            if self.piecewise_cap:
                for i in range(m_part):
                    for j in range(i, m_part):
                        prod = _poly_mul(self._polys[i], self._polys[j])
                        val_simplex = _integrate_on_Rk_ordered(prod, k, Fraction(0))
                        val_rk = _integrate_on_Rk_max_ordered(prod, k)
                        A[i][j] = A[j][i] = val_simplex
                        A[m_part + i][m_part + j] = A[m_part + j][m_part + i] = val_rk - val_simplex
            else:
                for i in range(m_part):
                    for j in range(i, m_part):
                        prod = _poly_mul(self._polys[i], self._polys[j])
                        val = _integrate_on_Rk_max_ordered(prod, k)
                        A[i][j] = A[j][i] = val

            # 2. Exact J_k Gram matrix B over ordered Delta_{k-1}.
            for i in range(n):
                for j in range(i, n):
                    prod = _poly_mul(j_funcs[i], j_funcs[j])
                    val_b = fact_k * _integrate_ordered_simplex_like(
                        prod,
                        k=k - 1,
                        rhs=Fraction(1),
                        outer_low=Fraction(0),
                        outer_high=upper_outer,
                        drop_last_in_sum=False,
                    )
                    B[i][j] = B[j][i] = val_b

            self._A_exact = A
            self._B_exact = B
            return A, B

        # Otherwise support == "Rk_min" with eps in [0, 1/(k-1)].
        eps = self.eps
        lim_r1 = _linear_poly(k - 1, Fraction(1), {i: Fraction(-1) for i in range(k - 2)})
        lim_r2 = _linear_poly(k - 1, Fraction(1) + eps, {i: Fraction(-1) for i in range(k - 1)})

        j_r1: list[Poly] = []
        j_r2: list[Poly] = []

        if self.piecewise_cap:
            for p in self._polys:
                s_int = _integrate_last_var_from_linear_bounds(p, k, zero_poly, lim_simplex)
                j_r1.append(s_int)
                j_r2.append(s_int)
            for p in self._polys:
                j_r1.append(_integrate_last_var_from_linear_bounds(p, k, lim_simplex, lim_r1))
                j_r2.append(_integrate_last_var_from_linear_bounds(p, k, lim_simplex, lim_r2))
        else:
            for p in self._polys:
                j_r1.append(_integrate_last_var_from_linear_bounds(p, k, zero_poly, lim_r1))
                j_r2.append(_integrate_last_var_from_linear_bounds(p, k, zero_poly, lim_r2))

        if self.piecewise_cap:
            for i in range(m_part):
                for j in range(i, m_part):
                    prod = _poly_mul(self._polys[i], self._polys[j])
                    val_simplex = _integrate_on_Rk_ordered(prod, k, Fraction(0))
                    val_rk = _integrate_on_Rk_ordered(prod, k, eps)
                    A[i][j] = A[j][i] = val_simplex
                    A[m_part + i][m_part + j] = A[m_part + j][m_part + i] = val_rk - val_simplex
        else:
            for i in range(m_part):
                for j in range(i, m_part):
                    prod = _poly_mul(self._polys[i], self._polys[j])
                    val = _integrate_on_Rk_ordered(prod, k, eps)
                    A[i][j] = A[j][i] = val

        for i in range(n):
            for j in range(i, n):
                total = Fraction(0)
                if eps > 0:
                    prod1 = _poly_mul(j_r1[i], j_r1[j])
                    total += _integrate_ordered_simplex_like(
                        prod1,
                        k=k - 1,
                        rhs=Fraction(1),
                        outer_low=Fraction(0),
                        outer_high=eps,
                        drop_last_in_sum=False,
                    )
                if upper_outer > eps:
                    prod2 = _poly_mul(j_r2[i], j_r2[j])
                    total += _integrate_ordered_simplex_like(
                        prod2,
                        k=k - 1,
                        rhs=Fraction(1),
                        outer_low=eps,
                        outer_high=upper_outer,
                        drop_last_in_sum=False,
                    )
                val_b = fact_k * total
                B[i][j] = B[j][i] = val_b

        self._A_exact = A
        self._B_exact = B
        return A, B

    def evaluate_exact(self, coefficients: Sequence[Fraction | int | float]) -> Polymath8bEvaluation:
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
            raise ValueError("Non-positive I_k(F); ansatz must be non-zero on support.")

        M_exact = J_val / I_val
        return Polymath8bEvaluation(
            k=self.k,
            degree=self.degree,
            support=self.support,
            eps_exact=str(self.eps),
            eps_float=float(self.eps),
            piecewise_cap=self.piecewise_cap,
            num_basis=self.n_basis,
            I_k_exact=str(I_val),
            J_k_exact=str(J_val),
            M_k_exact=str(M_exact),
            M_k_float=float(M_exact),
            beats_bv_threshold=(M_exact > 4),
            beats_eh_threshold=(M_exact > 2),
            basis_labels=list(self.basis_labels),
            coefficients_exact=[str(c) for c in coeffs],
        )

    def optimize_certified(self, max_denominator: int = 10_000) -> Polymath8bEvaluation:
        """Globally optimize the (piecewise) symmetric polynomial on R_k(eps) and certify exactly."""
        A, B = self.build_gram_matrices()
        A_np = np.array([[float(x) for x in row] for row in A], dtype=np.float64)
        B_np = np.array([[float(x) for x in row] for row in B], dtype=np.float64)

        # Regularize slightly only if numerical rank deficiency appears; final score is exact.
        eigvals, eigvecs = eigh(B_np, A_np)
        best_vec = eigvecs[:, -1]
        scale = float(np.max(np.abs(best_vec)))
        best_vec = best_vec / scale if scale > 0 else best_vec
        exact_coeffs = [Fraction(float(v)).limit_denominator(max_denominator) for v in best_vec]
        return self.evaluate_exact(exact_coeffs)


@dataclass
class PiecewiseRadialEvaluation:
    k: int
    degree: int
    knots_exact: list[str]
    num_basis: int
    I_k_exact: str
    J_k_exact: str
    M_k_exact: str
    M_k_float: float
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    basis_labels: list[str]
    coefficients_exact: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _radial_shell_moment(
    lam: Partition,
    mu: Partition,
    n_vars: int,
    sum_power: int,
    r_low: Fraction,
    r_high: Fraction,
) -> Fraction:
    """Exact integral of (sum t_i)^sum_power * m_lam(t) * m_mu(t) over {r_low <= sum t_i <= r_high}.

    Uses the homogeneous coarea identity on the n_vars-simplex with orbit compression,
    so runtime is independent of n_vars (works effortlessly even for k = 50 or k = 105).
    """
    if r_high <= r_low or len(lam) > n_vars or len(mu) > n_vars:
        return Fraction(0)
    base = _integrate_m_lam_m_mu_simplex(lam, mu, n_vars, one_minus_power=0)
    if base == 0:
        return Fraction(0)
    d = sum(lam) + sum(mu)
    nd = n_vars + d
    exp = nd + sum_power
    return Fraction(nd, exp) * (r_high**exp - r_low**exp) * base


class PiecewiseRadialSieve:
    """Exact rational piecewise-polynomial sieve on radial shells of Delta_k for arbitrary k >= 2.

    Given knots 0 = r_0 < r_1 < ... < r_S = 1, F(t) is an independent symmetric polynomial of
    degree <= D on each shell r_{s-1} <= sum_{i=1}^k t_i <= r_s.
    Because all integrals reduce via orbit compression, this scales to large k (e.g., k = 50).
    """

    def __init__(
        self,
        k: int,
        degree: int = 2,
        knots: Sequence[Fraction | float | str] = (Fraction(0), Fraction(1, 2), Fraction(1)),
    ):
        if k < 2:
            raise ValueError("PiecewiseRadialSieve requires k >= 2.")
        if degree < 0:
            raise ValueError("degree must be >= 0.")
        parsed = [
            x if isinstance(x, Fraction) else Fraction(x).limit_denominator(10_000) for x in knots
        ]
        if len(parsed) < 2 or parsed[0] != 0 or parsed[-1] != 1:
            raise ValueError("knots must start at 0, end at 1, and have length >= 2.")
        if any(parsed[i] >= parsed[i + 1] for i in range(len(parsed) - 1)):
            raise ValueError("knots must be strictly increasing.")

        self.k = k
        self.degree = degree
        self.knots: list[Fraction] = parsed
        self.n_shells = len(parsed) - 1
        self.partitions: list[Partition] = generate_partitions(degree, k)
        self.m_part = len(self.partitions)
        self.basis_labels = [
            f"shell[{self.knots[s]}..{self.knots[s+1]}]:m_{list(p)}"
            for s in range(self.n_shells)
            for p in self.partitions
        ]
        self.n_basis = len(self.basis_labels)
        self._A_exact: list[list[Fraction]] | None = None
        self._B_exact: list[list[Fraction]] | None = None

    def build_gram_matrices(self) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
        """Compute exact rational Gram matrices A (I_k) and B (J_k) via orbit compression."""
        if self._A_exact is not None and self._B_exact is not None:
            return self._A_exact, self._B_exact

        n = self.n_basis
        A = [[Fraction(0)] * n for _ in range(n)]
        B = [[Fraction(0)] * n for _ in range(n)]

        # 1. Exact I_k Gram matrix A (block-diagonal across disjoint radial shells).
        for s in range(self.n_shells):
            r_lo, r_hi = self.knots[s], self.knots[s + 1]
            off = s * self.m_part
            for i in range(self.m_part):
                for j in range(i, self.m_part):
                    val = _radial_shell_moment(
                        self.partitions[i], self.partitions[j], self.k, 0, r_lo, r_hi
                    )
                    A[off + i][off + j] = A[off + j][off + i] = val

        # 2. Exact J_k Gram matrix B = k * J_k^(1).
        # For (t_2, ..., t_k) in shell q (r_q_lo <= S <= r_q_hi):
        # A basis function in shell s >= q contributes:
        #   sum_{(a, sub)} (1/(a+1)) * ((r_{s+1} - S)^{a+1} - (low_s - S)^{a+1}) * m_sub(t_2..t_k)
        # where low_s = S if s == q else r_s.
        splits = [_split_first_variable(lam, self.k) for lam in self.partitions]

        # Precompute polynomial in S for each (shell_q, basis_idx): list of (sub_partition, {power_of_S: Fraction})
        # Cache binomial expansions of (r - S)^p = sum_{u=0}^p C(p, u) r^{p-u} (-1)^u S^u.
        def expand_r_minus_s(r: Fraction, p: int) -> dict[int, Fraction]:
            res: dict[int, Fraction] = {}
            for u in range(p + 1):
                c = Fraction(math.comb(p, u)) * (r ** (p - u)) * (Fraction(-1) if (u % 2) else Fraction(1))
                if c:
                    res[u] = c
            return res

        # For each q, collect active basis indices (those with s >= q) and their (sub, S-poly) expansions.
        for q in range(self.n_shells):
            q_lo, q_hi = self.knots[q], self.knots[q + 1]
            # Build representations for all basis elements with s >= q.
            reps: dict[int, dict[Partition, dict[int, Fraction]]] = {}
            for s in range(q, self.n_shells):
                r_lo_s, r_hi_s = self.knots[s], self.knots[s + 1]
                for p_idx in range(self.m_part):
                    b_idx = s * self.m_part + p_idx
                    sub_map: dict[Partition, dict[int, Fraction]] = {}
                    for a, sub in splits[p_idx]:
                        deg = a + 1
                        scale = Fraction(1, deg)
                        hi_exp = expand_r_minus_s(r_hi_s, deg)
                        lo_exp = {} if s == q else expand_r_minus_s(r_lo_s, deg)
                        poly_s = sub_map.setdefault(sub, {})
                        for u, c in hi_exp.items():
                            poly_s[u] = poly_s.get(u, Fraction(0)) + c * scale
                        for u, c in lo_exp.items():
                            poly_s[u] = poly_s.get(u, Fraction(0)) - c * scale
                    reps[b_idx] = sub_map

            active_indices = sorted(reps.keys())
            # Cache radial shell moments for (sub1, sub2, power) in shell q.
            moment_cache: dict[tuple[Partition, Partition, int], Fraction] = {}

            def get_moment(s1: Partition, s2: Partition, pwr: int) -> Fraction:
                key = (s1, s2, pwr) if s1 <= s2 else (s2, s1, pwr)
                if key not in moment_cache:
                    moment_cache[key] = _radial_shell_moment(s1, s2, self.k - 1, pwr, q_lo, q_hi)
                return moment_cache[key]

            for idx_pos, i in enumerate(active_indices):
                rep_i = reps[i]
                for j in active_indices[idx_pos:]:
                    rep_j = reps[j]
                    j1_ij = Fraction(0)
                    for sub_i, poly_i in rep_i.items():
                        for sub_j, poly_j in rep_j.items():
                            for u1, c1 in poly_i.items():
                                if not c1:
                                    continue
                                for u2, c2 in poly_j.items():
                                    if not c2:
                                        continue
                                    j1_ij += c1 * c2 * get_moment(sub_i, sub_j, u1 + u2)
                    contrib = Fraction(self.k) * j1_ij
                    B[i][j] += contrib
                    if i != j:
                        B[j][i] += contrib

        self._A_exact = A
        self._B_exact = B
        return A, B

    def evaluate_exact(
        self, coefficients: Sequence[Fraction | int | float]
    ) -> PiecewiseRadialEvaluation:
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
            raise ValueError("Non-positive I_k(F); piecewise ansatz must be non-zero.")

        M_exact = J_val / I_val
        return PiecewiseRadialEvaluation(
            k=self.k,
            degree=self.degree,
            knots_exact=[str(r) for r in self.knots],
            num_basis=self.n_basis,
            I_k_exact=_safe_fraction_str(I_val),
            J_k_exact=_safe_fraction_str(J_val),
            M_k_exact=_safe_fraction_str(M_exact),
            M_k_float=float(M_exact),
            beats_bv_threshold=(M_exact > 4),
            beats_eh_threshold=(M_exact > 2),
            basis_labels=list(self.basis_labels),
            coefficients_exact=[str(c) for c in coeffs],
        )

    def optimize_certified(
        self, max_denominator: int = 10_000, dps: int | None = None
    ) -> PiecewiseRadialEvaluation:
        A, B = self.build_gram_matrices()
        # Normalize by exact Fraction max diagonal BEFORE converting so 1/k! never underflows.
        ref = max((A[i][i] for i in range(self.n_basis)), default=Fraction(1))
        if ref <= 0:
            ref = Fraction(1)

        if dps is not None:
            if dps < 20:
                raise ValueError("Precision dps must be >= 20.")
            import mpmath

            n = self.n_basis
            with mpmath.workdps(dps):
                A_mp = mpmath.matrix(n, n)
                B_mp = mpmath.matrix(n, n)
                for i in range(n):
                    for j in range(i, n):
                        af = A[i][j] / ref
                        bf = B[i][j] / ref
                        a_val = mpmath.mpf(af.numerator) / mpmath.mpf(af.denominator)
                        b_val = mpmath.mpf(bf.numerator) / mpmath.mpf(bf.denominator)
                        A_mp[i, j] = A_mp[j, i] = a_val
                        B_mp[i, j] = B_mp[j, i] = b_val

                diag = [mpmath.sqrt(A_mp[i, i]) for i in range(n)]
                A_hat = mpmath.matrix(n, n)
                B_hat = mpmath.matrix(n, n)
                for i in range(n):
                    di = diag[i]
                    for j in range(i, n):
                        inv_didj = mpmath.mpf(1) / (di * diag[j])
                        A_hat[i, j] = A_hat[j, i] = A_mp[i, j] * inv_didj
                        B_hat[i, j] = B_hat[j, i] = B_mp[i, j] * inv_didj

                L = mpmath.cholesky(A_hat)

                def _fwd(rhs: list[mpmath.mpf]) -> list[mpmath.mpf]:
                    x = [mpmath.mpf(0)] * n
                    for r in range(n):
                        s = rhs[r]
                        for c in range(r):
                            s -= L[r, c] * x[c]
                        x[r] = s / L[r, r]
                    return x

                def _bwd(rhs: list[mpmath.mpf]) -> list[mpmath.mpf]:
                    x = [mpmath.mpf(0)] * n
                    for r in range(n - 1, -1, -1):
                        s = rhs[r]
                        for c in range(r + 1, n):
                            s -= L[c, r] * x[c]
                        x[r] = s / L[r, r]
                    return x

                X = mpmath.matrix(n, n)
                for j in range(n):
                    sol = _fwd([B_hat[i, j] for i in range(n)])
                    for i in range(n):
                        X[i, j] = sol[i]

                C = mpmath.matrix(n, n)
                for i in range(n):
                    sol = _fwd([X[i, j] for j in range(n)])
                    for j in range(n):
                        C[i, j] = sol[j]

                half = mpmath.mpf("0.5")
                for i in range(n):
                    for j in range(i + 1, n):
                        avg = half * (C[i, j] + C[j, i])
                        C[i, j] = C[j, i] = avg

                eigvals, eigvecs = mpmath.eigsy(C)
                best_idx = max(range(n), key=lambda idx: eigvals[idx])
                u = [eigvecs[i, best_idx] for i in range(n)]
                w = _bwd(u)
                v = [w[i] / diag[i] for i in range(n)]
                max_abs = max(abs(x) for x in v)
                if max_abs > 0:
                    v = [x / max_abs for x in v]
                str_digits = min(dps, 30)
                exact_coeffs = [
                    Fraction(mpmath.nstr(val, str_digits)).limit_denominator(max_denominator)
                    for val in v
                ]
            return self.evaluate_exact(exact_coeffs)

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
        return self.evaluate_exact(exact_coeffs)
