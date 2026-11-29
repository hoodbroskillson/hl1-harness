"""Phase 17 Track 23: Artin's Primitive Root Conjecture — Hooley (1967, GRH) & Heath-Brown (1986) Certified Sieve Lab.

Provides three rigorously certified components:
1. Outward-rounded `mpmath.iv` enclosure of Artin's constant
     A = prod_p (1 - 1 / (p * (p - 1))) = 0.373955813619202288...
   using the exact Euler-product acceleration identity
     A = (1 / (zeta(2) * zeta(3))) * prod_p (1 - (p^2 + p - 1) / ((p - 1)^2 * (p + 1) * (p^3 - 1)))
   with an elementary rigorous tail bound sum_{p > P} ... < 1 / (3 * (P - 1)^3),
   together with exact rational Hooley (1967) GRH density multipliers delta(a) / A
   for arbitrary integer base a (handling perfect powers a = a_0^h and quadratic
   reciprocity entanglement when the squarefree core a_1 == 1 (mod 4)).
2. Formal Z3 + exact `Fraction` encoding of the Gupta-Murty (1984) / Heath-Brown (1986)
   unconditional k-prime primitive-root sieve theorem:
     - Subgroup size exclusion: (1 - beta) * (1 + 1/k) < 1  <=>  beta > 1 / (k + 1)
     - Linear lower-bound sieve positivity (Chen-type P_2): s = theta / beta > 2  <=>  theta > 2 * beta
     - Exact threshold: theta > 2 / (k + 1), proving:
         * k = 1 ({2}): requires theta > 1 (UNSAT even under EH)
         * k = 2 ({2, 3}): requires theta > 2/3 (UNSAT under classical BV and BFI)
         * k = 3 ({2, 3, 5}, Heath-Brown 1986): requires theta > 1/2 (razor-edge UNSAT at
           strict BV theta <= 1/2; SAT under BFI/Fouvry-Iwaniec theta > 1/2, e.g. 13/25 = 0.52)
         * k = 4 ({2, 3, 5, 7}): requires theta > 2/5 (SAT even under classical BV theta = 1/2)
     - Outward-rounded `mpmath.iv` Chen/linear-sieve lower-bound constant f(s) = 2 e^gamma log(s-1) / s > 0
       certifying strict positivity of the Heath-Brown sieve lower bound.
3. Empirical primitive-root density audit up to p <= 50,000 comparing observed
   pi_a(X) / pi(X) against certified Hooley GRH densities delta(a), plus empirical
   3-prime union coverage for {2, 3, 5}.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import mpmath
import numpy as np
import z3

from hl1_harness.singular_series import primes_up_to


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class ArtinConstantCertificate:
    """Outward-rounded mpmath.iv enclosure of Artin's constant A."""

    prime_cutoff: int
    num_primes_head: int
    dps: int
    tail_upper_bound: str
    artin_lo: str
    artin_hi: str
    artin_mid: float
    enclosure_width: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HooleyDensityResult:
    """Exact rational Hooley (1967) GRH density multiplier and certified interval for base a."""

    base_a: int
    a0: int
    power_h: int
    squarefree_core_a1: int
    entangled_mod4: bool
    power_factor: str
    entanglement_factor: str
    exact_multiplier_over_A: str
    density_lo: float
    density_hi: float
    density_mid: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HeathBrownZ3Case:
    """Z3 + exact Fraction feasibility verdict for k multiplicatively independent primes under regime."""

    k_primes: int
    regime: str
    theta_cap: str
    required_theta_strict_gt: str
    z3_feasible: bool
    minimal_unsat_core: list[str]
    witness_beta: str | None
    witness_theta: str | None
    sieve_s: str | None
    subgroup_exponent: str | None
    linear_sieve_f_s_lo: float | None
    sieve_positive_certified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EmpiricalBaseAudit:
    """Empirical primitive-root density audit up to max_p vs Hooley GRH density."""

    base_a: int
    max_p: int
    total_primes: int
    primitive_root_count: int
    empirical_density: float
    hooley_density_mid: float
    abs_error: float
    exact_multiplier_over_A: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArtinSieveLabReport:
    """Complete Phase 17 Track 23 Artin Primitive Root Certified Sieve Lab output."""

    artin_cert: ArtinConstantCertificate
    hooley_densities: list[HooleyDensityResult]
    heath_brown_cases: list[HeathBrownZ3Case]
    empirical_audits: list[EmpiricalBaseAudit]
    max_p: int
    three_prime_union_count: int
    three_prime_union_density: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "artin_cert": self.artin_cert.to_dict(),
            "hooley_densities": [h.to_dict() for h in self.hooley_densities],
            "heath_brown_cases": [c.to_dict() for c in self.heath_brown_cases],
            "empirical_audits": [e.to_dict() for e in self.empirical_audits],
            "max_p": self.max_p,
            "three_prime_union_count": self.three_prime_union_count,
            "three_prime_union_density": self.three_prime_union_density,
        }


# ---------------------------------------------------------------------------
# 1. Outward-Rounded mpmath.iv Artin Constant & Exact Hooley GRH Density
# ---------------------------------------------------------------------------


def certify_artin_constant(prime_cutoff: int = 10_000, dps: int = 50) -> ArtinConstantCertificate:
    """Compute a rigorous outward-rounded mpmath.iv enclosure of Artin's constant A.

    Uses the exact identity for every prime p >= 2:
      1 - 1/(p*(p-1)) = (1 - 1/p^2) * (1 - 1/p^3) * (1 - (p^2 + p - 1) / ((p-1)^2 * (p+1) * (p^3 - 1)))
    Taking the product over all primes gives:
      A = (1 / (zeta(2) * zeta(3))) * prod_p (1 - r(p)),
    where 0 < r(p) = (p^2 + p - 1) / ((p-1)^2 * (p+1) * (p^3 - 1)) < 1 / (p-1)^4.
    Hence the tail T(P) = prod_{p > P} (1 - r(p)) satisfies:
      1 - 1 / (3 * (P - 1)^3) <= T(P) <= 1.
    """
    if prime_cutoff < 100:
        raise ValueError(f"prime_cutoff must be >= 100; got {prime_cutoff}.")

    primes = primes_up_to(prime_cutoff)

    old_iv_dps = mpmath.iv.dps
    mpmath.iv.dps = dps
    try:
        # Compute 1 / (zeta(2) * zeta(3)) in outward-rounded iv.
        # zeta(2) = pi^2 / 6; zeta(3) computed via mpmath.mp at dps+20 wrapped with 10^{-dps+5} safety ball.
        z2 = mpmath.iv.pi**2 / mpmath.iv.mpf(6)
        with mpmath.workdps(dps + 20):
            z3_mp = mpmath.zeta(3)
        eps_z3 = mpmath.mpf(10) ** (-(dps - 5))
        z3 = mpmath.iv.mpf([z3_mp - eps_z3, z3_mp + eps_z3])

        head = mpmath.iv.mpf(1)
        for p_np in primes:
            p = int(p_np)
            num = p * p + p - 1
            den = (p - 1) * (p - 1) * (p + 1) * (p**3 - 1)
            # Exact integer arithmetic inside iv: 1 - num/den = (den - num) / den
            head *= mpmath.iv.mpf(den - num) / mpmath.iv.mpf(den)

        # Elementary rigorous tail bound:
        # 1 - 1 / (3 * (P - 1)^3) <= prod_{p > P} (1 - r(p)) <= 1
        tail_err = mpmath.iv.mpf(1) / mpmath.iv.mpf(3 * (prime_cutoff - 1) ** 3)
        tail_lo_mp = mpmath.mp.make_mpf((mpmath.iv.mpf(1) - tail_err)._mpi_[0])
        tail_iv = mpmath.iv.mpf([tail_lo_mp, mpmath.mpf(1)])

        artin_iv = (head * tail_iv) / (z2 * z3)
        with mpmath.workdps(dps + 10):
            lo_mp = mpmath.mp.make_mpf(artin_iv._mpi_[0])
            hi_mp = mpmath.mp.make_mpf(artin_iv._mpi_[1])
            tail_ub_mp = mpmath.mp.make_mpf(tail_err._mpi_[1])
            a_lo = mpmath.nstr(lo_mp, 25)
            a_hi = mpmath.nstr(hi_mp, 25)
            tail_ub_str = mpmath.nstr(tail_ub_mp, 10)
        a_mid = float(artin_iv.mid)
        width = float(artin_iv.delta)
    finally:
        mpmath.iv.dps = old_iv_dps

    return ArtinConstantCertificate(
        prime_cutoff=int(prime_cutoff),
        num_primes_head=int(primes.size),
        dps=int(dps),
        tail_upper_bound=tail_ub_str,
        artin_lo=a_lo,
        artin_hi=a_hi,
        artin_mid=a_mid,
        enclosure_width=width,
    )


def _factorize_int(n: int) -> dict[int, int]:
    """Return prime factorization {p: exponent} of positive integer n."""
    n = abs(int(n))
    factors: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def _decompose_artin_base(a: int) -> tuple[int, int, int]:
    """Decompose integer a != -1, 0, 1 into (a0, h, a1):

    - a = a0^h with h >= 1 maximal (for a < 0, h is the largest odd divisor of gcd of exponents).
    - a1 is the squarefree core of a0 (preserving the sign of a0).
    """
    if a in (-1, 0, 1):
        raise ValueError(f"Base a must not be in {{-1, 0, 1}}; got {a}.")

    factors = _factorize_int(abs(a))
    g = 0
    for exp in factors.values():
        g = math.gcd(g, exp)

    if a < 0:
        # For negative a, only odd powers h preserve sign: a = a0^h with a0 < 0.
        while g % 2 == 0:
            g //= 2
    h = g

    a0_abs = 1
    a1_abs = 1
    for p, exp in factors.items():
        e0 = exp // h
        a0_abs *= p**e0
        if e0 % 2 == 1:
            a1_abs *= p

    sign = -1 if a < 0 else 1
    return sign * a0_abs, h, sign * a1_abs


def compute_hooley_grh_density(
    a: int,
    artin_cert: ArtinConstantCertificate | None = None,
) -> HooleyDensityResult:
    """Compute exact rational Hooley (1967) GRH density multiplier and certified interval for base a."""
    cert = certify_artin_constant() if artin_cert is None else artin_cert
    a0, h, a1 = _decompose_artin_base(a)

    # Perfect square (a > 0 and h even) -> density is identically 0.
    if a > 0 and h % 2 == 0:
        return HooleyDensityResult(
            base_a=int(a),
            a0=a0,
            power_h=h,
            squarefree_core_a1=a1,
            entangled_mod4=False,
            power_factor="0",
            entanglement_factor="1",
            exact_multiplier_over_A="0",
            density_lo=0.0,
            density_hi=0.0,
            density_mid=0.0,
        )

    h_primes = set(_factorize_int(h).keys())
    power_factor = Fraction(1, 1)
    for p in sorted(h_primes):
        power_factor *= Fraction(p * (p - 2), p * p - p - 1)

    entangled = (a1 % 4) == 1
    ent_factor = Fraction(1, 1)
    if entangled:
        a1_primes = sorted(_factorize_int(abs(a1)).keys())
        mu_a1 = -1 if (len(a1_primes) % 2 == 1) else 1
        prod_term = Fraction(1, 1)
        for p in a1_primes:
            if p in h_primes:
                prod_term *= Fraction(1, p - 2)
            else:
                prod_term *= Fraction(1, p * p - p - 1)
        ent_factor = Fraction(1, 1) - mu_a1 * prod_term

    mult = power_factor * ent_factor

    old_iv_dps = mpmath.iv.dps
    mpmath.iv.dps = cert.dps
    try:
        a_iv = mpmath.iv.mpf([mpmath.mpf(cert.artin_lo), mpmath.mpf(cert.artin_hi)])
        mult_iv = mpmath.iv.mpf(mult.numerator) / mpmath.iv.mpf(mult.denominator)
        dens_iv = a_iv * mult_iv
        d_lo = float(dens_iv.a)
        d_hi = float(dens_iv.b)
        d_mid = float(dens_iv.mid)
    finally:
        mpmath.iv.dps = old_iv_dps

    return HooleyDensityResult(
        base_a=int(a),
        a0=a0,
        power_h=h,
        squarefree_core_a1=a1,
        entangled_mod4=entangled,
        power_factor=str(power_factor),
        entanglement_factor=str(ent_factor),
        exact_multiplier_over_A=str(mult),
        density_lo=d_lo,
        density_hi=d_hi,
        density_mid=d_mid,
    )


# ---------------------------------------------------------------------------
# 2. Formal Z3 + Exact Fraction Encoding of Gupta-Murty / Heath-Brown Sieve
# ---------------------------------------------------------------------------


def certify_linear_sieve_f_lower(s: Fraction, dps: int = 40) -> float:
    """Outward-rounded lower bound on the linear sieve lower-bound function f(s) for s in (2, 4].

    For 2 < s <= 4, f(s) = 2 * e^gamma * log(s - 1) / s > 0.
    """
    if s <= Fraction(2, 1):
        return 0.0
    if s > Fraction(4, 1):
        # Monotone increasing in s; f(4) is a rigorous lower bound for s > 4.
        s = Fraction(4, 1)
    old_iv_dps = mpmath.iv.dps
    mpmath.iv.dps = dps
    try:
        s_iv = mpmath.iv.mpf(s.numerator) / mpmath.iv.mpf(s.denominator)
        # Wrap euler gamma with conservative ball
        with mpmath.workdps(dps + 15):
            eg = mpmath.exp(mpmath.euler)
        eps = mpmath.mpf(10) ** (-(dps - 5))
        eg_iv = mpmath.iv.mpf([eg - eps, eg + eps])
        f_iv = mpmath.iv.mpf(2) * eg_iv * mpmath.iv.log(s_iv - mpmath.iv.mpf(1)) / s_iv
        return float(f_iv.a)
    finally:
        mpmath.iv.dps = old_iv_dps


def evaluate_heath_brown_z3_case(
    k_primes: int,
    regime: str,
    theta_cap: Fraction,
    strict_cap: bool = False,
) -> HeathBrownZ3Case:
    """Formally check Gupta-Murty / Heath-Brown k-prime sieve feasibility in Z3 + exact Fraction.

    Constraints:
      1. 0 < beta < 1/2
      2. Subgroup exclusion (Heath-Brown 1986 Lemma 2):
           (1 - beta) * (k + 1) / k < 1   <=>   beta > 1 / (k + 1)
      3. Linear lower-bound sieve positivity (s = theta / beta > 2):
           theta > 2 * beta
      4. Regime distribution level:
           theta <= theta_cap  (or theta < theta_cap if strict_cap=True)
    """
    beta = z3.Real("beta")
    theta = z3.Real("theta")

    tracked: list[tuple[str, str, z3.BoolRef]] = [
        ("ax_beta_bounds", "[axiom] 0 < beta < 1/2", z3.And(beta > z3.Q(0, 1), beta < z3.Q(1, 2))),
        (
            "ax_subgroup_exclusion",
            f"[axiom] (1 - beta) * ({k_primes} + 1) / {k_primes} < 1  (k={k_primes} subgroup bound)",
            (z3.Q(1, 1) - beta) * z3.Q(k_primes + 1, k_primes) < z3.Q(1, 1),
        ),
        (
            "ax_linear_sieve_positivity",
            "[axiom] theta > 2 * beta  (linear sieve s = theta/beta > 2 => f(s) > 0)",
            theta > z3.Q(2, 1) * beta,
        ),
        (
            "ax_regime_theta",
            f"[regime] theta {'<' if strict_cap else '<='} {theta_cap} ({regime})",
            (
                theta < z3.Q(theta_cap.numerator, theta_cap.denominator)
                if strict_cap
                else theta <= z3.Q(theta_cap.numerator, theta_cap.denominator)
            ),
        ),
    ]

    solver = z3.Solver()
    solver.set(unsat_core=True)
    try:
        solver.set("core.minimize", True)
    except z3.Z3Exception:
        pass

    for tag, _label, formula in tracked:
        solver.assert_and_track(formula, z3.Bool(tag))

    req_theta = Fraction(2, k_primes + 1)
    status = solver.check()

    if status == z3.sat:
        # Construct an explicit exact rational witness strictly inside the feasible polytope
        # beta in (1/(k+1), theta_cap/2)
        b_lo = Fraction(1, k_primes + 1)
        t_use = theta_cap - Fraction(1, 1000) if strict_cap else theta_cap
        b_hi = t_use / Fraction(2, 1)
        w_beta = (b_lo + b_hi) / Fraction(2, 1)
        w_theta = t_use
        s_val = w_theta / w_beta
        sub_exp = (Fraction(1, 1) - w_beta) * Fraction(k_primes + 1, k_primes)
        f_s_lo = certify_linear_sieve_f_lower(s_val)

        assert sub_exp < Fraction(1, 1), "Subgroup exponent must be strictly < 1."
        assert s_val > Fraction(2, 1), "Linear sieve parameter s must be strictly > 2."
        assert f_s_lo > 0.0, "Outward-rounded f(s) lower bound must be strictly positive."

        return HeathBrownZ3Case(
            k_primes=k_primes,
            regime=regime,
            theta_cap=str(theta_cap),
            required_theta_strict_gt=str(req_theta),
            z3_feasible=True,
            minimal_unsat_core=[],
            witness_beta=str(w_beta),
            witness_theta=str(w_theta),
            sieve_s=str(s_val),
            subgroup_exponent=str(sub_exp),
            linear_sieve_f_s_lo=f_s_lo,
            sieve_positive_certified=True,
        )

    core_tags = {str(t) for t in solver.unsat_core()}
    core_items = [it for it in tracked if it[0] in core_tags]

    # Exact deletion-based subset minimization
    minimized = list(core_items)
    for cand in list(core_items):
        trial = [it for it in minimized if it[0] != cand[0]]
        if not trial:
            continue
        chk = z3.Solver()
        for _t, _l, f in trial:
            chk.add(f)
        if chk.check() == z3.unsat:
            minimized = trial

    return HeathBrownZ3Case(
        k_primes=k_primes,
        regime=regime,
        theta_cap=str(theta_cap),
        required_theta_strict_gt=str(req_theta),
        z3_feasible=False,
        minimal_unsat_core=[label for _t, label, _f in minimized],
        witness_beta=None,
        witness_theta=None,
        sieve_s=None,
        subgroup_exponent=None,
        linear_sieve_f_s_lo=None,
        sieve_positive_certified=False,
    )


# ---------------------------------------------------------------------------
# 3. Empirical Primitive-Root Density Audit up to p <= 50,000
# ---------------------------------------------------------------------------


def _build_prime_factor_table(max_n: int) -> list[list[int]]:
    """Precompute distinct prime factors of every integer m <= max_n via SPF sieve."""
    spf = list(range(max_n + 1))
    for i in range(2, int(max_n**0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, max_n + 1, i):
                if spf[j] == j:
                    spf[j] = i
    table: list[list[int]] = [[] for _ in range(max_n + 1)]
    for m in range(2, max_n + 1):
        x = m
        pf: list[int] = []
        while x > 1:
            p = spf[x]
            pf.append(p)
            while x % p == 0:
                x //= p
        table[m] = pf
    return table


def audit_empirical_primitive_roots(
    bases: Sequence[int],
    max_p: int = 50_000,
    artin_cert: ArtinConstantCertificate | None = None,
) -> tuple[list[EmpiricalBaseAudit], int, float]:
    """Audit empirical primitive-root densities up to max_p and {2, 3, 5} union coverage."""
    cert = certify_artin_constant() if artin_cert is None else artin_cert
    primes_arr = primes_up_to(max_p)
    primes_list = [int(p) for p in primes_arr]
    total_primes = len(primes_list)
    pf_table = _build_prime_factor_table(max_p)

    # Precompute exponents (p - 1) // q for each prime p
    prime_exps: list[tuple[int, list[int]]] = [
        (p, [(p - 1) // q for q in pf_table[p - 1]]) for p in primes_list
    ]

    def is_prim_root(a: int, p: int, exps: list[int]) -> bool:
        a_mod = a % p
        if a_mod == 0:
            return False
        if p == 2:
            return a_mod == 1
        for e in exps:
            if pow(a_mod, e, p) == 1:
                return False
        return True

    audits: list[EmpiricalBaseAudit] = []
    for a in bases:
        hooley = compute_hooley_grh_density(a, artin_cert=cert)
        count = 0
        for p, exps in prime_exps:
            if is_prim_root(a, p, exps):
                count += 1
        emp = count / float(total_primes)
        audits.append(
            EmpiricalBaseAudit(
                base_a=int(a),
                max_p=int(max_p),
                total_primes=total_primes,
                primitive_root_count=count,
                empirical_density=emp,
                hooley_density_mid=hooley.density_mid,
                abs_error=abs(emp - hooley.density_mid),
                exact_multiplier_over_A=hooley.exact_multiplier_over_A,
            )
        )

    # Empirical Heath-Brown 3-prime union coverage for {2, 3, 5}
    union_count = 0
    for p, exps in prime_exps:
        if is_prim_root(2, p, exps) or is_prim_root(3, p, exps) or is_prim_root(5, p, exps):
            union_count += 1
    union_density = union_count / float(total_primes)

    return audits, union_count, union_density


# ---------------------------------------------------------------------------
# Full Lab Runner & Markdown Report Generator
# ---------------------------------------------------------------------------


DEFAULT_BASES: tuple[int, ...] = (2, 3, 5, 6, 7, 10, 13, 21, -3, 4, 8, -27)


def run_artin_sieve_lab(
    max_p: int = 50_000,
    prime_cutoff: int = 10_000,
) -> ArtinSieveLabReport:
    """Run the complete Artin Primitive Root Certified Sieve Lab."""
    artin_cert = certify_artin_constant(prime_cutoff=prime_cutoff, dps=50)
    hooley_densities = [compute_hooley_grh_density(a, artin_cert=artin_cert) for a in DEFAULT_BASES]

    hb_cases = [
        # k = 1: Single prime {2} — impossible even under Elliott-Halberstam (theta < 1)
        evaluate_heath_brown_z3_case(1, "Elliott_Halberstam", Fraction(1, 1), strict_cap=True),
        # k = 2: Pair {2, 3} — blocked under classical BV (1/2) and BFI (4/7)
        evaluate_heath_brown_z3_case(2, "Classical_BV", Fraction(1, 2), strict_cap=False),
        evaluate_heath_brown_z3_case(2, "BFI_Fouvry_Iwaniec", Fraction(4, 7), strict_cap=False),
        # k = 3: Heath-Brown (1986) {2, 3, 5} — razor-edge UNSAT at strict BV <= 1/2, SAT under BFI > 1/2!
        evaluate_heath_brown_z3_case(3, "Classical_BV_strict", Fraction(1, 2), strict_cap=False),
        evaluate_heath_brown_z3_case(3, "BFI_0.52", Fraction(13, 25), strict_cap=False),
        evaluate_heath_brown_z3_case(3, "BFI_Fouvry_Iwaniec_4_7", Fraction(4, 7), strict_cap=False),
        # k = 4: Gupta-Murty / 4 primes — SAT even under classical BV (theta = 1/2)
        evaluate_heath_brown_z3_case(4, "Classical_BV", Fraction(1, 2), strict_cap=False),
    ]

    emp_audits, union_cnt, union_dens = audit_empirical_primitive_roots(
        bases=DEFAULT_BASES,
        max_p=max_p,
        artin_cert=artin_cert,
    )

    return ArtinSieveLabReport(
        artin_cert=artin_cert,
        hooley_densities=hooley_densities,
        heath_brown_cases=hb_cases,
        empirical_audits=emp_audits,
        max_p=int(max_p),
        three_prime_union_count=union_cnt,
        three_prime_union_density=union_dens,
    )


def generate_markdown_report(report: ArtinSieveLabReport) -> str:
    """Render the Phase 17 Track 23 Artin Primitive Root Certified Sieve report."""
    ac = report.artin_cert
    lines: list[str] = [
        "# Phase 17 Track 23: Artin's Primitive Root Conjecture — Hooley (GRH) & Heath-Brown (1986) Certified Sieve Lab",
        "",
        "## 1. Outward-Rounded `mpmath.iv` Artin Constant Certificate",
        "",
        "Using the exact Euler-product acceleration identity",
        "$$A = \\prod_p \\left(1 - \\frac{1}{p(p-1)}\\right) = \\frac{1}{\\zeta(2)\\zeta(3)} \\prod_p \\left(1 - \\frac{p^2 + p - 1}{(p-1)^2(p+1)(p^3 - 1)}\\right)$$",
        f"with head cutoff $P = {ac.prime_cutoff:,}$ ({ac.num_primes_head:,} primes) and elementary tail bound $\\le 1/(3(P-1)^3) \\approx {ac.tail_upper_bound}$:",
        "",
        f"- **Certified Lower Bound (`artin_lo`):** `{ac.artin_lo}`",
        f"- **Certified Upper Bound (`artin_hi`):** `{ac.artin_hi}`",
        f"- **Enclosure Width:** `{ac.enclosure_width:.3e}` (`dps = {ac.dps}`)",
        "",
        "## 2. Exact Hooley (1967, GRH) Densities vs. Empirical Audit ($p \\le 50{,}000$)",
        "",
        f"Total primes audited: $\\pi({report.max_p:,}) = {report.empirical_audits[0].total_primes:,}$.",
        f"Heath-Brown `{{2, 3, 5}}` union coverage: **{report.three_prime_union_count:,} / {report.empirical_audits[0].total_primes:,}** "
        f"(**{100.0 * report.three_prime_union_density:.2f}%** of primes $p \\le {report.max_p:,}$ have at least one of $\\{{2, 3, 5\\}}$ as a primitive root).",
        "",
        "| Base $a$ | $a_0^h$ | Core $a_1$ | Entangled ($a_1 \\equiv 1 \\pmod 4$) | Exact $\\delta(a)/A$ | Certified Hooley $\\delta(a)$ | Empirical $\\pi_a(50\\text{k})/\\pi(50\\text{k})$ | $|\\text{Err}|$ |",
        "| ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]

    for h, e in zip(report.hooley_densities, report.empirical_audits):
        lines.append(
            f"| `{h.base_a}` | `${h.a0}^{{{h.power_h}}}$` | `{h.squarefree_core_a1}` | `{h.entangled_mod4}` | "
            f"`{h.exact_multiplier_over_A}` | `{h.density_mid:.6f}` | `{e.empirical_density:.6f}` (`{e.primitive_root_count:,}`) | `{e.abs_error:.5f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Formal Z3 + Exact `Fraction` Gupta–Murty / Heath-Brown Sieve Certification",
            "",
            "Exact analytic threshold combining Heath-Brown's $k$-prime subgroup bound $(1 - \\beta)(1 + 1/k) < 1$ with linear lower-bound sieve positivity $s = \\theta / \\beta > 2 \\implies f(s) > 0$:",
            "$$\\theta > \\frac{2}{k + 1}.$$",
            "",
            "| $k$ Primes | Regime | $\\theta_{\\text{cap}}$ | Req. $\\theta >$ | Z3 Status | Witness $(\\beta, \\theta)$ | $s = \\theta/\\beta$ | Subgroup Exp. | Outward-Rounded $f(s)_{\\text{lo}}$ |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for c in report.heath_brown_cases:
        st = "**SAT (CERTIFIED)**" if c.z3_feasible else "`UNSAT (BLOCKED)`"
        wit = f"`({c.witness_beta}, {c.witness_theta})`" if c.z3_feasible else "—"
        s_str = f"`{c.sieve_s}`" if c.sieve_s else "—"
        sub_str = f"`{c.subgroup_exponent}`" if c.subgroup_exponent else "—"
        fs_str = f"`{c.linear_sieve_f_s_lo:.6f}`" if c.linear_sieve_f_s_lo is not None else "—"
        lines.append(
            f"| `{c.k_primes}` | `{c.regime}` | `{c.theta_cap}` | `{c.required_theta_strict_gt}` | {st} | {wit} | {s_str} | {sub_str} | {fs_str} |"
        )

    lines.extend(
        [
            "",
            "### Key Structural Takeaway",
            "- For $k = 1$ (classical Artin for a single prime like `2`), $\\theta > 1$ is required — **UNSAT** even under Elliott–Halberstam.",
            "- For $k = 2$ (a pair like `{2, 3}`), $\\theta > 2/3$ is required — **UNSAT** under both classical BV ($1/2$) and BFI ($4/7$).",
            "- For $k = 3$ (**Heath-Brown 1986**, `{2, 3, 5}`), $\\theta > 1/2$ is required — razor-edge **UNSAT** under strict $\\theta \\le 1/2$, and **CERTIFIED SAT** under Bombieri–Friedlander–Iwaniec / Fouvry–Iwaniec ($\\theta = 13/25 = 0.52$ or $4/7$) with strictly positive outward-rounded linear-sieve constant $f(s)_{\\text{lo}} > 0$!",
            "- For $k = 4$ (4 multiplicatively independent primes), $\\theta > 2/5$ suffices — **CERTIFIED SAT** even under classical Bombieri–Vinogradov ($\\theta = 1/2$).",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(
    output_path: Path | str = "results/phase17/artin_primitive_root_report.md",
    max_p: int = 50_000,
) -> ArtinSieveLabReport:
    """Run the Artin sieve lab and write the Markdown report to disk."""
    report = run_artin_sieve_lab(max_p=max_p)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate_markdown_report(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = write_report()
    print(f"[artin_primitive_root_lp] A in [{rep.artin_cert.artin_lo[:18]}, {rep.artin_cert.artin_hi[:18]}] (width={rep.artin_cert.enclosure_width:.2e})")
    print(f"  Heath-Brown {{2,3,5}} union up to {rep.max_p}: {rep.three_prime_union_count}/{rep.empirical_audits[0].total_primes} ({100*rep.three_prime_union_density:.2f}%)")
    for c in rep.heath_brown_cases:
        print(f"  k={c.k_primes} {c.regime}: SAT={c.z3_feasible} f(s)_lo={c.linear_sieve_f_s_lo}")
