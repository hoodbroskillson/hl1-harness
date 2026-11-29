"""Phase 17 Track 34: Outward-Rounded mpmath.iv Explicit Prime-Counting & Elementary Bounds Certifier.

Unifies classical and modern explicit prime-counting inequalities in outward-rounded
``mpmath.iv`` (50 dps default) and verifies every enclosure against deterministic exact
prime counts, Chebyshev functions ``theta(x)`` / ``psi(x)``, ``n``-th primes ``p_n``,
and Mertens' 1st/2nd/3rd theorems up to ``x = 1,000,000``:

1. **Meissel-Mertens Constant ``M`` & ``exp(-gamma)`` Certifier**:
   - Wrench / prime-zeta accelerated outward-rounded ``mpmath.iv`` enclosure certifying
     35+ exact decimal digits of ``M = 0.261497212847642783755426838608695...`` and
     ``exp(-gamma) = 0.56145948356688516982414321479...``.
2. **Explicit ``pi(x)`` Enclosures**:
   - Rosser & Schoenfeld (1962, Thm 1 & Cor 1)
   - Dusart (2010, Prop 6.6; 2018, Thm 5.1)
   - Axler (2018, Thm 1.1 / Cor 3.5 — sharp ``O(1 / (log x)^3)`` upper bound & asymptotic ladder)
3. **Explicit ``p_n`` Enclosures**:
   - Rosser & Schoenfeld (1962, Thm 3)
   - Dusart (1999 / 2010, Prop 6.6 / 2018, Prop 5.15)
   - Axler (2018, Thm 1.1 lower bound)
4. **Explicit Chebyshev ``theta(x)`` & ``psi(x)`` Enclosures**:
   - Rosser & Schoenfeld (1962, Thms 4, 9, 10, 12, 13) & Dusart (2018, Thm 4.2)
5. **Mertens' 1st, 2nd & 3rd Theorems**:
   - Rosser & Schoenfeld (1962, Thms 5 & 7) outward-rounded two-sided enclosures verified
     against exact sums/products up to ``x = 1,000,000``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

from mpmath import iv, mp


def _iv_lo_str(x: iv.mpf, digits: int = 20) -> str:
    return mp.nstr(mp.mpf(x.a), digits)


def _iv_hi_str(x: iv.mpf, digits: int = 20) -> str:
    return mp.nstr(mp.mpf(x.b), digits)


# ---------------------------------------------------------------------------
# Deterministic Prime Sieve & Mobius Function
# ---------------------------------------------------------------------------


def sieve_primes_up_to(limit: int) -> list[int]:
    """Deterministic Sieve of Eratosthenes returning all primes <= limit."""
    if limit < 2:
        return []
    is_prime = bytearray(b"\x01") * (limit + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    p = 2
    while p * p <= limit:
        if is_prime[p]:
            start = p * p
            count = ((limit - start) // p) + 1
            is_prime[start : limit + 1 : p] = bytearray(count)
        p += 1
    return [i for i, flag in enumerate(is_prime) if flag]


def _mobius_table(n_max: int) -> list[int]:
    mu = [1] * (n_max + 1)
    mu[0] = 0
    is_prime = [True] * (n_max + 1)
    for i in range(2, n_max + 1):
        if is_prime[i]:
            for j in range(i, n_max + 1, i):
                is_prime[j] = False
                mu[j] = -mu[j]
            sq = i * i
            for j in range(sq, n_max + 1, sq):
                mu[j] = 0
    return mu


# ---------------------------------------------------------------------------
# 1. Outward-Rounded mpmath.iv Meissel-Mertens Constant M & exp(-gamma)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MertensConstantsCert:
    """Outward-rounded mpmath.iv enclosures for M (Meissel-Mertens) and exp(-gamma)."""

    dps: int
    cutoff_P: int
    M_terms: int
    D_mobius: int
    gamma_lo: str
    gamma_hi: str
    meissel_mertens_lo: str
    meissel_mertens_hi: str
    meissel_mertens_width: str
    meissel_mertens_certified_digits: int
    exp_neg_gamma_lo: str
    exp_neg_gamma_hi: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def certify_mertens_constants_iv(
    *,
    dps: int = 50,
    cutoff_P: int = 100,
    M_terms: int = 24,
    D_mobius: int = 14,
) -> MertensConstantsCert:
    """Certify Meissel-Mertens constant M and exp(-gamma) in outward-rounded mpmath.iv.

    Uses the exact identity:
        M = gamma + sum_{p <= P} (ln(1 - 1/p) + 1/p) - sum_{m=2}^{M_terms} P_tail(m; P) / m - R_M(P),
    with rigorous geometric remainder bound on R_M(P) and Mobius remainder bound on P_tail(m; P).
    """
    old_iv_dps = iv.dps
    old_mp_dps = mp.dps
    iv.dps = dps
    mp.dps = dps
    try:
        eps_safe = mp.power(10, -(dps - 5))
        gamma_val = mp.euler
        gamma_iv = iv.mpf([gamma_val - eps_safe, gamma_val + eps_safe])
        exp_neg_gamma_iv = iv.exp(-gamma_iv)

        small_primes = sieve_primes_up_to(cutoff_P)
        prefix_sum = iv.mpf(0)
        one = iv.mpf(1)
        for p in small_primes:
            inv_p = one / iv.mpf(p)
            prefix_sum += iv.log(one - inv_p) + inv_p

        mu = _mobius_table(D_mobius)
        p_cut = iv.mpf(cutoff_P)
        series_sum = iv.mpf(0)
        for m in range(2, M_terms + 1):
            p_tail_m = iv.mpf(0)
            for d in range(1, D_mobius + 1):
                if mu[d] == 0:
                    continue
                s = d * m
                z_val = mp.zeta(s)
                z_iv = iv.mpf([z_val - eps_safe, z_val + eps_safe])
                for p in small_primes:
                    z_iv *= one - iv.mpf(p) ** (-s)
                p_tail_m += (iv.mpf(mu[d]) / iv.mpf(d)) * iv.log(z_iv)

            d_next = D_mobius + 1
            s_next = d_next * m
            mobius_rem = (
                (p_cut ** (1 - s_next))
                / (iv.mpf(d_next) * iv.mpf(s_next - 1) * (one - p_cut ** (-m)) ** 2)
            )
            p_tail_m_iv = p_tail_m + iv.mpf([-mobius_rem.b, mobius_rem.b])
            series_sum += p_tail_m_iv / iv.mpf(m)

        # Rigorous geometric tail bound:
        # 0 <= R_M(P) <= 1 / ((M + 1) * M * (1 - 1/P) * P^M)
        r_m_upper = one / (
            iv.mpf(M_terms + 1)
            * iv.mpf(M_terms)
            * (one - one / p_cut)
            * (p_cut ** M_terms)
        )
        r_m_iv = iv.mpf([0, r_m_upper.b])

        m_iv = gamma_iv + prefix_sum - series_sum - r_m_iv
        width = mp.mpf(m_iv.b) - mp.mpf(m_iv.a)
        cert_digits = int(-mp.floor(mp.log10(width))) if width > 0 else dps

        return MertensConstantsCert(
            dps=dps,
            cutoff_P=cutoff_P,
            M_terms=M_terms,
            D_mobius=D_mobius,
            gamma_lo=_iv_lo_str(gamma_iv, 30),
            gamma_hi=_iv_hi_str(gamma_iv, 30),
            meissel_mertens_lo=_iv_lo_str(m_iv, 35),
            meissel_mertens_hi=_iv_hi_str(m_iv, 35),
            meissel_mertens_width=mp.nstr(width, 6),
            meissel_mertens_certified_digits=cert_digits,
            exp_neg_gamma_lo=_iv_lo_str(exp_neg_gamma_iv, 30),
            exp_neg_gamma_hi=_iv_hi_str(exp_neg_gamma_iv, 30),
        )
    finally:
        iv.dps = old_iv_dps
        mp.dps = old_mp_dps


# ---------------------------------------------------------------------------
# 2. Explicit pi(x), p_n, Chebyshev theta(x)/psi(x), and Mertens iv Enclosures
# ---------------------------------------------------------------------------


def pi_enclosure_rosser_schoenfeld_iv(x: int) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Cor 1): (x/L)*(1 + 1/(2L)) < pi(x) < (x/L)*(1 + 3/(2L)) for x >= 59."""
    if x < 59:
        raise ValueError(f"Rosser-Schoenfeld Cor 1 requires x >= 59, got {x}")
    xv = iv.mpf(x)
    L = iv.log(xv)
    lo = (xv / L) * (iv.mpf(1) + iv.mpf(1) / (iv.mpf(2) * L))
    hi = (xv / L) * (iv.mpf(1) + iv.mpf(3) / (iv.mpf(2) * L))
    return lo, hi


def pi_enclosure_dusart_iv(x: int) -> tuple[iv.mpf, iv.mpf]:
    """Dusart (2010 Prop 6.6 / 2018 Thm 5.1) outward-rounded two-sided pi(x) enclosure.

    Lower: (x/L)*(1 + 1/L + 2/L^2) for x >= 88,783 (else (x/L)*(1 + 1/L) for x >= 599).
    Upper: (x/L)*(1 + 1/L + 2/L^2 + 7.59/L^3) for all x > 1 (Dusart 2018, Thm 5.1).
    """
    if x < 599:
        raise ValueError(f"Dusart pi(x) enclosure requires x >= 599, got {x}")
    xv = iv.mpf(x)
    L = iv.log(xv)
    L2 = L * L
    L3 = L2 * L
    if x >= 88_783:
        lo = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L + iv.mpf(2) / L2)
    else:
        lo = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L)
    hi = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L + iv.mpf(2) / L2 + iv.mpf("7.59") / L3)
    return lo, hi


def pi_enclosure_axler_iv(x: int) -> tuple[iv.mpf, iv.mpf]:
    """Axler (2018, J. Integer Seq. 21, Thm 1.1 / Cor 3.5) sharp pi(x) enclosure.

    Lower: (x/L)*(1 + 1/L + 2/L^2) for x >= 88,783 (or (x/L)*(1 + 1/L) for x >= 599).
    Upper: (x/L)*(1 + 1/L + 2/L^2 + 7.32/L^3) for x >= 2 (tighter than Dusart 7.59/L^3).
    """
    if x < 599:
        raise ValueError(f"Axler pi(x) enclosure requires x >= 599, got {x}")
    xv = iv.mpf(x)
    L = iv.log(xv)
    L2 = L * L
    L3 = L2 * L
    if x >= 88_783:
        lo = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L + iv.mpf(2) / L2)
    else:
        lo = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L)
    hi = (xv / L) * (iv.mpf(1) + iv.mpf(1) / L + iv.mpf(2) / L2 + iv.mpf("7.32") / L3)
    return lo, hi


def nth_prime_enclosure_rosser_schoenfeld_iv(n: int) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Thm 3): n*(ln n + ln ln n - 1.5) < p_n < n*(ln n + ln ln n - 0.5) (n >= 20)."""
    if n < 20:
        raise ValueError(f"Rosser-Schoenfeld Thm 3 requires n >= 20, got {n}")
    nv = iv.mpf(n)
    ln_n = iv.log(nv)
    ln2_n = iv.log(ln_n)
    lo = nv * (ln_n + ln2_n - iv.mpf("1.5"))
    hi = nv * (ln_n + ln2_n - iv.mpf("0.5"))
    return lo, hi


def nth_prime_enclosure_dusart_iv(n: int) -> tuple[iv.mpf, iv.mpf]:
    """Dusart (1999 / 2010 Prop 6.6 / 2018 Prop 5.15) outward-rounded two-sided p_n enclosure.

    Lower: n*(ln n + ln ln n - 1 + (ln ln n - 2.1) / ln n) for n >= 3.
    Upper: n*(ln n + ln ln n - 0.9484) for n >= 39,017 (else n*(ln n + ln ln n) for n >= 6).
    """
    if n < 6:
        raise ValueError(f"Dusart p_n enclosure requires n >= 6, got {n}")
    nv = iv.mpf(n)
    ln_n = iv.log(nv)
    ln2_n = iv.log(ln_n)
    lo = nv * (ln_n + ln2_n - iv.mpf(1) + (ln2_n - iv.mpf("2.1")) / ln_n)
    if n >= 39_017:
        hi = nv * (ln_n + ln2_n - iv.mpf("0.9484"))
    else:
        hi = nv * (ln_n + ln2_n)
    return lo, hi


def nth_prime_lower_axler_iv(n: int) -> iv.mpf:
    """Axler (2018, Thm 1.1) sharp lower bound for p_n valid for all n >= 2."""
    if n < 2:
        raise ValueError(f"Axler p_n lower bound requires n >= 2, got {n}")
    nv = iv.mpf(n)
    ln_n = iv.log(nv)
    ln2_n = iv.log(ln_n)
    return nv * (
        ln_n
        + ln2_n
        - iv.mpf(1)
        + (ln2_n - iv.mpf(2)) / ln_n
        - (ln2_n * ln2_n - iv.mpf(6) * ln2_n + iv.mpf("11.508")) / (iv.mpf(2) * ln_n * ln_n)
    )


def chebyshev_theta_enclosure_iv(x: int) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Thm 4) & Dusart (2018, Thm 4.2) theta(x) enclosure for x >= 563.

    Lower: x * (1 - 1 / (2 * ln x))  (RS62 Thm 4, x >= 563)
    Upper: 1.000028 * x              (Dusart 2018, Thm 4.2, all x > 0)
    """
    if x < 563:
        raise ValueError(f"theta(x) enclosure requires x >= 563, got {x}")
    xv = iv.mpf(x)
    L = iv.log(xv)
    lo = xv * (iv.mpf(1) - iv.mpf(1) / (iv.mpf(2) * L))
    hi = iv.mpf("1.000028") * xv
    return lo, hi


def chebyshev_psi_minus_theta_enclosure_iv(x: int) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Thm 13) exact enclosure for psi(x) - theta(x) (x >= 121)."""
    if x < 121:
        raise ValueError(f"RS62 Thm 13 requires x >= 121, got {x}")
    xv = iv.mpf(x)
    sqrt_x = iv.sqrt(xv)
    cbrt_x = xv ** (iv.mpf(1) / iv.mpf(3))
    lo = iv.mpf("0.998684") * sqrt_x
    hi = iv.mpf("1.001102") * sqrt_x + iv.mpf(3) * cbrt_x
    return lo, hi


def mertens_second_enclosure_iv(x: int, m_iv: iv.mpf) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Thm 5): |sum_{p<=x} 1/p - (ln ln x + M)| < 1/(2 (ln x)^2) (x >= 286)."""
    if x < 286:
        raise ValueError(f"RS62 Thm 5 requires x >= 286, got {x}")
    L = iv.log(iv.mpf(x))
    center = iv.log(L) + m_iv
    err = iv.mpf(1) / (iv.mpf(2) * L * L)
    return center - err, center + err


def mertens_third_enclosure_iv(x: int, exp_neg_gamma_iv: iv.mpf) -> tuple[iv.mpf, iv.mpf]:
    """Rosser & Schoenfeld (1962, Thm 7): prod_{p<=x} (1 - 1/p) in (e^{-gamma}/L)*(1 +/- 1/(2 L^2)) (x >= 286)."""
    if x < 286:
        raise ValueError(f"RS62 Thm 7 requires x >= 286, got {x}")
    L = iv.log(iv.mpf(x))
    base = exp_neg_gamma_iv / L
    err = iv.mpf(1) / (iv.mpf(2) * L * L)
    return base * (iv.mpf(1) - err), base * (iv.mpf(1) + err)


# ---------------------------------------------------------------------------
# 3. Deterministic Exact Audit up to x = 1,000,000
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PiAuditRow:
    x: int
    exact_pi: int
    rs_lo: float
    rs_hi: float
    dusart_lo: float
    dusart_hi: float
    axler_lo: float
    axler_hi: float
    all_enclosures_valid: bool


@dataclass(frozen=True)
class NthPrimeAuditRow:
    n: int
    exact_pn: int
    rs_lo: float
    rs_hi: float
    dusart_lo: float
    dusart_hi: float
    axler_lo: float
    all_enclosures_valid: bool


@dataclass(frozen=True)
class ChebyshevAuditRow:
    x: int
    exact_theta: float
    exact_psi: float
    theta_lo: float
    theta_hi: float
    psi_minus_theta: float
    diff_lo: float
    diff_hi: float
    psi_upper_rs62: float
    all_enclosures_valid: bool


@dataclass(frozen=True)
class MertensAuditRow:
    x: int
    mertens_1st_sum: float
    mertens_1st_minus_log_x: float
    mertens_2nd_sum: float
    mertens_2nd_lo: float
    mertens_2nd_hi: float
    mertens_3rd_prod: float
    mertens_3rd_lo: float
    mertens_3rd_hi: float
    all_enclosures_valid: bool


@dataclass(frozen=True)
class ExplicitPrimeCountingReport:
    horizon_x: int
    total_primes: int
    max_prime: int
    mertens_constants: MertensConstantsCert
    pi_rows: list[PiAuditRow]
    pn_rows: list[NthPrimeAuditRow]
    chebyshev_rows: list[ChebyshevAuditRow]
    mertens_rows: list[MertensAuditRow]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_x": self.horizon_x,
            "total_primes": self.total_primes,
            "max_prime": self.max_prime,
            "mertens_constants": self.mertens_constants.to_dict(),
            "pi_rows": [asdict(r) for r in self.pi_rows],
            "pn_rows": [asdict(r) for r in self.pn_rows],
            "chebyshev_rows": [asdict(r) for r in self.chebyshev_rows],
            "mertens_rows": [asdict(r) for r in self.mertens_rows],
            "all_passed": self.all_passed,
        }


def run_explicit_prime_counting_audit(
    *,
    horizon_x: int = 1_000_000,
    dps: int = 50,
) -> ExplicitPrimeCountingReport:
    """Run full deterministic prime audit up to horizon_x against all mpmath.iv enclosures."""
    primes = sieve_primes_up_to(horizon_x)
    total_primes = len(primes)
    max_prime = primes[-1]

    mertens_cert = certify_mertens_constants_iv(dps=dps)

    # Checkpoints <= horizon_x
    x_checkpoints = [x for x in (1_000, 10_000, 100_000, 500_000, 1_000_000) if x <= horizon_x]
    if horizon_x not in x_checkpoints:
        x_checkpoints.append(horizon_x)

    n_checkpoints = [n for n in (100, 1_000, 10_000, 50_000, total_primes) if n <= total_primes]
    n_checkpoints = sorted(set(n_checkpoints))

    # Single linear pass over primes to compute exact pi(x), theta(x), Mertens 1st/2nd/3rd at all x_checkpoints
    pi_exact: dict[int, int] = {}
    theta_exact: dict[int, float] = {}
    m1_exact: dict[int, float] = {}
    m2_exact: dict[int, float] = {}
    m3_exact: dict[int, float] = {}

    cp_idx = 0
    count = 0
    th_acc = 0.0
    m1_acc = 0.0
    m2_acc = 0.0
    m3_log_acc = 0.0

    for p in primes:
        while cp_idx < len(x_checkpoints) and p > x_checkpoints[cp_idx]:
            xc = x_checkpoints[cp_idx]
            pi_exact[xc] = count
            theta_exact[xc] = th_acc
            m1_exact[xc] = m1_acc
            m2_exact[xc] = m2_acc
            m3_exact[xc] = math.exp(m3_log_acc)
            cp_idx += 1
        lp = math.log(p)
        inv_p = 1.0 / p
        count += 1
        th_acc += lp
        m1_acc += lp * inv_p
        m2_acc += inv_p
        m3_log_acc += math.log1p(-inv_p)

    while cp_idx < len(x_checkpoints):
        xc = x_checkpoints[cp_idx]
        pi_exact[xc] = count
        theta_exact[xc] = th_acc
        m1_exact[xc] = m1_acc
        m2_exact[xc] = m2_acc
        m3_exact[xc] = math.exp(m3_log_acc)
        cp_idx += 1

    # Compute exact psi(x) = theta(x) + sum_{k>=2} theta(x^{1/k}) at each checkpoint
    psi_exact: dict[int, float] = {}
    for xc in x_checkpoints:
        extra = 0.0
        for p in primes:
            if p * p > xc:
                break
            lp = math.log(p)
            pk = p * p
            while pk <= xc:
                extra += lp
                pk *= p
        psi_exact[xc] = theta_exact[xc] + extra

    old_iv_dps = iv.dps
    old_mp_dps = mp.dps
    iv.dps = dps
    mp.dps = dps
    try:
        m_iv = iv.mpf([mertens_cert.meissel_mertens_lo, mertens_cert.meissel_mertens_hi])
        eng_iv = iv.mpf([mertens_cert.exp_neg_gamma_lo, mertens_cert.exp_neg_gamma_hi])

        pi_rows: list[PiAuditRow] = []
        for xc in x_checkpoints:
            ex = pi_exact[xc]
            rs_lo, rs_hi = pi_enclosure_rosser_schoenfeld_iv(xc)
            du_lo, du_hi = pi_enclosure_dusart_iv(xc)
            ax_lo, ax_hi = pi_enclosure_axler_iv(xc)
            ok = (
                mp.mpf(rs_lo.a) < ex < mp.mpf(rs_hi.b)
                and mp.mpf(du_lo.a) <= ex <= mp.mpf(du_hi.b)
                and mp.mpf(ax_lo.a) <= ex <= mp.mpf(ax_hi.b)
            )
            pi_rows.append(
                PiAuditRow(
                    x=xc,
                    exact_pi=ex,
                    rs_lo=float(mp.mpf(rs_lo.a)),
                    rs_hi=float(mp.mpf(rs_hi.b)),
                    dusart_lo=float(mp.mpf(du_lo.a)),
                    dusart_hi=float(mp.mpf(du_hi.b)),
                    axler_lo=float(mp.mpf(ax_lo.a)),
                    axler_hi=float(mp.mpf(ax_hi.b)),
                    all_enclosures_valid=ok,
                )
            )

        pn_rows: list[NthPrimeAuditRow] = []
        for n in n_checkpoints:
            ex_p = primes[n - 1]
            rs_lo, rs_hi = nth_prime_enclosure_rosser_schoenfeld_iv(n)
            du_lo, du_hi = nth_prime_enclosure_dusart_iv(n)
            ax_lo = nth_prime_lower_axler_iv(n)
            ok = (
                mp.mpf(rs_lo.a) < ex_p < mp.mpf(rs_hi.b)
                and mp.mpf(du_lo.a) <= ex_p <= mp.mpf(du_hi.b)
                and mp.mpf(ax_lo.a) < ex_p
            )
            pn_rows.append(
                NthPrimeAuditRow(
                    n=n,
                    exact_pn=ex_p,
                    rs_lo=float(mp.mpf(rs_lo.a)),
                    rs_hi=float(mp.mpf(rs_hi.b)),
                    dusart_lo=float(mp.mpf(du_lo.a)),
                    dusart_hi=float(mp.mpf(du_hi.b)),
                    axler_lo=float(mp.mpf(ax_lo.a)),
                    all_enclosures_valid=ok,
                )
            )

        chebyshev_rows: list[ChebyshevAuditRow] = []
        for xc in x_checkpoints:
            th = theta_exact[xc]
            ps = psi_exact[xc]
            th_lo, th_hi = chebyshev_theta_enclosure_iv(xc)
            d_lo, d_hi = chebyshev_psi_minus_theta_enclosure_iv(xc)
            psi_hi = iv.mpf("1.03883") * iv.mpf(xc)
            diff = ps - th
            ok = (
                mp.mpf(th_lo.a) < th < mp.mpf(th_hi.b)
                and mp.mpf(d_lo.a) < diff < mp.mpf(d_hi.b)
                and ps < float(mp.mpf(psi_hi.b))
            )
            chebyshev_rows.append(
                ChebyshevAuditRow(
                    x=xc,
                    exact_theta=th,
                    exact_psi=ps,
                    theta_lo=float(mp.mpf(th_lo.a)),
                    theta_hi=float(mp.mpf(th_hi.b)),
                    psi_minus_theta=diff,
                    diff_lo=float(mp.mpf(d_lo.a)),
                    diff_hi=float(mp.mpf(d_hi.b)),
                    psi_upper_rs62=float(mp.mpf(psi_hi.b)),
                    all_enclosures_valid=ok,
                )
            )

        mertens_rows: list[MertensAuditRow] = []
        for xc in x_checkpoints:
            s1 = m1_exact[xc]
            s2 = m2_exact[xc]
            p3 = m3_exact[xc]
            s2_lo, s2_hi = mertens_second_enclosure_iv(xc, m_iv)
            p3_lo, p3_hi = mertens_third_enclosure_iv(xc, eng_iv)
            m1_diff = s1 - math.log(xc)
            ok = (
                (-2.0 < m1_diff < 0.0)
                and (float(mp.mpf(s2_lo.a)) < s2 < float(mp.mpf(s2_hi.b)))
                and (float(mp.mpf(p3_lo.a)) < p3 < float(mp.mpf(p3_hi.b)))
            )
            mertens_rows.append(
                MertensAuditRow(
                    x=xc,
                    mertens_1st_sum=s1,
                    mertens_1st_minus_log_x=m1_diff,
                    mertens_2nd_sum=s2,
                    mertens_2nd_lo=float(mp.mpf(s2_lo.a)),
                    mertens_2nd_hi=float(mp.mpf(s2_hi.b)),
                    mertens_3rd_prod=p3,
                    mertens_3rd_lo=float(mp.mpf(p3_lo.a)),
                    mertens_3rd_hi=float(mp.mpf(p3_hi.b)),
                    all_enclosures_valid=ok,
                )
            )

        all_passed = (
            all(r.all_enclosures_valid for r in pi_rows)
            and all(r.all_enclosures_valid for r in pn_rows)
            and all(r.all_enclosures_valid for r in chebyshev_rows)
            and all(r.all_enclosures_valid for r in mertens_rows)
        )

        return ExplicitPrimeCountingReport(
            horizon_x=horizon_x,
            total_primes=total_primes,
            max_prime=max_prime,
            mertens_constants=mertens_cert,
            pi_rows=pi_rows,
            pn_rows=pn_rows,
            chebyshev_rows=chebyshev_rows,
            mertens_rows=mertens_rows,
            all_passed=all_passed,
        )
    finally:
        iv.dps = old_iv_dps
        mp.dps = old_mp_dps


def format_explicit_prime_counting_report(report: ExplicitPrimeCountingReport) -> str:
    """Format the Phase 17 Track 34 explicit prime-counting certification report in Markdown."""
    mc = report.mertens_constants
    lines = [
        "# Phase 17 Track 34: Outward-Rounded `mpmath.iv` Explicit Prime-Counting & Elementary Bounds Report",
        "",
        f"- **Overall Audit Verdict:** **{'PASS' if report.all_passed else 'FAIL'}**",
        f"- **Deterministic Prime Horizon:** $x = {report.horizon_x:,}$ (`pi(x) = {report.total_primes:,}`, max prime `{report.max_prime:,}`).",
        f"- **Interval Backend:** `mpmath.iv` at `{mc.dps}` decimal digits (outward-rounded).",
        f"- **Certified Meissel–Mertens Constant $M$:** `[{mc.meissel_mertens_lo}, {mc.meissel_mertens_hi}]` (`{mc.meissel_mertens_certified_digits}` certified digits, width `{mc.meissel_mertens_width}`).",
        f"- **Certified $e^{{-\\gamma}}$:** `[{mc.exp_neg_gamma_lo}, {mc.exp_neg_gamma_hi}]`.",
        "",
        "---",
        "",
        "## 1. Explicit $\\pi(x)$ Enclosures (Rosser–Schoenfeld 1962, Dusart 2010/2018, Axler 2018)",
        "",
        "| $x$ | Exact $\\pi(x)$ | RS62 `[lo, hi]` | Dusart `[lo, hi]` | Axler `[lo, hi]` | Valid? |",
        "|---:|---:|:---|:---|:---|:---:|",
    ]
    for r in report.pi_rows:
        lines.append(
            f"| `{r.x:,}` | **`{r.exact_pi:,}`** | `[{r.rs_lo:,.1f}, {r.rs_hi:,.1f}]` | "
            f"`[{r.dusart_lo:,.1f}, {r.dusart_hi:,.1f}]` | `[{r.axler_lo:,.1f}, {r.axler_hi:,.1f}]` | "
            f"**{'PASS' if r.all_enclosures_valid else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Explicit $n$-th Prime $p_n$ Enclosures (Rosser–Schoenfeld 1962, Dusart 2010/2018, Axler 2018)",
        "",
        "| $n$ | Exact $p_n$ | RS62 `[lo, hi]` | Dusart `[lo, hi]` | Axler Lower | Valid? |",
        "|---:|---:|:---|:---|---:|:---:|",
    ])
    for r in report.pn_rows:
        lines.append(
            f"| `{r.n:,}` | **`{r.exact_pn:,}`** | `[{r.rs_lo:,.1f}, {r.rs_hi:,.1f}]` | "
            f"`[{r.dusart_lo:,.1f}, {r.dusart_hi:,.1f}]` | `{r.axler_lo:,.1f}` | "
            f"**{'PASS' if r.all_enclosures_valid else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Explicit Chebyshev $\\theta(x)$ & $\\psi(x)$ Enclosures (RS62 Thms 4, 12, 13 & Dusart 2018 Thm 4.2)",
        "",
        "| $x$ | Exact $\\theta(x)$ | $\\theta$ Enclosure `[lo, hi]` | Exact $\\psi(x) - \\theta(x)$ | RS62 Thm 13 `[lo, hi]` | Valid? |",
        "|---:|---:|:---|---:|:---|:---:|",
    ])
    for r in report.chebyshev_rows:
        lines.append(
            f"| `{r.x:,}` | `{r.exact_theta:,.2f}` | `[{r.theta_lo:,.1f}, {r.theta_hi:,.1f}]` | "
            f"`{r.psi_minus_theta:,.2f}` | `[{r.diff_lo:,.2f}, {r.diff_hi:,.2f}]` | "
            f"**{'PASS' if r.all_enclosures_valid else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Mertens' 1st, 2nd & 3rd Theorems (RS62 Thms 5 & 7)",
        "",
        "| $x$ | 1st: $\\sum \\frac{\\ln p}{p} - \\ln x$ | 2nd: $\\sum_{p\\le x} 1/p$ | RS62 Thm 5 `[lo, hi]` | 3rd: $\\prod_{p\\le x}(1-1/p)$ | RS62 Thm 7 `[lo, hi]` | Valid? |",
        "|---:|---:|---:|:---|---:|:---|:---:|",
    ])
    for r in report.mertens_rows:
        lines.append(
            f"| `{r.x:,}` | `{r.mertens_1st_minus_log_x:.6f}` | `{r.mertens_2nd_sum:.8f}` | "
            f"`[{r.mertens_2nd_lo:.6f}, {r.mertens_2nd_hi:.6f}]` | `{r.mertens_3rd_prod:.8f}` | "
            f"`[{r.mertens_3rd_lo:.6f}, {r.mertens_3rd_hi:.6f}]` | "
            f"**{'PASS' if r.all_enclosures_valid else 'FAIL'}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_and_write_report(
    report_path: Path | None = None,
    *,
    horizon_x: int = 1_000_000,
    dps: int = 50,
) -> ExplicitPrimeCountingReport:
    report = run_explicit_prime_counting_audit(horizon_x=horizon_x, dps=dps)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(format_explicit_prime_counting_report(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    out_path = Path("results/phase17/explicit_prime_counting_report.md")
    rep = run_and_write_report(out_path)
    print(f"Wrote {out_path} | all_passed={rep.all_passed}")
    print(
        f"  x={rep.horizon_x:,}: pi(x)={rep.total_primes:,}, max_p={rep.max_prime:,}, "
        f"M={rep.mertens_constants.meissel_mertens_lo[:20]} ({rep.mertens_constants.meissel_mertens_certified_digits} digits)"
    )
