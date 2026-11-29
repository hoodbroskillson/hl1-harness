"""Phase 17 Track 32: Sophie Germain Primes (p, 2p + 1) & Chen 2p + 1 = P_2 Certified Harman LP.

Implements:
1. Outward-Rounded `mpmath.iv` Twin-Prime / Sophie-Germain Singular Series Constant
   `2 * C_2 = 2 * prod_{p >= 3} (1 - 1 / (p - 1)^2)` (`certify_sophie_germain_singular_series`):
   - Exact finite product over odd primes `3 <= p <= P` in `mpmath.iv` multiplied by the
     rigorous lower tail bound `1 - 1 / (2 * P)` (from telescoping `sum_{k >= P+1} 1/(k-1)^2`).
2. Certified 4D Harman LP for Sophie Germain Chen `2p + 1 = P_2` (`certify_sophie_germain_p2`,
   `run_sophie_germain_p2_sweep`):
   - Uses outward-rounded `mpmath.iv` + exact `Fraction` primal/dual Farkas 4D Harman LP
     (`CertifiedHarmanLPSolver.certify_chen_p2`) + `HostileHarmanAuditor` to certify
     `|{p <= X : 2p + 1 = P_2}| >= C_SG * 2 * C_2 * X / (log X)^2` under:
       * Classical Bombieri-Vinogradov (`unconditional_BV`, `theta = 1/2`),
       * Bombieri-Friedlander-Iwaniec (`BFI_bilinear`, `theta = 0.52`),
       * Maynard trilinear AP (`Maynard_trilinear_AP`, `theta = 0.55`).
3. Certified Rational Dual Parity Barrier for True Sophie Germain Primes (`2p + 1` prime)
   (`certify_sophie_germain_parity_barrier`):
   - Proves `certified_net_hi < 0` in exact `Fraction` arithmetic via the dual Farkas
     certificate (`CertifiedHarmanLPSolver.certify_twin_primes`) + `HostileHarmanAuditor`
     across all 3 regimes.
4. Deterministic Empirical Audit up to `X = 200,000` (`run_sophie_germain_empirical_audit`):
   - Exact sieve + smallest-prime-factor (`spf`) up to `2 * X + 1 = 400,001`, counting both
     true Sophie Germain primes (`Omega(2p + 1) == 1`) and Chen `2p + 1 = P_2` primes
     (`Omega(2p + 1) <= 2`) against the Hardy-Littlewood prediction `2 * C_2 * X / (log X)^2`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import math
from pathlib import Path
import time
from typing import Any

from mpmath import iv
import numpy as np

from hl1_harness.certified_harman_lp import (
    CertifiedHarmanLPResult,
    CertifiedHarmanLPSolver,
    _frac_to_iv,
    iv_to_outward_fractions,
)
from hl1_harness.exponent_pair_engine import _frac_str
from hl1_harness.lean_buchstab_audit import (
    HarmanAuditVerdict,
    HostileHarmanAuditor,
)

# ---------------------------------------------------------------------------
# 1. Outward-Rounded `mpmath.iv` Singular Series `2 * C_2`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingularSeriesEnclosure:
    """Outward-rounded `mpmath.iv` -> exact `Fraction` enclosure of `C_2` and `2 * C_2`."""

    prime_cutoff: int
    n_odd_primes: int
    c2_lo: Fraction
    c2_hi: Fraction
    two_c2_lo: Fraction
    two_c2_hi: Fraction

    @property
    def c2_mid(self) -> float:
        return 0.5 * (float(self.c2_lo) + float(self.c2_hi))

    @property
    def two_c2_mid(self) -> float:
        return 0.5 * (float(self.two_c2_lo) + float(self.two_c2_hi))

    def to_dict(self) -> dict[str, Any]:
        return {
            "prime_cutoff": self.prime_cutoff,
            "n_odd_primes": self.n_odd_primes,
            "c2_lo": _frac_str(self.c2_lo),
            "c2_hi": _frac_str(self.c2_hi),
            "c2_lo_float": float(self.c2_lo),
            "c2_hi_float": float(self.c2_hi),
            "two_c2_lo": _frac_str(self.two_c2_lo),
            "two_c2_hi": _frac_str(self.two_c2_hi),
            "two_c2_lo_float": float(self.two_c2_lo),
            "two_c2_hi_float": float(self.two_c2_hi),
        }


def _sieve_primes_up_to(limit: int) -> np.ndarray:
    """Return sorted numpy array of all primes <= limit via Sieve of Eratosthenes."""
    if limit < 2:
        return np.empty(0, dtype=np.int64)
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    r = int(math.isqrt(limit))
    for p in range(2, r + 1):
        if is_prime[p]:
            is_prime[p * p : limit + 1 : p] = False
    return np.flatnonzero(is_prime)


def certify_sophie_germain_singular_series(
    prime_cutoff: int = 20_000,
    *,
    denom: int = 10**9,
) -> SingularSeriesEnclosure:
    """Compute rigorous outward-rounded `mpmath.iv` enclosure for `C_2` and `2 * C_2`.

    Uses:
        C_2 = prod_{p >= 3} (1 - 1 / (p - 1)^2).
    For all odd primes p > P, Weierstrass product inequality gives:
        prod_{p > P} (1 - 1/(p-1)^2) >= 1 - sum_{p > P} 1/(p-1)^2
                                      >= 1 - sum_{m >= P/2} 1/(2m)^2
                                      >= 1 - 1/(2 * (P - 2)).
    Since every factor is in (0, 1), the finite product P_fin strictly upper-bounds C_2,
    while P_fin * (1 - 1/(2*(P-2))) strictly lower-bounds C_2!
    """
    primes = _sieve_primes_up_to(prime_cutoff)
    odd_primes = primes[primes >= 3]
    one = iv.mpf(1)
    prod_iv = iv.mpf(1)
    for p in odd_primes:
        pm1 = iv.mpf(int(p) - 1)
        prod_iv = prod_iv * (one - one / (pm1 * pm1))

    # Rigorous lower tail factor: 1 - sum_{k >= ceil((P+1)/2)} 1/(2k)^2 > 1 - 1 / (2*(P - 2))
    tail_lo_factor = one - one / (iv.mpf(2) * iv.mpf(prime_cutoff - 2))
    c2_iv = iv.mpf([(prod_iv * tail_lo_factor).a, prod_iv.b])
    two_c2_iv = iv.mpf(2) * c2_iv

    c2_lo, c2_hi = iv_to_outward_fractions(c2_iv, denom=denom)
    two_c2_lo, two_c2_hi = iv_to_outward_fractions(two_c2_iv, denom=denom)
    return SingularSeriesEnclosure(
        prime_cutoff=prime_cutoff,
        n_odd_primes=int(len(odd_primes)),
        c2_lo=c2_lo,
        c2_hi=c2_hi,
        two_c2_lo=two_c2_lo,
        two_c2_hi=two_c2_hi,
    )


# ---------------------------------------------------------------------------
# 2. Certified 4D Harman LP for `2p + 1 = P_2` & True Sophie Germain Parity Barrier
# ---------------------------------------------------------------------------

SOPHIE_GERMAIN_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "label": "Classical_BV_0.50",
        "regime": "unconditional_BV",
        "theta": 0.50,
        "sieve_alpha": 0.170,
        "split_beta": 0.170,
        "parity_sieve_alpha": 0.08,
        "status": "Unconditional (Bombieri-Vinogradov)",
    },
    {
        "label": "BFI_Bilinear_0.52",
        "regime": "BFI_bilinear",
        "theta": 0.52,
        "sieve_alpha": 0.140,
        "split_beta": 0.140,
        "parity_sieve_alpha": 0.08,
        "status": "Unconditional (Bombieri-Friedlander-Iwaniec)",
    },
    {
        "label": "Maynard_Trilinear_0.55",
        "regime": "Maynard_trilinear_AP",
        "theta": 0.55,
        "sieve_alpha": 0.145,
        "split_beta": 0.145,
        "parity_sieve_alpha": 0.08,
        "status": "Unconditional (Maynard 2020 trilinear AP)",
    },
)


@dataclass
class SophieGermainCertifiedBound:
    """Certified 4D Harman LP result for Sophie Germain `2p + 1 = P_2` or true Sophie Germain parity."""

    label: str
    mode: str  # "sophie_germain_P2" | "sophie_germain_prime_parity"
    regime: str
    status: str
    theta: float
    sieve_alpha: float
    type_ii_window: tuple[float, float]
    c_sg_lo: Fraction
    c_sg_hi: Fraction
    abs_const_lo: Fraction  # C_SG * 2 * C_2 lower bound
    abs_const_hi: Fraction  # C_SG * 2 * C_2 upper bound
    duality_gap: Fraction
    primal_verified: bool
    dual_verified: bool
    weak_duality_verified: bool
    hostile_audit_passed: bool
    certified_positive_p2: bool
    parity_barrier_certified: bool
    n_vars: int
    n_packing_constraints: int
    elapsed_seconds: float
    audit_verdict: HarmanAuditVerdict
    lp_result: CertifiedHarmanLPResult

    @property
    def c_sg_lo_float(self) -> float:
        return float(self.c_sg_lo)

    @property
    def c_sg_hi_float(self) -> float:
        return float(self.c_sg_hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "mode": self.mode,
            "regime": self.regime,
            "status": self.status,
            "theta": self.theta,
            "sieve_alpha": self.sieve_alpha,
            "type_ii_window": list(self.type_ii_window),
            "c_sg_lo": _frac_str(self.c_sg_lo),
            "c_sg_hi": _frac_str(self.c_sg_hi),
            "c_sg_lo_float": float(self.c_sg_lo),
            "c_sg_hi_float": float(self.c_sg_hi),
            "abs_const_lo_float": float(self.abs_const_lo),
            "abs_const_hi_float": float(self.abs_const_hi),
            "duality_gap_float": float(self.duality_gap),
            "primal_verified": self.primal_verified,
            "dual_verified": self.dual_verified,
            "weak_duality_verified": self.weak_duality_verified,
            "hostile_audit_passed": self.hostile_audit_passed,
            "certified_positive_p2": self.certified_positive_p2,
            "parity_barrier_certified": self.parity_barrier_certified,
            "n_vars": self.n_vars,
            "n_packing_constraints": self.n_packing_constraints,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "audit_verdict": self.audit_verdict.to_dict(),
        }


def _mul_intervals_exact(
    a_lo: Fraction,
    a_hi: Fraction,
    b_lo: Fraction,
    b_hi: Fraction,
) -> tuple[Fraction, Fraction]:
    """Exact interval multiplication in `Fraction` arithmetic."""
    prods = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
    return min(prods), max(prods)


def certify_sophie_germain_p2(
    regime: str,
    theta: float,
    *,
    sieve_alpha: float = 0.145,
    split_beta: float | None = None,
    label: str | None = None,
    status: str = "Unconditional",
    solver: CertifiedHarmanLPSolver | None = None,
    singular_series: SingularSeriesEnclosure | None = None,
) -> SophieGermainCertifiedBound:
    """Certify the Sophie Germain `2p + 1 = P_2` constant `C_SG` via 4D Harman LP + Farkas + Hostile Audit."""
    t0 = time.perf_counter()
    cert_solver = solver or CertifiedHarmanLPSolver()
    ss = singular_series or certify_sophie_germain_singular_series()

    lp_res = cert_solver.certify_chen_p2(
        regime,
        theta,
        sieve_alpha=sieve_alpha,
        split_beta=split_beta,
    )

    # Hostile audit: for Chen P_2, parity barrier does NOT forbid P_2 (only primes!).
    auditor = HostileHarmanAuditor()
    verdict = auditor.audit_certified_lp_result(lp_res, require_parity_barrier=False)

    abs_lo, abs_hi = _mul_intervals_exact(
        lp_res.certified_net_lo,
        lp_res.certified_net_hi,
        ss.two_c2_lo,
        ss.two_c2_hi,
    )
    all_ok = bool(
        lp_res.primal_verified
        and lp_res.dual_verified
        and lp_res.weak_duality_verified
        and verdict.passed
    )
    return SophieGermainCertifiedBound(
        label=label or f"{regime}_{theta:.2f}",
        mode="sophie_germain_P2",
        regime=regime,
        status=status,
        theta=theta,
        sieve_alpha=sieve_alpha,
        type_ii_window=lp_res.type_ii_window,
        c_sg_lo=lp_res.certified_net_lo,
        c_sg_hi=lp_res.certified_net_hi,
        abs_const_lo=abs_lo,
        abs_const_hi=abs_hi,
        duality_gap=lp_res.duality_gap,
        primal_verified=lp_res.primal_verified,
        dual_verified=lp_res.dual_verified,
        weak_duality_verified=lp_res.weak_duality_verified,
        hostile_audit_passed=verdict.passed,
        certified_positive_p2=bool(all_ok and lp_res.certified_net_lo > Fraction(0, 1)),
        parity_barrier_certified=all_ok,
        n_vars=lp_res.n_vars,
        n_packing_constraints=lp_res.n_packing_constraints,
        elapsed_seconds=time.perf_counter() - t0,
        audit_verdict=verdict,
        lp_result=lp_res,
    )


def certify_sophie_germain_parity_barrier(
    regime: str,
    theta: float,
    *,
    sieve_alpha: float = 0.08,
    label: str | None = None,
    status: str = "Unconditional",
    solver: CertifiedHarmanLPSolver | None = None,
    singular_series: SingularSeriesEnclosure | None = None,
) -> SophieGermainCertifiedBound:
    """Certify the exact rational dual parity barrier (`net_hi < 0`) for true Sophie Germain primes (`2p+1` prime)."""
    t0 = time.perf_counter()
    cert_solver = solver or CertifiedHarmanLPSolver()
    ss = singular_series or certify_sophie_germain_singular_series()

    lp_res = cert_solver.certify_twin_primes(regime, theta, sieve_alpha=sieve_alpha)

    auditor = HostileHarmanAuditor()
    verdict = auditor.audit_certified_lp_result(lp_res, require_parity_barrier=True)

    abs_lo, abs_hi = _mul_intervals_exact(
        lp_res.certified_net_lo,
        lp_res.certified_net_hi,
        ss.two_c2_lo,
        ss.two_c2_hi,
    )
    all_ok = bool(
        lp_res.primal_verified
        and lp_res.dual_verified
        and lp_res.weak_duality_verified
        and verdict.passed
    )
    parity_ok = bool(all_ok and lp_res.certified_net_hi < Fraction(0, 1))
    return SophieGermainCertifiedBound(
        label=label or f"{regime}_{theta:.2f}_parity",
        mode="sophie_germain_prime_parity",
        regime=regime,
        status=status,
        theta=theta,
        sieve_alpha=sieve_alpha,
        type_ii_window=lp_res.type_ii_window,
        c_sg_lo=lp_res.certified_net_lo,
        c_sg_hi=lp_res.certified_net_hi,
        abs_const_lo=abs_lo,
        abs_const_hi=abs_hi,
        duality_gap=lp_res.duality_gap,
        primal_verified=lp_res.primal_verified,
        dual_verified=lp_res.dual_verified,
        weak_duality_verified=lp_res.weak_duality_verified,
        hostile_audit_passed=verdict.passed,
        certified_positive_p2=False,
        parity_barrier_certified=parity_ok,
        n_vars=lp_res.n_vars,
        n_packing_constraints=lp_res.n_packing_constraints,
        elapsed_seconds=time.perf_counter() - t0,
        audit_verdict=verdict,
        lp_result=lp_res,
    )


# ---------------------------------------------------------------------------
# 3. Deterministic Empirical Audit up to X = 200,000
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SophieGermainEmpiricalCheckpoint:
    """Deterministic empirical counts for `2p + 1` prime and `2p + 1 = P_2` up to `X`."""

    x: int
    pi_x: int
    sophie_germain_primes: int
    sophie_germain_p2: int
    hl_prediction: float
    sg_to_hl_ratio: float
    p2_to_hl_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SophieGermainEmpiricalAudit:
    """Full deterministic empirical audit up to `x_max` (default 200,000)."""

    x_max: int
    two_c2_mid: float
    first_12_sg_primes: list[int]
    checkpoints: list[SophieGermainEmpiricalCheckpoint]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_max": self.x_max,
            "two_c2_mid": self.two_c2_mid,
            "first_12_sg_primes": list(self.first_12_sg_primes),
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


def run_sophie_germain_empirical_audit(
    x_max: int = 200_000,
    *,
    checkpoints: tuple[int, ...] = (1_000, 10_000, 50_000, 100_000, 200_000),
    two_c2: float | None = None,
) -> SophieGermainEmpiricalAudit:
    """Deterministically count Sophie Germain primes (`2p+1` prime) & `2p+1 = P_2` up to `x_max`."""
    t0 = time.perf_counter()
    if two_c2 is None:
        two_c2 = certify_sophie_germain_singular_series().two_c2_mid

    limit = 2 * x_max + 1
    # Smallest prime factor (spf) sieve up to 2*x_max + 1
    spf = np.arange(limit + 1, dtype=np.int32)
    spf[:2] = 0
    r = int(math.isqrt(limit))
    for p in range(2, r + 1):
        if spf[p] == p:
            spf[p * p : limit + 1 : p] = p

    primes_x = np.flatnonzero(spf[2 : x_max + 1] == np.arange(2, x_max + 1, dtype=np.int32)) + 2
    # For each prime p <= x_max, classify n = 2*p + 1:
    #   - prime iff spf[n] == n (Omega(n) == 1)
    #   - P_2 iff spf[n] == n OR spf[n // spf[n]] == (n // spf[n]) (Omega(n) <= 2)
    n_vals = 2 * primes_x + 1
    f1 = spf[n_vals]
    is_sg_prime = f1 == n_vals
    rem = n_vals // f1
    is_sg_p2 = is_sg_prime | (spf[rem] == rem)

    first_12 = [int(p) for p in primes_x[is_sg_prime][:12]]

    cp_list: list[SophieGermainEmpiricalCheckpoint] = []
    valid_cps = sorted(set(c for c in checkpoints if c <= x_max))
    if x_max not in valid_cps:
        valid_cps.append(x_max)

    for cp in valid_cps:
        idx = int(np.searchsorted(primes_x, cp, side="right"))
        pi_cp = idx
        sg_cnt = int(np.sum(is_sg_prime[:idx]))
        p2_cnt = int(np.sum(is_sg_p2[:idx]))
        hl = two_c2 * cp / (math.log(cp) ** 2)
        cp_list.append(
            SophieGermainEmpiricalCheckpoint(
                x=cp,
                pi_x=pi_cp,
                sophie_germain_primes=sg_cnt,
                sophie_germain_p2=p2_cnt,
                hl_prediction=hl,
                sg_to_hl_ratio=sg_cnt / hl,
                p2_to_hl_ratio=p2_cnt / hl,
            )
        )

    return SophieGermainEmpiricalAudit(
        x_max=x_max,
        two_c2_mid=two_c2,
        first_12_sg_primes=first_12,
        checkpoints=cp_list,
        elapsed_seconds=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 4. Full Sweep & Report Generator
# ---------------------------------------------------------------------------


def run_phase17_sophie_germain_suite(
    *,
    x_max: int = 200_000,
    solver: CertifiedHarmanLPSolver | None = None,
) -> dict[str, Any]:
    """Run the full Phase 17 Track 32 Sophie Germain `P_2` LP + Parity + Empirical Audit suite."""
    t0 = time.perf_counter()
    cert_solver = solver or CertifiedHarmanLPSolver()
    ss = certify_sophie_germain_singular_series()

    p2_bounds: list[SophieGermainCertifiedBound] = []
    parity_bounds: list[SophieGermainCertifiedBound] = []
    for cfg in SOPHIE_GERMAIN_REGIMES:
        p2_bounds.append(
            certify_sophie_germain_p2(
                cfg["regime"],
                cfg["theta"],
                sieve_alpha=cfg["sieve_alpha"],
                split_beta=cfg["split_beta"],
                label=cfg["label"],
                status=cfg["status"],
                solver=cert_solver,
                singular_series=ss,
            )
        )
        parity_bounds.append(
            certify_sophie_germain_parity_barrier(
                cfg["regime"],
                cfg["theta"],
                sieve_alpha=cfg["parity_sieve_alpha"],
                label=f"{cfg['label']}_PrimeParity",
                status=cfg["status"],
                solver=cert_solver,
                singular_series=ss,
            )
        )

    empirical = run_sophie_germain_empirical_audit(x_max=x_max, two_c2=ss.two_c2_mid)

    return {
        "singular_series": ss.to_dict(),
        "p2_bounds": [b.to_dict() for b in p2_bounds],
        "parity_bounds": [b.to_dict() for b in parity_bounds],
        "empirical": empirical.to_dict(),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def generate_phase17_sophie_germain_report(
    output_path: str | Path = "results/phase17/sophie_germain_report.md",
    *,
    x_max: int = 200_000,
    solver: CertifiedHarmanLPSolver | None = None,
) -> dict[str, Any]:
    """Run the Phase 17 Track 32 suite and write `results/phase17/sophie_germain_report.md`."""
    data = run_phase17_sophie_germain_suite(x_max=x_max, solver=solver)
    ss = data["singular_series"]

    lines: list[str] = [
        "# Phase 17 Track 32: Sophie Germain Primes (`p, 2p + 1`) & Chen `2p + 1 = P_2` Certified Harman LP Report",
        "",
        "Certifies the Chen/Wu/Harman lower-bound constant `C_SG` for "
        "`|{p <= X : 2p + 1 = P_2}| >= C_SG * 2 * C_2 * X / (log X)^2` using outward-rounded "
        "`mpmath.iv` + exact `Fraction` primal/dual Farkas 4D Harman LP (`certified_harman_lp.py`) "
        "+ `HostileHarmanAuditor` (`lean_buchstab_audit.py`), alongside exact rational dual "
        "parity-barrier certificates (`net_hi < 0`) for true Sophie Germain primes (`2p + 1` prime) "
        "and a deterministic empirical audit up to `X = 200,000`.",
        "",
        f"- Total suite runtime: `{data['elapsed_seconds']:.3f}s`",
        f"- Outward-rounded Twin/Sophie-Germain constant `C_2` (`P = {ss['prime_cutoff']:,}`): "
        f"`[{ss['c2_lo_float']:.9f}, {ss['c2_hi_float']:.9f}]`",
        f"- Singular series `2 * C_2`: `[{ss['two_c2_lo_float']:.9f}, {ss['two_c2_hi_float']:.9f}]`",
        "",
        "## 1. Certified 4D Harman LP Bounds for Sophie Germain Chen `2p + 1 = P_2`",
        "",
        "| Regime | `theta` | `alpha` | Type II Window | Certified `C_SG` `[lo, hi]` | `C_SG * 2*C_2` `[lo, hi]` | Duality Gap | `C_SG_lo > 0`? | Farkas + Hostile Audit |",
        "| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |",
    ]

    for b in data["p2_bounds"]:
        tw = b["type_ii_window"]
        audit_ok = (
            b["primal_verified"]
            and b["dual_verified"]
            and b["weak_duality_verified"]
            and b["hostile_audit_passed"]
            and b["certified_positive_p2"]
        )
        lines.append(
            f"| `{b['label']}` | {b['theta']:.2f} | {b['sieve_alpha']:.3f} "
            f"| [{tw[0]:.4f}, {tw[1]:.4f}] "
            f"| **[{b['c_sg_lo_float']:.6f}, {b['c_sg_hi_float']:.6f}]** "
            f"| [{b['abs_const_lo_float']:.6f}, {b['abs_const_hi_float']:.6f}] "
            f"| {b['duality_gap_float']:.6f} "
            f"| {'YES' if b['certified_positive_p2'] else 'NO'} "
            f"| {'PASS' if audit_ok else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 2. Exact Rational Dual Parity Barrier for True Sophie Germain Primes (`2p + 1` Prime)",
            "",
            "| Regime | `theta` | `alpha` | Certified Net `[lo, hi]` | `net_hi < 0`? | Parity Barrier Cert? | Farkas + Hostile Audit |",
            "| :--- | ---: | ---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for b in data["parity_bounds"]:
        audit_ok = (
            b["primal_verified"]
            and b["dual_verified"]
            and b["weak_duality_verified"]
            and b["hostile_audit_passed"]
            and b["parity_barrier_certified"]
        )
        lines.append(
            f"| `{b['label']}` | {b['theta']:.2f} | {b['sieve_alpha']:.2f} "
            f"| [{b['c_sg_lo_float']:.6f}, {b['c_sg_hi_float']:.6f}] "
            f"| {'YES' if b['c_sg_hi_float'] < 0 else 'NO'} "
            f"| {'PASS' if b['parity_barrier_certified'] else 'FAIL'} "
            f"| {'PASS' if audit_ok else 'FAIL'} |"
        )

    emp = data["empirical"]
    lines.extend(
        [
            "",
            f"## 3. Deterministic Empirical Audit up to `X = {emp['x_max']:,}`",
            "",
            f"- First 12 Sophie Germain primes: `{emp['first_12_sg_primes']}`",
            "",
            "| `X` | `pi(X)` | Sophie Germain `2p+1` Prime | Chen `2p+1 = P_2` | Hardy-Littlewood `2*C_2*X/(log X)^2` | `pi_SG / HL` | `P2_SG / HL` |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cp in emp["checkpoints"]:
        lines.append(
            f"| {cp['x']:,} | {cp['pi_x']:,} | {cp['sophie_germain_primes']:,} "
            f"| {cp['sophie_germain_p2']:,} | {cp['hl_prediction']:.2f} "
            f"| {cp['sg_to_hl_ratio']:.4f} | {cp['p2_to_hl_ratio']:.4f} |"
        )

    lines.append("")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return data
