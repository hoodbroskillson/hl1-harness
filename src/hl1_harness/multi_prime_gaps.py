"""Phase 6: Bounded prime gaps certifier for m >= 2 consecutive primes.

Optimizes and certifies (k, M_k, H(k)) triples targeting:
  - Unconditional Bombieri-Vinogradov (theta = 1/2): M_k > 4*(m - 1)
  - Conditional Elliott-Halberstam (theta = 1):      M_k > 2*(m - 1)
  - General level of distribution theta in (0, 1]:   M_k > 2*(m - 1) / theta

Pairs certified sieve lower bounds (`HighPrecisionMaynardSieve`, `PiecewiseRadialSieve`,
`SeparableProductSieve`) with `NarrowTupleOptimizer`, records witnesses into
`WitnessRegistry`, and exports standalone Core Lean 4 certificates.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.high_precision_sieve import (
    HighPrecisionMaynardSieve,
    SeparableProductSieve,
    SeparableSieveResult,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    export_sieve_threshold_lean,
    export_witness_record_lean,
    verify_lean_certificate,
)
from hl1_harness.polymath8b_sieve import PiecewiseRadialSieve
from hl1_harness.tuple_records import NarrowTupleOptimizer
from hl1_harness.witness_registry import WitnessRegistry


def threshold_for_m(
    m: int,
    regime: str = "BV",
    theta: Fraction | float | str | None = None,
) -> tuple[Fraction, Fraction, str]:
    """Compute the exact Maynard-Tao sieve threshold M_k > 2*(m - 1)/theta.

    Returns:
        (threshold_exact, theta_exact, normalized_regime_label)
    """
    if m < 2:
        raise ValueError(f"Number of consecutive primes m must be >= 2, got {m}.")

    if theta is not None:
        theta_frac = (
            theta
            if isinstance(theta, Fraction)
            else Fraction(str(theta)).limit_denominator(10_000)
        )
        if theta_frac <= 0 or theta_frac > 1:
            raise ValueError(f"Level of distribution theta must lie in (0, 1], got {theta_frac}.")
        reg_upper = regime.strip().upper()
        builtin_aliases = {"BV", "EH", "UNCONDITIONAL", "UNCONDITIONAL_BV", "ELLIOTT_HALBERSTAM"}
        label = f"theta={theta_frac}" if reg_upper in builtin_aliases else regime.strip()
        return Fraction(2 * (m - 1), 1) / theta_frac, theta_frac, label

    reg_upper = regime.strip().upper()
    if reg_upper in ("BV", "UNCONDITIONAL", "UNCONDITIONAL_BV"):
        return Fraction(4 * (m - 1), 1), Fraction(1, 2), "BV"
    if reg_upper in ("EH", "ELLIOTT_HALBERSTAM"):
        return Fraction(2 * (m - 1), 1), Fraction(1, 1), "EH"
    raise ValueError(f"Unknown regime {regime!r}. Expected 'BV', 'EH', or provide explicit theta.")


def _sanitize_slug(text: str) -> str:
    """Convert an arbitrary label (e.g. 'theta=3/5') into a safe filename/identifier slug."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", text.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "custom"


def _floor_rational(value: float, scale: int = 10**9) -> Fraction:
    """Conservatively floor a positive float to an exact rational p / scale <= value.

    Steps down by 1 IEEE-754 ulp via `math.nextafter(value, 0.0)` before exact integer
    flooring so the result is strictly <= both `Fraction(value)` and any higher-precision
    real value that rounded to `value`.
    """
    if not math.isfinite(value) or value <= 0:
        return Fraction(0, 1)
    safe_val = math.nextafter(value, 0.0)
    if safe_val <= 0:
        return Fraction(0, 1)
    exact = Fraction(safe_val)
    num = (exact.numerator * scale) // exact.denominator
    return Fraction(num, scale)


def find_min_k_separable(
    threshold: float | Fraction,
    dps: int = 80,
    k_min: int = 2,
    k_max: int | None = None,
    refine_mpmath: bool = True,
    safety_margin: float = 1e-7,
) -> SeparableSieveResult:
    """Binary-search for the minimal k where `SeparableProductSieve` rigorously beats `threshold`."""
    thresh_f = float(threshold)
    target_f = thresh_f + max(0.0, safety_margin)
    if thresh_f <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}.")
    if safety_margin < 0:
        raise ValueError(f"safety_margin must be >= 0, got {safety_margin}.")
    if k_min < 2:
        raise ValueError("k_min must be >= 2.")
    if k_max is not None and k_max < k_min:
        raise ValueError(f"k_max ({k_max}) must be >= k_min ({k_min}).")

    sieve = SeparableProductSieve(dps=dps)

    # 1. Bracket an upper bound hi where certified_lower_bound > target_f.
    lo = k_min
    hi_refined_res: SeparableSieveResult | None = None
    if k_max is not None:
        hi = k_max
        r_hi = sieve.optimize_separable(
            k=hi, objective="rigorous", compute_fft=False, refine_mpmath=False
        )
        if r_hi.certified_lower_bound <= target_f:
            if refine_mpmath:
                r_hi_ref = sieve.optimize_separable(
                    k=hi, objective="rigorous", compute_fft=False, refine_mpmath=True
                )
                if r_hi_ref.certified_lower_bound > target_f:
                    hi_refined_res = r_hi_ref
                else:
                    raise ValueError(
                        f"SeparableProductSieve did not exceed threshold {thresh_f} up to k_max={hi} "
                        f"(achieved {r_hi_ref.certified_lower_bound:.6f})."
                    )
            else:
                raise ValueError(
                    f"SeparableProductSieve did not exceed threshold {thresh_f} up to k_max={hi} "
                    f"(achieved {r_hi.certified_lower_bound:.6f})."
                )
    else:
        # Analytic heuristic starting guess: M_k ~ ln(k) - 2*ln(ln(k)) - 2
        hi = max(k_min, int(math.exp(min(30.0, thresh_f + 4.5))))
        while True:
            r_hi = sieve.optimize_separable(
                k=hi, objective="rigorous", compute_fft=False, refine_mpmath=False
            )
            if r_hi.certified_lower_bound > target_f:
                break
            lo = hi + 1
            hi *= 2
            if hi > 10**12:
                raise ValueError(f"Failed to bracket threshold {thresh_f} for k <= 10^12.")

    # 2. Binary search for minimal k with fast search.
    best_res: SeparableSieveResult | None = hi_refined_res
    if hi_refined_res is None:
        while lo < hi:
            mid = (lo + hi) // 2
            r_mid = sieve.optimize_separable(
                k=mid, objective="rigorous", compute_fft=False, refine_mpmath=False
            )
            if r_mid.certified_lower_bound > target_f:
                best_res = r_mid
                hi = mid
            else:
                lo = mid + 1

        if best_res is None or best_res.k != lo:
            best_res = sieve.optimize_separable(
                k=lo, objective="rigorous", compute_fft=False, refine_mpmath=refine_mpmath
            )

    # 3. Optional mpmath refinement using exponential step-down + binary search (O(log(delta_k))).
    if refine_mpmath:
        polished = sieve.optimize_separable(
            k=best_res.k, objective="rigorous", compute_fft=False, refine_mpmath=True
        )
        if polished.certified_lower_bound >= best_res.certified_lower_bound:
            best_res = polished

        # Exponentially probe below best_res.k to bracket how far mpmath refinement can reduce k.
        step = max(1, best_res.k // 200)
        hi_ref = best_res.k
        lo_ref = hi_ref
        while hi_ref > k_min:
            probe_k = max(k_min, hi_ref - step)
            cand = sieve.optimize_separable(
                k=probe_k, objective="rigorous", compute_fft=False, refine_mpmath=True
            )
            if cand.certified_lower_bound > target_f:
                best_res = cand
                hi_ref = probe_k
                if probe_k == k_min:
                    lo_ref = k_min
                    break
                step *= 2
            else:
                lo_ref = probe_k + 1
                break

        # Binary search in [lo_ref, hi_ref] if the bracket is non-trivial.
        # Cap iterations so gigantic k (e.g. 10^8) finishes within milliseconds/seconds.
        iters = 0
        while lo_ref < hi_ref and iters < 12:
            mid = (lo_ref + hi_ref) // 2
            cand = sieve.optimize_separable(
                k=mid, objective="rigorous", compute_fft=False, refine_mpmath=True
            )
            if cand.certified_lower_bound > target_f:
                best_res = cand
                hi_ref = mid
            else:
                lo_ref = mid + 1
            iters += 1

    return best_res


@dataclass
class MultiPrimeGapCertificate:
    """Certified (k, M_k, H(k)) triple proving liminf (p_{n+m-1} - p_n) <= H(k)."""

    m: int
    regime: str
    theta_exact: str
    threshold_exact: str
    threshold_float: float
    k: int
    ansatz_type: str
    M_k_exact: str
    M_k_float: float
    beats_threshold: bool
    diameter: int
    admissible: bool
    implied_gap_bound: int | None
    h_tuple: list[int] | None
    tuple_construction: str
    witness_id: str | None = None
    lean_certificate_path: str | None = None
    lean_theorem_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiPrimeGapCertifier:
    """Optimizes and certifies bounded prime gap triples (k, M_k, H(k)) for m >= 2 consecutive primes."""

    def __init__(self, witnesses: WitnessRegistry | None = None):
        self.witnesses = witnesses

    def certify(
        self,
        m: int,
        regime: str = "BV",
        theta: Fraction | float | str | None = None,
        method: str = "auto",
        k: int | None = None,
        degree: int = 4,
        knots: Sequence[Fraction | float | str] | None = None,
        dps: int = 80,
        max_denominator: int = 10**6,
        refine_mpmath: bool = True,
        prime_windows: int = 2_000,
        ils_kicks: int = 8,
        store_tuple_max_k: int = 5_000,
        record_witness: bool = True,
        export_lean_dir: str | Path | None = None,
        lean_max_k: int = 200,
        seed: int = 42,
    ) -> MultiPrimeGapCertificate:
        """Certify a (k, M_k, H(k)) triple for m consecutive primes under `regime`."""
        t0 = time.perf_counter()
        thresh_exact, theta_exact, reg_label = threshold_for_m(m=m, regime=regime, theta=theta)
        thresh_float = float(thresh_exact)

        chosen_method = method.strip().lower()
        if chosen_method == "auto":
            if thresh_exact <= 2 and (k is None or k <= 25):
                chosen_method = "high_precision"
            elif k is not None and k <= 150 and thresh_exact <= 4:
                chosen_method = "piecewise_radial" if knots is not None else "high_precision"
            else:
                chosen_method = "separable"

        basis_labels: list[str] = []
        coeffs_exact: list[str] = []
        sieve_meta: dict[str, Any] = {
            "m_primes": m,
            "regime": reg_label,
            "theta_exact": str(theta_exact),
            "threshold_exact": str(thresh_exact),
        }

        if chosen_method == "high_precision":
            target_k = k if k is not None else 5
            hp = HighPrecisionMaynardSieve(k=target_k, degree=degree, dps=dps)
            s_res = hp.optimize_certified(max_denominator=max_denominator)
            cert_k = s_res.k
            ansatz_type = "high_precision"
            M_k_frac = Fraction(s_res.certified_M_k_exact)
            M_k_exact = s_res.certified_M_k_exact
            M_k_float = s_res.certified_M_k
            basis_labels = [f"m_{p}" for p in s_res.basis_partitions]
            coeffs_exact = list(s_res.coefficients_exact)
            sieve_meta["I_k_exact"] = s_res.I_k_exact
            sieve_meta["J_k_exact"] = s_res.J_k_exact
            sieve_meta["degree"] = degree
            sieve_meta["dps"] = dps

        elif chosen_method == "piecewise_radial":
            target_k = k if k is not None else 50
            use_knots = knots if knots is not None else (Fraction(0), Fraction(1, 2), Fraction(1))
            pr = PiecewiseRadialSieve(k=target_k, degree=degree, knots=use_knots)
            p_res = pr.optimize_certified(max_denominator=max_denominator, dps=dps)
            cert_k = p_res.k
            ansatz_type = "piecewise_radial"
            M_k_frac = Fraction(p_res.M_k_exact)
            M_k_exact = p_res.M_k_exact
            M_k_float = p_res.M_k_float
            basis_labels = list(p_res.basis_labels)
            coeffs_exact = list(p_res.coefficients_exact)
            sieve_meta["I_k_exact"] = p_res.I_k_exact
            sieve_meta["J_k_exact"] = p_res.J_k_exact
            sieve_meta["degree"] = degree
            sieve_meta["knots"] = p_res.knots_exact
            sieve_meta["dps"] = dps

        elif chosen_method == "separable":
            if k is not None:
                sep = SeparableProductSieve(dps=dps)
                sep_res = sep.optimize_separable(
                    k=k, objective="rigorous", compute_fft=False, refine_mpmath=refine_mpmath
                )
            else:
                sep_res = find_min_k_separable(
                    threshold=thresh_exact, dps=dps, refine_mpmath=refine_mpmath
                )
            cert_k = sep_res.k
            ansatz_type = "separable_product_chernoff"
            # Floor conservatively to an exact rational <= certified_lower_bound for Lean 4 decide.
            M_k_frac = _floor_rational(sep_res.certified_lower_bound, scale=10**9)
            M_k_exact = str(M_k_frac)
            M_k_float = float(sep_res.certified_lower_bound)
            basis_labels = [f"g(t)=1/(1+{sep_res.A:.6f}*t) on [0,{sep_res.T:.8f}]"]
            coeffs_exact = ["1"]
            sieve_meta.update(
                {
                    "A": sep_res.A,
                    "T": sep_res.T,
                    "alpha": sep_res.alpha,
                    "chernoff_lower_bound": sep_res.chernoff_lower_bound,
                    "cantelli_lower_bound": sep_res.cantelli_lower_bound,
                    "chebyshev_lower_bound": sep_res.chebyshev_lower_bound,
                    "unconstrained_ratio": sep_res.unconstrained_ratio,
                    "dps": sep_res.dps,
                    "rational_bound_note": (
                        f"Conservative floor at 1e-9 of {sep_res.dps}-digit mpmath analytic Chernoff bound."
                    ),
                }
            )
        else:
            raise ValueError(
                f"Unknown method {method!r}. Choose 'auto', 'high_precision', 'piecewise_radial', or 'separable'."
            )

        beats = M_k_frac > thresh_exact

        # Construct narrow admissible k-tuple.
        tup_opt = NarrowTupleOptimizer(k=cert_k, seed=seed)
        tup_res = tup_opt.optimize(
            prime_windows=prime_windows,
            ils_kicks=ils_kicks if cert_k <= 500 else 0,
            compute_singular_series=(cert_k <= 200),
            materialize_max_k=store_tuple_max_k,
        )
        stored_tuple = (
            tup_res.best_tuple
            if (tup_res.best_tuple is not None and len(tup_res.best_tuple) <= store_tuple_max_k)
            else None
        )
        implied_gap = tup_res.diameter if (beats and tup_res.admissible) else None
        sieve_meta["tuple_construction"] = tup_res.tuple_construction
        sieve_meta["implied_gap_bound"] = implied_gap

        witness_id: str | None = None
        recorded_rec = None
        if record_witness and self.witnesses is not None:
            recorded_rec = self.witnesses.record(
                k=cert_k,
                ansatz_type=ansatz_type,
                M_k_exact=M_k_exact,
                M_k_float=M_k_float,
                h_tuple=stored_tuple,
                diameter=tup_res.diameter,
                singular_series=tup_res.singular_series,
                regime=f"{reg_label}_m{m}",
                basis_labels=basis_labels,
                coefficients_exact=coeffs_exact,
                metadata=sieve_meta,
                beats_bv_threshold=(M_k_frac > 4),
                beats_eh_threshold=(M_k_frac > 2),
            )
            witness_id = recorded_rec.witness_id

        lean_path_str: str | None = None
        lean_thm_name: str | None = None
        if export_lean_dir is not None and beats:
            out_dir = Path(export_lean_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            reg_slug = _sanitize_slug(reg_label)
            lean_file = out_dir / f"gap_m{m}_{reg_slug}_k{cert_k}_H{tup_res.diameter}.lean"
            cert: LeanCertificate
            if (
                recorded_rec is not None
                and recorded_rec.h_tuple is not None
                and cert_k <= lean_max_k
            ):
                cert = export_witness_record_lean(
                    recorded_rec,
                    threshold_num=thresh_exact.numerator,
                    threshold_den=thresh_exact.denominator,
                )
            else:
                I_for_lean = sieve_meta.get("I_k_exact", "1")
                J_for_lean = sieve_meta.get("J_k_exact", M_k_exact)
                thresh_slug = (
                    f"{thresh_exact.numerator}_over_{thresh_exact.denominator}"
                    if thresh_exact.denominator != 1
                    else f"{thresh_exact.numerator}"
                )
                cert = export_sieve_threshold_lean(
                    k=cert_k,
                    I_k_exact=I_for_lean,
                    J_k_exact=J_for_lean,
                    threshold_num=thresh_exact.numerator,
                    threshold_den=thresh_exact.denominator,
                    theorem_name=f"gap_m{m}_{reg_slug}_k{cert_k}_gt_{thresh_slug}",
                    metadata={
                        "m_primes": m,
                        "regime": reg_label,
                        "diameter": tup_res.diameter,
                        "tuple_construction": tup_res.tuple_construction,
                    },
                )
            cert = verify_lean_certificate(cert, output_path=lean_file)
            lean_path_str = str(lean_file)
            lean_thm_name = cert.theorem_name

        elapsed = time.perf_counter() - t0
        return MultiPrimeGapCertificate(
            m=m,
            regime=reg_label,
            theta_exact=str(theta_exact),
            threshold_exact=str(thresh_exact),
            threshold_float=thresh_float,
            k=cert_k,
            ansatz_type=ansatz_type,
            M_k_exact=M_k_exact,
            M_k_float=M_k_float,
            beats_threshold=beats,
            diameter=tup_res.diameter,
            admissible=tup_res.admissible,
            implied_gap_bound=implied_gap,
            h_tuple=stored_tuple,
            tuple_construction=tup_res.tuple_construction,
            witness_id=witness_id,
            lean_certificate_path=lean_path_str,
            lean_theorem_name=lean_thm_name,
            metadata=sieve_meta,
            elapsed_seconds=elapsed,
        )


def run_multi_prime_campaign(
    m_values: Sequence[int] = (2, 3, 4, 5),
    regimes: Sequence[str] = ("BV", "EH"),
    witnesses: WitnessRegistry | None = None,
    export_lean_dir: str | Path | None = None,
    dps: int = 80,
    refine_mpmath: bool = True,
    prime_windows: int = 2_000,
    ils_kicks: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a full bounded prime gaps certification campaign across (m, regime) targets."""
    certifier = MultiPrimeGapCertifier(witnesses=witnesses)
    certificates: list[dict[str, Any]] = []

    for m in m_values:
        for reg in regimes:
            cert = certifier.certify(
                m=int(m),
                regime=reg,
                method="auto",
                dps=dps,
                refine_mpmath=refine_mpmath,
                prime_windows=prime_windows,
                ils_kicks=ils_kicks,
                record_witness=(witnesses is not None),
                export_lean_dir=export_lean_dir,
                seed=seed,
            )
            certificates.append(cert.to_dict())

    certified_count = sum(
        1 for c in certificates if c["beats_threshold"] and c["admissible"]
    )
    return {
        "m_values": [int(m) for m in m_values],
        "regimes": list(regimes),
        "total_targets": len(certificates),
        "certified_count": certified_count,
        "certificates": certificates,
    }


def render_multi_prime_markdown(campaign_result: dict[str, Any]) -> str:
    """Render a GFM summary table of certified multi-prime gap bounds."""
    lines = [
        "# Bounded Prime Gaps for $m \\ge 2$ Consecutive Primes",
        "",
        f"- **Certified Targets:** {campaign_result.get('certified_count', 0)} / "
        f"{campaign_result.get('total_targets', 0)}",
        "",
        "| $m$ | Regime | Threshold | Certified $k$ | Certified $M_k$ | Ansatz | Diameter $H(k)$ | Implied $\\liminf(p_{n+m-1}-p_n)$ | Witness ID |",
        "| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for c in campaign_result.get("certificates", []):
        gap_str = (
            f"$\\le {c['implied_gap_bound']:,}$"
            if c.get("implied_gap_bound") is not None
            else "—"
        )
        wid = f"`{c['witness_id']}`" if c.get("witness_id") else "—"
        lines.append(
            f"| {c['m']} | {c['regime']} | $> {c['threshold_exact']}$ "
            f"| {c['k']:,} | {c['M_k_float']:.6f} | `{c['ansatz_type']}` "
            f"| {c['diameter']:,} | {gap_str} | {wid} |"
        )
    lines.append("")
    return "\n".join(lines)
