"""Phase 8 Workstream 1: Certified H_3 (m=4 BV) and H_4 (m=5 BV) Multi-Prime Gap Records.

Uses the generalized exponential-tilted separable sieve ansatz
    g(t) = exp(-B*t) * (1 + A*t)^{-beta}   on [0, T]
from `MultiPoleSeparableSieve` together with 100% outward-rounded `mpmath.iv`
certification via `certify_generalized_separable_iv`, smashing the Phase 6
single-pole bounds:
  - m = 4 BV (M_k > 12.0): prior k = 1,772,604, H_3 <= 29,050,680
  - m = 5 BV (M_k > 16.0): prior k = 109,257,179, H_4 <= 2,398,660,268
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from hl1_harness.multipole_interval_sieve import (
    GeneralizedIntervalCertResult,
    MultiPoleSeparableSieve,
    _format_decimal_param,
    certify_generalized_separable_iv,
)
from hl1_harness.tuple_records import (
    rosser_schoenfeld_prime_window_bound,
    scan_prime_window_tuple,
)

# ---------------------------------------------------------------------------
# Phase 6 single-pole baselines (Bombieri-Vinogradov theta = 1/2)
# ---------------------------------------------------------------------------

PHASE6_H3_BASELINE: dict[str, int | float] = {
    "m": 4,
    "threshold": 12.0,
    "prior_k": 1_772_604,
    "prior_diameter": 29_050_680,
}

PHASE6_H4_BASELINE: dict[str, int | float] = {
    "m": 5,
    "threshold": 16.0,
    "prior_k": 109_257_179,
    "prior_diameter": 2_398_660_268,
}

# ---------------------------------------------------------------------------
# Hardcoded winning exact rational parameters certified in outward-rounded iv
# ---------------------------------------------------------------------------

CERTIFIED_H3_SPEC: dict[str, Any] = {
    "m": 4,
    "threshold": 12.0,
    "k": 1_400_571,
    "A_str": "343872901/20",
    "B_str": "866016321/20000000",
    "beta_str": "499340327/500000000",
    "T_str": "2579774141/100000000000",
    "theta_str": "7725711953/100000000",
    "n_subintervals": 8192,
    "dps": 30,
    "prior_k": 1_772_604,
    "prior_diameter": 29_050_680,
}

CERTIFIED_H4_SPEC: dict[str, Any] = {
    "m": 5,
    "threshold": 16.0,
    "k": 82_382_813,
    "A_str": "1342049591",
    "B_str": "6091196537/100000000",
    "beta_str": "9993250747/10000000000",
    "T_str": "374593067/20000000000",
    "theta_str": "218281557/2000000",
    "n_subintervals": 16384,
    "dps": 30,
    "prior_k": 109_257_179,
    "prior_diameter": 2_398_660_268,
}


@dataclass
class H3H4Record:
    """Certified multi-prime gap record for H_{m-1} under Bombieri-Vinogradov (theta = 1/2)."""

    m: int
    threshold: float
    k: int
    A_str: str
    B_str: str
    beta_str: str
    T_str: str
    theta_str: str
    M_k_lower_bound: float
    certified_iv: bool
    diameter_upper_bound: int
    diameter_method: str
    prior_k: int
    prior_diameter: int
    diameter_saved: int
    n_subintervals: int = 8192
    dps: int = 30
    M_k_lower_bound_str: str = ""
    tail_hi: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _polish_generalized_params(
    sieve: MultiPoleSeparableSieve,
    k: int,
) -> tuple[float, float, float, float, float, float]:
    """Run MultiPoleSeparableSieve optimization followed by a tighter Nelder-Mead polish."""
    A, B, beta, T, theta, est = sieve.optimize_generalized_params(k)
    alpha = math.log1p(A * T)

    def neg_obj(x: np.ndarray) -> float:
        av, bv, betav, lt, lth = (float(v) for v in x)
        if (
            bv < 0.0
            or betav <= 0.15
            or betav > 3.5
            or lt > -1e-4
            or lt < -25.0
            or lth < -10.0
            or lth > 12.0
        ):
            return 0.0
        return -sieve.evaluate_chernoff_float64(
            k, av, bv, betav, math.exp(lt), math.exp(lth)
        )

    x0 = np.array([alpha, B, beta, math.log(T), math.log(theta)], dtype=np.float64)
    res = minimize(
        neg_obj,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-10},
    )
    pol_val = -float(res.fun)
    if pol_val > est:
        av, bv, betav, lt, lth = (float(v) for v in res.x)
        T_v = math.exp(lt)
        th_v = math.exp(lth)
        A_v = math.expm1(av) / T_v
        return A_v, max(0.0, bv), betav, T_v, th_v, pol_val
    return A, B, beta, T, theta, est


def _compute_diameter_bound(
    k: int,
    *,
    use_prime_window_scan: bool,
    max_windows: int = 2_000,
) -> tuple[int, str]:
    """Compute a rigorous upper bound on H(k) via prime-window scan or Rosser-Schoenfeld."""
    if use_prime_window_scan:
        try:
            diam, _, p_first, p_last = scan_prime_window_tuple(
                k, max_windows=max_windows, materialize_tuple=False
            )
            return diam, f"prime_window[{p_first:,}..{p_last:,}] ({k:,} consecutive primes > {k:,})"
        except Exception:
            pass
    rs_diam = rosser_schoenfeld_prime_window_bound(k)
    return rs_diam, f"rosser_schoenfeld_prime_window_bound (all {k:,} consecutive primes > {k:,})"


def _build_record_from_cert(
    *,
    m: int,
    threshold: float,
    cert: GeneralizedIntervalCertResult,
    prior_k: int,
    prior_diameter: int,
    use_prime_window_scan: bool,
    max_windows: int = 2_000,
) -> H3H4Record:
    diam, method = _compute_diameter_bound(
        cert.k,
        use_prime_window_scan=use_prime_window_scan,
        max_windows=max_windows,
    )
    return H3H4Record(
        m=m,
        threshold=threshold,
        k=cert.k,
        A_str=cert.A_str,
        B_str=cert.B_str,
        beta_str=cert.beta_str,
        T_str=cert.T_str,
        theta_str=cert.theta_str,
        M_k_lower_bound=cert.M_k_lower_bound,
        certified_iv=cert.certified_above_threshold,
        diameter_upper_bound=diam,
        diameter_method=method,
        prior_k=prior_k,
        prior_diameter=prior_diameter,
        diameter_saved=prior_diameter - diam,
        n_subintervals=cert.n_subintervals,
        dps=cert.dps,
        M_k_lower_bound_str=cert.M_k_lower_bound_str,
        tail_hi=cert.tail_hi,
    )


def _search_and_certify_single(
    sieve: MultiPoleSeparableSieve,
    *,
    m: int,
    threshold: float,
    prior_k: int,
    prior_diameter: int,
    n_subintervals: int,
    dps: int,
    use_prime_window_scan: bool,
    max_windows: int = 2_000,
    iv_refinement_steps: int = 7,
) -> H3H4Record:
    """Search for the smallest k < prior_k certifiable above `threshold` in outward-rounded iv."""
    # Step 1: Fast float64 binary search to locate the approximate minimal k.
    lo = 2
    hi = prior_k
    while hi - lo > max(1, int(0.001 * hi)):
        mid = (lo + hi) // 2
        _, _, _, _, _, est = sieve.optimize_generalized_params(mid)
        if est > threshold + 1e-4:
            hi = mid
        else:
            lo = mid + 1

    def _certify_k(k_cand: int) -> GeneralizedIntervalCertResult:
        A, B, beta, T, theta, _ = _polish_generalized_params(sieve, k_cand)
        return certify_generalized_separable_iv(
            k=k_cand,
            A=_format_decimal_param(A, 10),
            B=_format_decimal_param(B, 10),
            beta=_format_decimal_param(beta, 10),
            T=_format_decimal_param(T, 10),
            theta=_format_decimal_param(theta, 10),
            threshold=threshold,
            n_subintervals=n_subintervals,
            dps=dps,
        )

    # Step 2: Establish a certified upper bracket in outward-rounded mpmath.iv.
    # Start slightly above the float64 threshold to account for O(1/N^2) interval slack.
    cert_lo = lo
    cert_hi = min(prior_k, int(hi * 1.04) + 1)
    best_cert = _certify_k(cert_hi)
    while not best_cert.certified_above_threshold and cert_hi < prior_k:
        cert_lo = cert_hi + 1
        cert_hi = min(prior_k, int(cert_hi * 1.05) + 1)
        best_cert = _certify_k(cert_hi)

    if not best_cert.certified_above_threshold:
        return _build_record_from_cert(
            m=m,
            threshold=threshold,
            cert=best_cert,
            prior_k=prior_k,
            prior_diameter=prior_diameter,
            use_prime_window_scan=use_prime_window_scan,
            max_windows=max_windows,
        )

    # Step 3: Rigorous outward-rounded binary search refinement.
    for _ in range(iv_refinement_steps):
        if cert_hi - cert_lo <= 1:
            break
        mid = (cert_lo + cert_hi) // 2
        cand = _certify_k(mid)
        if cand.certified_above_threshold:
            best_cert = cand
            cert_hi = mid
        else:
            cert_lo = mid + 1

    return _build_record_from_cert(
        m=m,
        threshold=threshold,
        cert=best_cert,
        prior_k=prior_k,
        prior_diameter=prior_diameter,
        use_prime_window_scan=use_prime_window_scan,
        max_windows=max_windows,
    )


def verify_certified_h3_h4(
    *,
    dps: int | None = None,
    prime_window_max_windows: int = 2_000,
) -> list[H3H4Record]:
    """Directly re-verify the hardcoded winning H_3 (m=4) and H_4 (m=5) parameters in mpmath.iv."""
    records: list[H3H4Record] = []
    for spec, use_scan in ((CERTIFIED_H3_SPEC, True), (CERTIFIED_H4_SPEC, False)):
        cert = certify_generalized_separable_iv(
            k=int(spec["k"]),
            A=str(spec["A_str"]),
            B=str(spec["B_str"]),
            beta=str(spec["beta_str"]),
            T=str(spec["T_str"]),
            theta=str(spec["theta_str"]),
            threshold=float(spec["threshold"]),
            n_subintervals=int(spec["n_subintervals"]),
            dps=int(dps if dps is not None else spec["dps"]),
        )
        records.append(
            _build_record_from_cert(
                m=int(spec["m"]),
                threshold=float(spec["threshold"]),
                cert=cert,
                prior_k=int(spec["prior_k"]),
                prior_diameter=int(spec["prior_diameter"]),
                use_prime_window_scan=use_scan,
                max_windows=prime_window_max_windows,
            )
        )
    return records


def render_h3_h4_markdown(records: Sequence[H3H4Record]) -> str:
    """Render a publication-grade GFM certificate report for H_3 (m=4) and H_4 (m=5)."""
    lines: list[str] = [
        "# Phase 8 Workstream 1: Certified $H_3$ and $H_4$ Multi-Prime Gap Records",
        "",
        "Outward-rounded interval-arithmetic (`mpmath.iv`) certification of $M_k(F) > 4(m-1)$",
        "under the Bombieri–Vinogradov theorem ($\\vartheta = 1/2$) using the generalized",
        "exponential-tilted separable sieve ansatz:",
        "",
        "$$g(t) = e^{-B t} (1 + A t)^{-\\beta}, \\qquad t \\in [0, T].$$",
        "",
        "## Summary of New Certified Records vs. Phase 6 Single-Pole Baselines",
        "",
        "| Bound | $m$ | Threshold $4(m-1)$ | Phase 6 $k$ | Phase 8 $k$ | $k$ Saved | Phase 6 $H_{m-1}$ | Phase 8 $H_{m-1}$ | Diameter Saved | `mpmath.iv` Lower Bound | Certified |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for rec in records:
        k_saved = rec.prior_k - rec.k
        k_pct = 100.0 * k_saved / rec.prior_k if rec.prior_k > 0 else 0.0
        d_pct = 100.0 * rec.diameter_saved / rec.prior_diameter if rec.prior_diameter > 0 else 0.0
        lb_str = rec.M_k_lower_bound_str or f"{rec.M_k_lower_bound:.12f}"
        cert_badge = "YES" if rec.certified_iv else "NO"
        lines.append(
            f"| $H_{{{rec.m - 1}}}$ | {rec.m} | {rec.threshold:.1f} "
            f"| {rec.prior_k:,} | **{rec.k:,}** | {k_saved:,} ({k_pct:.2f}%) "
            f"| {rec.prior_diameter:,} | **{rec.diameter_upper_bound:,}** "
            f"| **{rec.diameter_saved:,}** ({d_pct:.2f}%) "
            f"| `{lb_str}` | **{cert_badge}** |"
        )

    lines.extend(
        [
            "",
            "## Exact Certified Rational Parameters (`Fraction` Inputs to `mpmath.iv`)",
            "",
        ]
    )

    for rec in records:
        lb_str = rec.M_k_lower_bound_str or f"{rec.M_k_lower_bound:.14f}"
        lines.extend(
            [
                f"### $H_{{{rec.m - 1}}}$ ($m = {rec.m}$ primes in bounded intervals, $M_k(F) > {rec.threshold:.1f}$)",
                "",
                f"- **Certified tuple size:** $k = {rec.k:,}$ (down from Phase 6 $k = {rec.prior_k:,}$; saved **{rec.prior_k - rec.k:,}**)",
                f"- **Certified gap upper bound:** $H_{{{rec.m - 1}}} \\le {rec.diameter_upper_bound:,}$ (down from Phase 6 {rec.prior_diameter:,}; saved **{rec.diameter_saved:,}**)",
                f"- **Diameter method:** `{rec.diameter_method}`",
                f"- **Exact rational parameters:**",
                f"  - $A = \\texttt{{{rec.A_str}}}$",
                f"  - $B = \\texttt{{{rec.B_str}}}$",
                f"  - $\\beta = \\texttt{{{rec.beta_str}}}$",
                f"  - $T = \\texttt{{{rec.T_str}}}$",
                f"  - $\\theta = \\texttt{{{rec.theta_str}}}$",
                f"- **Interval certification settings:** `n_subintervals = {rec.n_subintervals}`, `dps = {rec.dps}` (outward-rounded `mpmath.iv`)",
                f"- **Provable lower bound:** $M_{{{rec.k:,}}}(F) \\ge \\texttt{{{lb_str}}} > {rec.threshold:.1f}$",
            ]
        )
        if rec.tail_hi:
            lines.append(f"- **Chernoff tail upper enclosure:** `tail_hi = {rec.tail_hi}`")
        lines.append("")

    lines.extend(
        [
            "## Reproducibility",
            "",
            "Re-verify both certificates directly in outward-rounded `mpmath.iv` (under 10 seconds):",
            "",
            "```bash",
            "uv run pytest tests/test_phase8_h3_h4.py -v",
            "```",
            "",
            "Regenerate this report from the certified winning parameters (or pass `--search` to re-run the full binary search):",
            "",
            "```bash",
            "uv run python -m hl1_harness.h3_h4_records",
            "uv run python -m hl1_harness.h3_h4_records --search",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def find_and_certify_h3_h4(
    *,
    output_path: str | Path | None = None,
    n_subintervals_h3: int = 8192,
    n_subintervals_h4: int = 16384,
    dps: int = 30,
    prime_window_max_windows: int = 2_000,
    iv_refinement_steps: int = 7,
) -> list[H3H4Record]:
    """Search for and provably certify new H_3 (m=4) and H_4 (m=5) records in mpmath.iv.

    Searches for the smallest k < 1,772,604 (m=4, M_k > 12.0) and k < 109,257,179 (m=5, M_k > 16.0)
    using `MultiPoleSeparableSieve` and `certify_generalized_separable_iv`, computes tight rigorous
    diameter upper bounds via `scan_prime_window_tuple` (m=4) and `rosser_schoenfeld_prime_window_bound`
    (m=5), and optionally writes the Markdown certificate report to `output_path`.
    """
    sieve = MultiPoleSeparableSieve()

    h3_rec = _search_and_certify_single(
        sieve,
        m=4,
        threshold=12.0,
        prior_k=int(PHASE6_H3_BASELINE["prior_k"]),
        prior_diameter=int(PHASE6_H3_BASELINE["prior_diameter"]),
        n_subintervals=n_subintervals_h3,
        dps=dps,
        use_prime_window_scan=True,
        max_windows=prime_window_max_windows,
        iv_refinement_steps=iv_refinement_steps,
    )

    h4_rec = _search_and_certify_single(
        sieve,
        m=5,
        threshold=16.0,
        prior_k=int(PHASE6_H4_BASELINE["prior_k"]),
        prior_diameter=int(PHASE6_H4_BASELINE["prior_diameter"]),
        n_subintervals=n_subintervals_h4,
        dps=dps,
        use_prime_window_scan=False,
        max_windows=prime_window_max_windows,
        iv_refinement_steps=iv_refinement_steps,
    )

    records = [h3_rec, h4_rec]
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_h3_h4_markdown(records), encoding="utf-8")
    return records


def _default_report_path() -> Path:
    return Path(__file__).resolve().parents[2] / "results" / "phase8" / "h3_h4_certificates.md"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Certify and report Phase 8 H_3 (m=4) and H_4 (m=5) multi-prime gap records."
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="Run the full float64 + outward-rounded mpmath.iv binary search from scratch.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_report_path(),
        help="Output Markdown certificate report path.",
    )
    args = parser.parse_args()

    if args.search:
        recs = find_and_certify_h3_h4(output_path=args.output)
    else:
        recs = verify_certified_h3_h4()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_h3_h4_markdown(recs), encoding="utf-8")

    for r in recs:
        print(
            f"m={r.m} (H_{r.m - 1}): k={r.k:,} (saved {r.prior_k - r.k:,}), "
            f"M_k >= {r.M_k_lower_bound_str} > {r.threshold}, "
            f"H_{r.m - 1} <= {r.diameter_upper_bound:,} (saved {r.diameter_saved:,}), "
            f"certified_iv={r.certified_iv}"
        )
