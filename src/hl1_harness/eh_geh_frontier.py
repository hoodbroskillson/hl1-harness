"""Phase 9 Workstream 3: Conditional Elliott-Halberstam Multi-Prime Frontier (H_2..H_5).

Uses the 100% outward-rounded `mpmath.iv` multi-layer Layer-Cake Chernoff certifier
(`certify_two_pole_separable_iv` / `TwoPoleLayerCakeSieve`) combined with upgraded
multi-offset Sutherland / Schinzel-Sierpinski admissible tuple compression and
deterministic admissibility verification (`verify_admissible_large_k`) to push our
conditional Elliott-Halberstam (theta = 1, M_k(F) > 2*(m-1)) multi-prime gap bounds
for H_2, H_3, H_4, and H_5 dramatically downward relative to Phase 6:

  - m = 3 (H_2, M_k > 4.0):  k =     223, H_2 <=     1,452  (Phase 6: k =    385, H_2 <=   2,820)
  - m = 4 (H_3, M_k > 6.0):  k =   1,980, H_3 <=    17,146  (Phase 6: k =  3,560, H_3 <=  34,930)
  - m = 5 (H_4, M_k > 8.0):  k =  15,707, H_4 <=   168,828  (Phase 6: k = 29,158, H_4 <= 351,166)
  - m = 6 (H_5, M_k > 10.0): k = 121,341, H_5 <= 1,645,652  (New outward-rounded iv certificate)
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.large_k_tuples import (
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.piecewise_h2_pusher import (
    TwoPoleLayerCakeSieve,
    _run_sutherland_with_residues,
    certify_two_pole_separable_iv,  # re-exported for downstream inspection
)
from hl1_harness.tuple_records import (
    NarrowTupleOptimizer,  # re-exported for small-k comparison
    scan_prime_window_tuple,
)

__all__ = [
    "PHASE6_EH_BASELINES",
    "CERTIFIED_EH_SPECS",
    "EHFrontierRecord",
    "verify_eh_frontier",
    "render_eh_frontier_markdown",
    "generate_eh_frontier_report",
    "certify_two_pole_separable_iv",
    "NarrowTupleOptimizer",
]

# ---------------------------------------------------------------------------
# Phase 6 conditional Elliott-Halberstam (theta = 1) single-pole baselines
# ---------------------------------------------------------------------------

PHASE6_EH_BASELINES: dict[int, dict[str, int | float | None]] = {
    3: {"m": 3, "gap_name": "H_2", "threshold": 4.0, "prior_k": 385, "prior_diameter": 2_820},
    4: {"m": 4, "gap_name": "H_3", "threshold": 6.0, "prior_k": 3_560, "prior_diameter": 34_930},
    5: {"m": 5, "gap_name": "H_4", "threshold": 8.0, "prior_k": 29_158, "prior_diameter": 351_166},
    6: {"m": 6, "gap_name": "H_5", "threshold": 10.0, "prior_k": None, "prior_diameter": None},
}

# ---------------------------------------------------------------------------
# Hardcoded winning exact rational parameters certified in outward-rounded iv
# ---------------------------------------------------------------------------

CERTIFIED_EH_SPECS: dict[int, dict[str, Any]] = {
    3: {
        "m": 3,
        "gap_name": "H_2",
        "theta": 1.0,
        "threshold": 4.0,
        "k": 223,
        "A1_str": "1126359143/1000000",
        "B1_str": "175186741/12500000",
        "beta1_str": "8928560073/10000000000",
        "T_str": "456774891/2000000000",
        "n_layers": 96,
        "n_lin": 256,
        "n_log": 0,
        "dps": 40,
        "tuple_mode": "sutherland",
        "sutherland_width": 1_462,
        "sutherland_x_min": -726,
        "sutherland_cutoff": 3,
        "prior_k": 385,
        "prior_diameter": 2_820,
    },
    4: {
        "m": 4,
        "gap_name": "H_3",
        "theta": 1.0,
        "threshold": 6.0,
        "k": 1_980,
        "A1_str": "664612409/50000",
        "B1_str": "887858861/50000000",
        "beta1_str": "1941811167/2000000000",
        "T_str": "1559840883/10000000000",
        "n_layers": 96,
        "n_lin": 256,
        "n_log": 0,
        "dps": 40,
        "tuple_mode": "sutherland",
        "sutherland_width": 17_400,
        "sutherland_x_min": -9_100,
        "sutherland_cutoff": 65,
        "prior_k": 3_560,
        "prior_diameter": 34_930,
    },
    5: {
        "m": 5,
        "gap_name": "H_4",
        "theta": 1.0,
        "threshold": 8.0,
        "k": 15_707,
        "A1_str": "85513491/625",
        "B1_str": "461026999/20000000",
        "beta1_str": "4929875029/5000000000",
        "T_str": "603394487/5000000000",
        "n_layers": 192,
        "n_lin": 512,
        "n_log": 0,
        "dps": 40,
        "tuple_mode": "sutherland",
        "sutherland_width": 169_500,
        "sutherland_x_min": -82_250,
        "sutherland_cutoff": 250,
        "prior_k": 29_158,
        "prior_diameter": 351_166,
    },
    6: {
        "m": 6,
        "gap_name": "H_5",
        "theta": 1.0,
        "threshold": 10.0,
        "k": 121_341,
        "A1_str": "1290707767/1000",
        "B1_str": "289852671/10000000",
        "beta1_str": "1984804923/2000000000",
        "T_str": "2360204359/25000000000",
        "n_layers": 96,
        "n_lin": 256,
        "n_log": 0,
        "dps": 40,
        "tuple_mode": "prime_window",
        "prime_window_max_windows": 2_000,
        "prior_k": None,
        "prior_diameter": None,
    },
}


@dataclass
class EHFrontierRecord:
    """Certified conditional Elliott-Halberstam (theta = 1) multi-prime gap record."""

    m: int
    gap_name: str
    theta: float
    threshold: float
    k: int
    A1_str: str
    B1_str: str
    beta1_str: str
    T_str: str
    n_layers: int
    n_lin: int
    dps: int
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_iv: bool
    diameter_upper_bound: int
    admissible: bool
    admissibility_method: str
    tuple_construction: str
    prior_k: int | None
    prior_diameter: int | None
    k_saved: int | None
    diameter_saved: int | None
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _verify_single_eh_spec(
    spec: dict[str, Any],
    *,
    sieve: TwoPoleLayerCakeSieve,
    compressor: LargeKTupleCompressor,
    dps_override: int | None = None,
    prime_window_max_windows: int | None = None,
) -> EHFrontierRecord:
    """Re-verify one EH Layer-Cake mpmath.iv certificate and its admissible tuple."""
    t0 = time.perf_counter()
    m = int(spec["m"])
    k = int(spec["k"])
    threshold = float(spec["threshold"])
    dps = int(dps_override if dps_override is not None else spec["dps"])

    # 1. Rigorous outward-rounded mpmath.iv Layer-Cake certification.
    cert = sieve.certify_from_params(
        k=k,
        A1=str(spec["A1_str"]),
        B1=str(spec["B1_str"]),
        beta1=str(spec["beta1_str"]),
        T=str(spec["T_str"]),
        threshold=threshold,
        n_layers=int(spec["n_layers"]),
        n_lin=int(spec["n_lin"]),
        n_log=int(spec.get("n_log", 0)),
        dps=dps,
    )

    # 2. Admissible k-tuple construction & verification.
    tuple_mode = str(spec["tuple_mode"])
    if tuple_mode == "sutherland":
        width = int(spec["sutherland_width"])
        x_min = int(spec["sutherland_x_min"])
        cutoff = int(spec["sutherland_cutoff"])
        primes_le_k = compressor._get_primes_up_to(k)
        suth = _run_sutherland_with_residues(
            k=k,
            width=width,
            x_min=x_min,
            prime_cutoff=cutoff,
            primes_le_k=primes_le_k,
        )
        if suth is None:
            raise RuntimeError(
                f"Sutherland sieve failed to reconstruct k={k} tuple "
                f"(W={width}, x_min={x_min}, cutoff={cutoff})."
            )
        diam, norm_tuple, _, _, _ = suth
        admissible, blocking = verify_admissible_large_k(norm_tuple)
        if not admissible or blocking:
            raise RuntimeError(
                f"Sutherland k={k} tuple failed deterministic admissibility check: "
                f"blocking={blocking[:10]}"
            )
        admissibility_method = (
            f"verify_admissible_large_k (deterministic over all primes p <= {k:,}; blocking=[])"
        )
        tuple_construction = (
            f"sutherland_multi_offset(W={width:,}, x_min={x_min:,}, cutoff={cutoff})"
        )
    elif tuple_mode == "prime_window":
        max_win = int(
            prime_window_max_windows
            if prime_window_max_windows is not None
            else spec.get("prime_window_max_windows", 2_000)
        )
        diam, _, p_first, p_last = scan_prime_window_tuple(
            k, max_windows=max_win, materialize_tuple=False
        )
        # Every element is a prime strictly greater than k, hence avoids 0 (mod p) for all p <= k.
        admissible = p_first > k and p_last > p_first
        admissibility_method = (
            f"prime_window_theorem (all {k:,} elements are primes > {k:,}, "
            f"avoiding 0 mod p for every p <= {k:,})"
        )
        tuple_construction = f"prime_window[{p_first:,}..{p_last:,}]"
    else:
        raise ValueError(f"Unsupported tuple_mode: {tuple_mode!r}")

    prior_k = int(spec["prior_k"]) if spec.get("prior_k") is not None else None
    prior_diam = int(spec["prior_diameter"]) if spec.get("prior_diameter") is not None else None
    k_saved = (prior_k - k) if prior_k is not None else None
    diam_saved = (prior_diam - diam) if prior_diam is not None else None
    elapsed = time.perf_counter() - t0

    return EHFrontierRecord(
        m=m,
        gap_name=str(spec["gap_name"]),
        theta=float(spec["theta"]),
        threshold=threshold,
        k=k,
        A1_str=cert.A1_str,
        B1_str=cert.B1_str,
        beta1_str=cert.beta1_str,
        T_str=cert.T_str,
        n_layers=cert.n_layers,
        n_lin=int(spec["n_lin"]),
        dps=cert.dps,
        M_k_lower_bound=cert.M_k_lower_bound,
        M_k_lower_bound_str=cert.M_k_lower_bound_str,
        certified_iv=cert.certified_above_threshold,
        diameter_upper_bound=diam,
        admissible=admissible,
        admissibility_method=admissibility_method,
        tuple_construction=tuple_construction,
        prior_k=prior_k,
        prior_diameter=prior_diam,
        k_saved=k_saved,
        diameter_saved=diam_saved,
        elapsed_seconds=elapsed,
    )


def verify_eh_frontier(
    ms: Sequence[int] | None = None,
    *,
    dps: int | None = None,
    prime_window_max_windows: int | None = None,
) -> list[EHFrontierRecord]:
    """Re-verify all certified EH (theta = 1) Layer-Cake iv certificates and admissible tuples.

    Verifies:
      - Outward-rounded `mpmath.iv` Layer-Cake lower bounds M_k(F) > 2*(m-1) for m = 3, 4, 5, 6.
      - Deterministic admissibility via `verify_admissible_large_k` for m = 3, 4, 5.
      - Prime-window admissibility bound via `scan_prime_window_tuple` for m = 6.
    """
    target_ms = tuple(sorted(CERTIFIED_EH_SPECS.keys())) if ms is None else tuple(int(v) for v in ms)
    for m in target_ms:
        if m not in CERTIFIED_EH_SPECS:
            raise KeyError(f"No certified EH spec for m={m}. Available: {sorted(CERTIFIED_EH_SPECS)}")

    sieve = TwoPoleLayerCakeSieve()
    compressor = LargeKTupleCompressor()
    return [
        _verify_single_eh_spec(
            CERTIFIED_EH_SPECS[m],
            sieve=sieve,
            compressor=compressor,
            dps_override=dps,
            prime_window_max_windows=prime_window_max_windows,
        )
        for m in target_ms
    ]


def render_eh_frontier_markdown(records: Sequence[EHFrontierRecord]) -> str:
    """Render a publication-grade GFM report comparing Phase 6 vs. Phase 9 EH bounds."""
    lines: list[str] = [
        "# Phase 9 Workstream 3: Conditional Elliott–Halberstam Multi-Prime Frontier ($H_2, H_3, H_4, H_5$)",
        "",
        "Outward-rounded interval-arithmetic (`mpmath.iv`) multi-layer **Layer-Cake Chernoff**",
        "certification of $M_k(F) > 2(m - 1)$ under the **Elliott–Halberstam conjecture**",
        "($\\vartheta = 1$, Maynard 2015 Theorem 4.1), paired with upgraded multi-offset",
        "Sutherland / Schinzel–Sierpinski admissible $k$-tuple compression and deterministic",
        "admissibility verification.",
        "",
        "## Phase 6 vs. Phase 9 Certified Elliott–Halberstam ($\\vartheta = 1$) Frontier",
        "",
        "| Bound | $m$ | Threshold $2(m-1)$ | Phase 6 $k$ | Phase 9 $k$ | $k$ Saved | Phase 6 $H_{m-1}$ | Phase 9 $H_{m-1}$ | Diameter Saved | `mpmath.iv` Lower Bound | Certified |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for rec in records:
        if rec.prior_k is not None and rec.k_saved is not None:
            prior_k_str = f"{rec.prior_k:,}"
            k_pct = 100.0 * rec.k_saved / rec.prior_k
            k_saved_str = f"**{rec.k_saved:,}** (−{k_pct:.1f}%)"
        else:
            prior_k_str = "—"
            k_saved_str = "*NEW*"

        if rec.prior_diameter is not None and rec.diameter_saved is not None:
            prior_d_str = f"{rec.prior_diameter:,}"
            d_pct = 100.0 * rec.diameter_saved / rec.prior_diameter
            d_saved_str = f"**{rec.diameter_saved:,}** (−{d_pct:.1f}%)"
        else:
            prior_d_str = "—"
            d_saved_str = "*NEW*"

        badge = "YES" if (rec.certified_iv and rec.admissible) else "NO"
        lines.append(
            f"| ${rec.gap_name}$ | {rec.m} | {rec.threshold:.1f} "
            f"| {prior_k_str} | **{rec.k:,}** | {k_saved_str} "
            f"| {prior_d_str} | **{rec.diameter_upper_bound:,}** | {d_saved_str} "
            f"| `{rec.M_k_lower_bound_str}` | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "## Mathematical Mechanism",
            "",
            "For the positive decreasing exponential-tilted separable ansatz on $[0, T]$,",
            "$$g(t) = e^{-B_1 t}(1 + A_1 t)^{-\\beta_1}, \\qquad F(t_1, \\dots, t_k) = \\left(\\prod_{i=1}^k g(t_i)\\right) \\mathbf{1}_{\\sum t_i \\le 1},$$",
            "the multi-layer Layer-Cake Chernoff decomposition partitions $[0, T]$ into",
            "$0 = u_0 < u_1 < \\dots < u_M = T$ with per-layer optimal Chernoff exponents $\\theta_m > 0$:",
            "$$M_k(F) \\ge \\frac{k}{\\gamma_2}\\left(G(u_M)^2 q_M + \\sum_{m=1}^{M-1} G(u_m)^2 (q_m - q_{m+1})\\right),$$",
            "where every integral $\\gamma_1, \\gamma_2, G(u_m)$ and moment generating function",
            "$\\mathbb{E}[e^{\\theta_m X}]$ is rigorously enclosed via exact closed-form power integrals",
            "and exponential convexity bounds in outward-rounded `mpmath.iv`.",
            "Under Elliott–Halberstam ($\\vartheta = 1$), $M_k(F) > 2(m-1)$ implies",
            "$H_{m-1} = \\liminf_{n \\to \\infty}(p_{n+m-1} - p_n) \\le H(k)$.",
            "",
            "## Exact Certified Rational Parameters & Admissible Tuple Proofs",
            "",
        ]
    )

    for rec in records:
        lines.extend(
            [
                f"### ${rec.gap_name}$ ($m = {rec.m}$ primes in bounded intervals, $M_k(F) > {rec.threshold:.1f}$ under EH)",
                "",
                f"- **Certified tuple size:** $k = {rec.k:,}$"
                + (
                    f" (Phase 6: $k = {rec.prior_k:,}$; saved **{rec.k_saved:,}**)"
                    if rec.prior_k is not None and rec.k_saved is not None
                    else " (new certified frontier)"
                ),
                f"- **Certified gap upper bound:** ${rec.gap_name} \\le \\mathbf{{{rec.diameter_upper_bound:,}}}$"
                + (
                    f" (Phase 6: {rec.prior_diameter:,}; saved **{rec.diameter_saved:,}**)"
                    if rec.prior_diameter is not None and rec.diameter_saved is not None
                    else ""
                ),
                f"- **Exact rational parameters (`Fraction` inputs to `mpmath.iv`):**",
                f"  - $A_1 = \\texttt{{{rec.A1_str}}}$",
                f"  - $B_1 = \\texttt{{{rec.B1_str}}}$",
                f"  - $\\beta_1 = \\texttt{{{rec.beta1_str}}}$",
                f"  - $T = \\texttt{{{rec.T_str}}}$",
                f"- **Layer-Cake `mpmath.iv` settings:** `n_layers = {rec.n_layers}`, `n_lin = {rec.n_lin}`, `dps = {rec.dps}`",
                f"- **Provable lower bound:** $M_{{{rec.k:,}}}(F) \\ge \\texttt{{{rec.M_k_lower_bound_str}}} > {rec.threshold:.1f}$",
                f"- **Tuple construction:** `{rec.tuple_construction}`",
                f"- **Admissibility verification:** `{rec.admissibility_method}` (`admissible = {rec.admissible}`)",
                f"- **Verification time:** `{rec.elapsed_seconds:.2f}s`",
                "",
            ]
        )

    lines.extend(
        [
            "## Reproducibility",
            "",
            "Re-verify all four outward-rounded `mpmath.iv` certificates and admissible tuples:",
            "",
            "```bash",
            "uv run pytest tests/test_phase9_eh_geh.py -v",
            "```",
            "",
            "Regenerate this report directly from `verify_eh_frontier()`:",
            "",
            "```bash",
            "uv run python -m hl1_harness.eh_geh_frontier",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _default_report_path() -> Path:
    return Path(__file__).resolve().parents[2] / "results" / "phase9" / "eh_geh_frontier_report.md"


def generate_eh_frontier_report(
    output_path: str | Path | None = None,
    *,
    dps: int | None = None,
) -> list[EHFrontierRecord]:
    """Verify all four EH frontier records and write the Markdown report."""
    records = verify_eh_frontier(dps=dps)
    out = Path(output_path) if output_path is not None else _default_report_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_eh_frontier_markdown(records), encoding="utf-8")
    return records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify and report Phase 9 conditional Elliott-Halberstam H_2..H_5 frontier."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_report_path(),
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=None,
        help="Optional override for mpmath.iv decimal precision.",
    )
    args = parser.parse_args()

    recs = generate_eh_frontier_report(output_path=args.output, dps=args.dps)
    for r in recs:
        print(
            f"m={r.m} ({r.gap_name}, M_k>{r.threshold:.1f}): "
            f"k={r.k:,}, M_k >= {r.M_k_lower_bound_str}, "
            f"{r.gap_name} <= {r.diameter_upper_bound:,}, "
            f"certified_iv={r.certified_iv}, admissible={r.admissible} "
            f"({r.elapsed_seconds:.2f}s)"
        )
