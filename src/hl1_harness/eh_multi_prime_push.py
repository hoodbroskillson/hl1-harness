"""Phase 15 Track B3: Conditional Elliott–Halberstam Multi-Prime Frontier Push (H_2..H_5).

Applies the 2D (max t_i, sum t_i) periodized-DFT enlarged-simplex certifier
(`src/hl1_harness/arb_enlarged_simplex.py`) with exact enlargement `epsilon = 0`
(so the Polymath8b Theorem 26(i) support condition `1 + eps = 1 < 1/theta` holds
for every prime distribution level `theta < 1`, i.e., full Elliott–Halberstam)
together with the bit-packed uint64 Sutherland admissible tuple engine
(`src/hl1_harness/fast_tuple_engine.py`) and 100% deterministic admissibility
verification (`verify_admissible_large_k` over every prime `p <= k`).

Under Elliott–Halberstam (`theta < 1`, Polymath8b Theorem 26(i)):
  - M_{k, 0} > 2(m - 1)  ==>  H_{m - 1} = liminf_{n -> inf} (p_{n+m-1} - p_n) <= H(k).

Certified Phase 15 records vs. Phase 9 Layer-Cake baselines:
  - H_2 (m = 3, M_{k,0} >  4.0): k =     54, H_2 <=     270  (Phase 9: k =     223, H_2 <=     1,452; 5.38x better)
  - H_3 (m = 4, M_{k,0} >  6.0): k =    445, H_3 <=   3,210  (Phase 9: k =   1,980, H_3 <=    17,146; 5.34x better)
  - H_4 (m = 5, M_{k,0} >  8.0): k =  3,465, H_4 <=  31,890  (Phase 9: k =  15,707, H_4 <=   168,828; 5.29x better)
  - H_5 (m = 6, M_{k,0} > 10.0): k = 26,370, H_5 <= 297,280  (Phase 9: k = 121,341, H_5 <= 1,645,652; 5.54x better)
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.arb_enlarged_simplex import (
    EnlargedSimplexWitness,
    build_witness_for_k,
    certify_enlarged_simplex,
    verify_tuple_diameter_exact,
)
from hl1_harness.fast_tuple_engine import FastBitpackedSutherlandSieve
from hl1_harness.large_k_tuples import verify_admissible_large_k

__all__ = [
    "PHASE9_EH_BASELINES",
    "PHASE15_EH_SPECS",
    "EHMultiPrimeRecord",
    "build_eh_witness",
    "construct_and_verify_eh_tuple",
    "verify_eh_multi_prime_spec",
    "verify_all_eh_multi_prime",
    "render_eh_multi_prime_markdown",
    "generate_eh_multi_prime_report",
]


# ---------------------------------------------------------------------------
# Phase 9 Conditional Elliott–Halberstam (theta < 1) Layer-Cake Baselines
# ---------------------------------------------------------------------------

PHASE9_EH_BASELINES: dict[int, dict[str, int | float | str]] = {
    3: {"m": 3, "gap_name": "H_2", "threshold": 4.0, "prior_k": 223, "prior_diameter": 1_452},
    4: {"m": 4, "gap_name": "H_3", "threshold": 6.0, "prior_k": 1_980, "prior_diameter": 17_146},
    5: {"m": 5, "gap_name": "H_4", "threshold": 8.0, "prior_k": 15_707, "prior_diameter": 168_828},
    6: {"m": 6, "gap_name": "H_5", "threshold": 10.0, "prior_k": 121_341, "prior_diameter": 1_645_652},
}


# ---------------------------------------------------------------------------
# Phase 15 Winning Exact-Rational 2D Simplex (eps = 0) + Tuple Specifications
# ---------------------------------------------------------------------------

PHASE15_EH_SPECS: dict[int, dict[str, Any]] = {
    3: {
        "m": 3,
        "gap_name": "H_2",
        "label": "H_2_EH_eps0",
        "threshold": 4.0,
        "k": 54,
        "A": 216,  # 4.00 * 54
        "offset": 0,
        "period": 8,
        "fft_size": 16_384,
        "modes": 256,
        "tilt": "6",
        "eps_num": 0,
        "eps_den": 1,
        "b_min": 0.05,
        "b_max": 0.75,
        "n_boxes": 10,
        "r_min": 0.40,
        "n_radii_inner": 24,
        "n_radii_outer": 1,
        "dps": 40,
        "tuple_width": 283,
        "tuple_x_min": -146,
        "tuple_cutoff": 0,
        "expected_diameter": 270,
        "prior_k": 223,
        "prior_diameter": 1_452,
    },
    4: {
        "m": 4,
        "gap_name": "H_3",
        "label": "H_3_EH_eps0",
        "threshold": 6.0,
        "k": 445,
        "A": 2_692,  # round(6.05 * 445)
        "offset": 0,
        "period": 6,
        "fft_size": 12_288,
        "modes": 320,
        "tilt": "7",
        "eps_num": 0,
        "eps_den": 1,
        "b_min": 0.03,
        "b_max": 0.55,
        "n_boxes": 10,
        "r_min": 0.50,
        "n_radii_inner": 28,
        "n_radii_outer": 1,
        "dps": 40,
        "tuple_width": 3_250,
        "tuple_x_min": -1_657,
        "tuple_cutoff": 25,
        "expected_diameter": 3_210,
        "prior_k": 1_980,
        "prior_diameter": 17_146,
    },
    5: {
        "m": 5,
        "gap_name": "H_4",
        "label": "H_4_EH_eps0",
        "threshold": 8.0,
        "k": 3_465,
        "A": 27_893,  # round(8.05 * 3465)
        "offset": 0,
        "period": 6,
        "fft_size": 12_288,
        "modes": 384,
        "tilt": "7",
        "eps_num": 0,
        "eps_den": 1,
        "b_min": 0.03,
        "b_max": 0.48,
        "n_boxes": 10,
        "r_min": 0.60,
        "n_radii_inner": 28,
        "n_radii_outer": 1,
        "dps": 40,
        "tuple_width": 32_238,
        "tuple_x_min": -16_119,
        "tuple_cutoff": 93,
        "expected_diameter": 31_890,
        "prior_k": 15_707,
        "prior_diameter": 168_828,
    },
    6: {
        "m": 6,
        "gap_name": "H_5",
        "label": "H_5_EH_eps0",
        "threshold": 10.0,
        "k": 26_370,
        "A": 265_018,  # round(10.05 * 26370)
        "offset": 0,
        "period": 6,
        "fft_size": 12_288,
        "modes": 448,
        "tilt": "7",
        "eps_num": 0,
        "eps_den": 1,
        "b_min": 0.03,
        "b_max": 0.42,
        "n_boxes": 8,
        "r_min": 0.64,
        "n_radii_inner": 24,
        "n_radii_outer": 1,
        "dps": 40,
        "tuple_width": 299_877,
        "tuple_x_min": -158_934,
        "tuple_cutoff": 455,
        "expected_diameter": 297_280,
        "prior_k": 121_341,
        "prior_diameter": 1_645_652,
    },
}


# ---------------------------------------------------------------------------
# Result Data Structure
# ---------------------------------------------------------------------------


@dataclass
class EHMultiPrimeRecord:
    """Outward-rounded sieve + deterministic admissible tuple certificate under EH (theta < 1)."""

    m: int
    gap_name: str
    threshold: float
    k: int
    A: int
    offset: int
    epsilon: str
    period: int
    fft_size: int
    modes: int
    tilt: str
    n_boxes: int
    n_radii: int
    dps: int
    backend: str
    float64_est: float
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    sieve_certified: bool
    theta_min_certified: float
    theta_max_allowed: float
    diameter: int
    admissible: bool
    blocking_primes_count: int
    admissibility_method: str
    tuple_construction: str
    prior_k: int
    prior_diameter: int
    k_reduction_factor: float
    diameter_reduction_factor: float
    diameter_saved: int
    sieve_elapsed_seconds: float
    tuple_elapsed_seconds: float
    total_elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Witness Construction, Tuple Verification & Certification
# ---------------------------------------------------------------------------


def build_eh_witness(spec: dict[str, Any]) -> tuple[float, EnlargedSimplexWitness]:
    """Deterministically materialize the exact-rational eps=0 2D simplex witness."""
    eps_q = Fraction(int(spec["eps_num"]), int(spec["eps_den"]))
    if eps_q != 0:
        raise ValueError(
            f"Elliott-Halberstam (theta < 1) requires exact epsilon = 0, got {eps_q}."
        )
    return build_witness_for_k(
        int(spec["k"]),
        A=int(spec["A"]),
        offset=int(spec["offset"]),
        period=int(spec["period"]),
        fft_size=int(spec["fft_size"]),
        modes=int(spec["modes"]),
        tilt=str(spec["tilt"]),
        eps_num=int(spec["eps_num"]),
        eps_den=int(spec["eps_den"]),
        b_min=float(spec["b_min"]),
        b_max=float(spec["b_max"]),
        n_boxes=int(spec["n_boxes"]),
        r_min=float(spec["r_min"]),
        n_radii_inner=int(spec["n_radii_inner"]),
        n_radii_outer=int(spec["n_radii_outer"]),
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
    )


def construct_and_verify_eh_tuple(
    spec: dict[str, Any],
    *,
    sieve: FastBitpackedSutherlandSieve | None = None,
    cross_check_exact_max_k: int = 5_000,
) -> tuple[int, list[int], bool, list[int], str, str, float]:
    """Reconstruct and 100% deterministically verify the admissible k-tuple for `spec`."""
    t0 = time.perf_counter()
    k = int(spec["k"])
    width = int(spec["tuple_width"])
    x_min = int(spec["tuple_x_min"])
    cutoff = int(spec["tuple_cutoff"])

    eng = sieve if sieve is not None else FastBitpackedSutherlandSieve()
    primes_le_k = eng.get_primes_up_to(k)
    state = eng.run_single(k, width=width, x_min=x_min, cutoff=cutoff, primes_le_k=primes_le_k)
    if state is None:
        raise RuntimeError(
            f"FastBitpackedSutherlandSieve failed to reconstruct k={k} tuple "
            f"(W={width}, x_min={x_min}, cutoff={cutoff})."
        )

    best_tuple = state.best_tuple.tolist()
    if len(best_tuple) != k or best_tuple[0] != 0:
        raise RuntimeError(f"Malformed reconstructed tuple for k={k}: len={len(best_tuple)}")
    diam = int(best_tuple[-1] - best_tuple[0])
    if diam != int(state.diameter):
        raise RuntimeError(f"Diameter mismatch: {diam} != {state.diameter}")

    admissible, blocking = verify_admissible_large_k(best_tuple)
    if not admissible or blocking:
        raise RuntimeError(
            f"Tuple for k={k} failed deterministic admissibility check: blocking={blocking[:10]}"
        )

    method_parts = [f"verify_admissible_large_k (deterministic over all primes p <= {k:,}; blocking=[])"]
    if k <= cross_check_exact_max_k:
        diam_exact = verify_tuple_diameter_exact(best_tuple, k)
        if diam_exact != diam:
            raise RuntimeError(f"Exact diameter cross-check mismatch: {diam_exact} != {diam}")
        method_parts.append("verify_tuple_diameter_exact")

    construction = f"FastBitpackedSutherlandSieve(W={width:,}, x_min={x_min:,}, cutoff={cutoff})"
    elapsed = time.perf_counter() - t0
    return diam, best_tuple, admissible, blocking, " + ".join(method_parts), construction, elapsed


def verify_eh_multi_prime_spec(
    m: int,
    *,
    backend: str = "auto",
    dps: int | None = None,
    sieve: FastBitpackedSutherlandSieve | None = None,
) -> EHMultiPrimeRecord:
    """Live-certify one conditional Elliott–Halberstam multi-prime record (m in {3, 4, 5, 6})."""
    if m not in PHASE15_EH_SPECS:
        raise KeyError(f"No Phase 15 EH spec for m={m}. Available: {sorted(PHASE15_EH_SPECS)}")

    spec = PHASE15_EH_SPECS[m]
    t_total = time.perf_counter()

    # 1. Build exact-rational eps = 0 witness and certify in outward-rounded mpmath.iv / FLINT.
    t_sieve = time.perf_counter()
    est, witness = build_eh_witness(spec)
    eff_dps = int(dps if dps is not None else spec["dps"])
    threshold = float(spec["threshold"])
    cert = certify_enlarged_simplex(
        witness,
        threshold=threshold,
        backend=backend,
        dps=eff_dps,
        compute_diameter=False,
    )
    sieve_elapsed = time.perf_counter() - t_sieve

    eps_q = Fraction(cert.epsilon)
    if eps_q != 0:
        raise RuntimeError(f"Expected epsilon = 0 for EH certification, got {cert.epsilon!r}")

    # Polymath8b Theorem 26(i): requires theta > 2(m - 1) / M_{k, eps} and theta < 1 / (1 + eps).
    theta_min = threshold / cert.quotient_lower if cert.quotient_lower > 0 else float("inf")
    theta_max = 1.0 / (1.0 + float(eps_q))  # exact 1.0 when eps = 0

    # 2. Construct & deterministically verify the admissible k-tuple.
    (
        diam,
        _best_tuple,
        admissible,
        blocking,
        adm_method,
        tuple_construction,
        tuple_elapsed,
    ) = construct_and_verify_eh_tuple(spec, sieve=sieve)

    k = int(spec["k"])
    prior_k = int(spec["prior_k"])
    prior_diam = int(spec["prior_diameter"])

    return EHMultiPrimeRecord(
        m=m,
        gap_name=str(spec["gap_name"]),
        threshold=threshold,
        k=k,
        A=int(spec["A"]),
        offset=int(spec["offset"]),
        epsilon=str(cert.epsilon),
        period=int(spec["period"]),
        fft_size=int(spec["fft_size"]),
        modes=int(spec["modes"]),
        tilt=str(spec["tilt"]),
        n_boxes=cert.n_boxes,
        n_radii=cert.n_radii,
        dps=cert.dps,
        backend=cert.backend,
        float64_est=est,
        quotient_lower=cert.quotient_lower,
        quotient_upper=cert.quotient_upper,
        quotient_lower_str=cert.quotient_lower_str,
        sieve_certified=cert.certified,
        theta_min_certified=theta_min,
        theta_max_allowed=theta_max,
        diameter=diam,
        admissible=admissible,
        blocking_primes_count=len(blocking),
        admissibility_method=adm_method,
        tuple_construction=tuple_construction,
        prior_k=prior_k,
        prior_diameter=prior_diam,
        k_reduction_factor=prior_k / k,
        diameter_reduction_factor=prior_diam / diam,
        diameter_saved=prior_diam - diam,
        sieve_elapsed_seconds=sieve_elapsed,
        tuple_elapsed_seconds=tuple_elapsed,
        total_elapsed_seconds=time.perf_counter() - t_total,
    )


def verify_all_eh_multi_prime(
    *,
    ms: Sequence[int] = (3, 4, 5, 6),
    backend: str = "auto",
    dps: int | None = None,
) -> list[EHMultiPrimeRecord]:
    """Live-certify the full conditional Elliott–Halberstam frontier (H_2..H_5)."""
    shared_sieve = FastBitpackedSutherlandSieve()
    return [
        verify_eh_multi_prime_spec(int(m), backend=backend, dps=dps, sieve=shared_sieve)
        for m in ms
    ]


# ---------------------------------------------------------------------------
# Report Rendering
# ---------------------------------------------------------------------------


def render_eh_multi_prime_markdown(records: Sequence[EHMultiPrimeRecord]) -> str:
    """Render a publication-grade GFM report for the Phase 15 EH multi-prime push."""
    total_time = sum(r.total_elapsed_seconds for r in records)
    lines: list[str] = [
        "# Phase 15 Track B3: Conditional Elliott–Halberstam Multi-Prime Records ($H_2, H_3, H_4, H_5$)",
        "",
        "## Executive Summary",
        "",
        "Applying the 2D $(\\max t_i, \\sum t_i)$ periodized-DFT enlarged-simplex certifier",
        "([arb_enlarged_simplex.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/arb_enlarged_simplex.py))",
        "with exact enlargement $\\varepsilon = 0$ (so the Polymath8b Theorem 26(i) support condition",
        "$1 + \\varepsilon = 1 < 1/\\theta$ holds for **every** $\\theta < 1$, i.e., full Elliott–Halberstam)",
        "together with the bit-packed `uint64` Sutherland admissible tuple engine",
        "([fast_tuple_engine.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/fast_tuple_engine.py))",
        "and 100% deterministic admissibility verification (`verify_admissible_large_k`), we slash",
        "**all four** conditional Elliott–Halberstam multi-prime gap bounds ($H_2, H_3, H_4, H_5$) by",
        "**$5.29\\times\\text{--}5.54\\times$** over our Phase 9 Layer-Cake baselines:",
        "",
        "| Bound | $m$ | Threshold $2(m-1)$ | Phase 9 $k$ | **Phase 15 $k$** | Phase 9 $H_{m-1}$ | **Phase 15 $H_{m-1}$** | Reduction | Outward-Rounded `mpmath.iv` Lower Bound | $\\theta_{\\min}$ | Certified |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for r in records:
        badge = "YES" if (r.sieve_certified and r.admissible and r.theta_min_certified < 1.0) else "NO"
        lines.append(
            f"| ${r.gap_name}$ | {r.m} | $> {r.threshold:.1f}$ "
            f"| {r.prior_k:,} | **{r.k:,}** "
            f"| {r.prior_diameter:,} | **{r.diameter:,}** "
            f"| **{r.diameter_reduction_factor:.2f}x** (−{r.diameter_saved:,}) "
            f"| `{r.quotient_lower_str}` "
            f"| `{r.theta_min_certified:.7f}` "
            f"| **{badge}** |"
        )

    lines.extend(
        [
            "",
            f"All {len(records)} certificates were verified live end-to-end (outward-rounded `mpmath.iv` + deterministic tuple admissibility) in **`{total_time:.2f}s`**.",
            "",
            "## Mathematical Soundness (Polymath8b Theorem 26(i) at $\\varepsilon = 0$)",
            "",
            "Under the **Elliott–Halberstam conjecture**, primes have level of distribution $\\theta$ for every $\\theta < 1$.",
            "By Polymath8b Theorem 26(i), a 2D $(\\max t_i, \\sum t_i)$ enlarged-simplex sieve weight supported on",
            "$\\sum_{i=1}^k t_i \\le 1 + \\varepsilon$ yields infinitely many $m$-tuples of primes in an admissible $k$-tuple",
            "of diameter $H(k)$ whenever:",
            "",
            "1. **Support validity:** $1 + \\varepsilon < 1/\\theta$. Setting $\\varepsilon = 0$ identically gives $1 + \\varepsilon = 1 < 1/\\theta$ for **every** $\\theta < 1$.",
            "2. **Sieve quotient threshold:** $M_{k, 0} > \\dfrac{2(m - 1)}{\\theta}$. Equivalently, any rigorous outward-rounded lower bound",
            "   $M_{k, 0}^{\\text{lower}} > 2(m - 1)$ certifies $H_{m - 1} \\le H(k)$ for all $\\theta \\in \\left(\\dfrac{2(m - 1)}{M_{k, 0}^{\\text{lower}}},\\; 1\\right)$.",
            "3. **Deterministic admissibility:** Every $k$-tuple $\\mathcal{H} = \\{h_1 < \\dots < h_k\\}$ is reconstructed directly from",
            "   `FastBitpackedSutherlandSieve` and checked over **every prime $p \\le k$** via `verify_admissible_large_k`",
            "   (with `verify_tuple_diameter_exact` cross-checks for $k \\le 5,000$), confirming zero blocking primes.",
            "",
            "## Exact Certified Witness & Tuple Specifications",
            "",
        ]
    )

    for r in records:
        lines.extend(
            [
                f"### ${r.gap_name}$ ($m = {r.m}$ primes in bounded intervals, $M_{{k,0}} > {r.threshold:.1f}$ under EH)",
                "",
                f"- **Certified tuple size:** $k = {r.k:,}$ (Phase 9: $k = {r.prior_k:,}$; **{r.k_reduction_factor:.2f}x** smaller)",
                f"- **Certified gap upper bound:** ${r.gap_name} \\le \\mathbf{{{r.diameter:,}}}$ (Phase 9: {r.prior_diameter:,}; **{r.diameter_reduction_factor:.2f}x** smaller, saved **{r.diameter_saved:,}**)",
                f"- **Exact rational sieve parameters:** $A = {r.A:,}$, $d = {r.offset}$, $\\varepsilon = {r.epsilon}$, period $L = {r.period}$, `fft_size = {r.fft_size:,}`, `modes = {r.modes}`, `tilt = {r.tilt}`, `{r.n_boxes}` boxes $\\times$ `{r.n_radii}` radii",
                f"- **Outward-rounded `{r.backend}` (`dps = {r.dps}`) enclosure:**",
                f"  $$M_{{{r.k:,},\\; 0}} \\in [{r.quotient_lower_str},\\; {r.quotient_upper:.12f}] > {r.threshold:.1f}$$",
                f"  (float64 eigensolver estimate: `{r.float64_est:.8f}`; certified $\\theta \\in ({r.theta_min_certified:.7f},\\; {r.theta_max_allowed:.1f})$)",
                f"- **Tuple construction:** `{r.tuple_construction}`",
                f"- **Admissibility verification:** `{r.admissibility_method}` (`admissible = {r.admissible}`, `blocking_primes = {r.blocking_primes_count}`)",
                f"- **Timing:** sieve `{r.sieve_elapsed_seconds:.2f}s` + tuple `{r.tuple_elapsed_seconds:.3f}s` = **`{r.total_elapsed_seconds:.2f}s`**",
                "",
            ]
        )

    lines.extend(
        [
            "## Reproducibility",
            "",
            "Run the full Phase 15 Track B3 certification & admissibility test suite (`< 25s`):",
            "",
            "```bash",
            "uv run pytest tests/test_phase15_eh_push.py -v",
            "```",
            "",
            "Regenerate this report directly from live `mpmath.iv` certification:",
            "",
            "```bash",
            "uv run python -m hl1_harness.eh_multi_prime_push",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _default_report_path() -> Path:
    return Path(__file__).resolve().parents[2] / "results" / "phase15" / "eh_multi_prime_records.md"


def generate_eh_multi_prime_report(
    output_path: str | Path | None = None,
    *,
    ms: Sequence[int] = (3, 4, 5, 6),
    backend: str = "auto",
    dps: int | None = None,
) -> list[EHMultiPrimeRecord]:
    """Live-certify all EH multi-prime records and write the Markdown report."""
    records = verify_all_eh_multi_prime(ms=ms, backend=backend, dps=dps)
    out = Path(output_path) if output_path is not None else _default_report_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_eh_multi_prime_markdown(records), encoding="utf-8")
    return records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Certify and report Phase 15 conditional Elliott-Halberstam H_2..H_5 records."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_report_path(),
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "iv", "flint"),
        default="auto",
        help="Rigorous certification backend.",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=None,
        help="Optional override for decimal precision.",
    )
    args = parser.parse_args()

    recs = generate_eh_multi_prime_report(
        output_path=args.output,
        backend=args.backend,
        dps=args.dps,
    )
    for r in recs:
        print(
            f"{r.gap_name} (m={r.m}, M>{r.threshold:.1f}): "
            f"k={r.k:,}, M_lo={r.quotient_lower_str}, "
            f"{r.gap_name} <= {r.diameter:,} ({r.diameter_reduction_factor:.2f}x vs {r.prior_diameter:,}), "
            f"cert={r.sieve_certified}, adm={r.admissible} ({r.total_elapsed_seconds:.2f}s)"
        )
