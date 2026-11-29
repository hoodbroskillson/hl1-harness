"""Phase 13 Workstream 3 ("KAIOKEN x200"): Classical-BV H_2 < 30,634 & Conditional H_2 < 10,000 Record Pusher.

Combines the 2D (max t_i, sum t_i) epsilon-enlarged simplex certifier
(`src/hl1_harness/arb_enlarged_simplex.py`) and the bit-packed uint64 Sutherland/tabu
admissible tuple engine (`src/hl1_harness/fast_tuple_engine.py`) across two campaigns:

  1. Campaign A — Classical Bombieri-Vinogradov (theta < 1/2, threshold M_{k,eps} > 8):
     - Breaks the k = 3,409 / H_2 <= 30,634 classical-BV benchmark down to
       **k = 3,408, H_2 <= 30,628** (-6 diameter reduction) by optimizing the coupled
       (offset, A/k) ridge (offset = 6, A = 27,741 = round(8.14 * 3408)), tightening
       the 2D box/radial support, eliminating periodic wraparound (L = 10, tilt = 6),
       and taking the deterministically verified narrowest contiguous 3,408-subtuple
       of `results/classical-bv-30634/tuple-3409.txt`.
     - Full 100% outward-rounded `mpmath.iv` (dps = 40, h = 1/65536, modes = 896)
       certification yields:
           M_{3408, 9/2048} >= 8.00000874643128235 > 8.

  2. Campaign B — Crossing H_2 < 10,000 & H_2 < 1,000 (under EH):
     - B1 (Elliott-Halberstam, theta < 1, eps = 0, threshold > 4):
       Certifies **k = 54, H_2 <= 276** (5.26x below Phase 9's H_2 <= 1,452 under EH)
       with M_{54, 0} >= 4.0097266 > 4 in 100% outward-rounded `mpmath.iv`.
     - B2 (H_2 < 10,000, minimum certified level of distribution theta < 0.60):
       Constructs and deterministically verifies an admissible **k = 1,223** tuple of
       diameter **9,996 < 10,000** via `FastBitpackedSutherlandSieve` +
       `IncrementalTabuPolisher`, and certifies M_{1223, 3/512} >= 6.9998077 in
       100% outward-rounded `mpmath.iv`, proving **H_2 <= 9,996** for every prime
       distribution level theta in (0.5714443, 0.99417) (strictly < 0.5715 < 0.60).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hl1_harness.arb_enlarged_simplex import (
    EnlargedSimplexCertResult,
    EnlargedSimplexWitness,
    build_witness_for_k,
    certify_enlarged_simplex,
    evaluate_boxes_s_float64,
    verify_tuple_diameter_exact,
)
from hl1_harness.fast_tuple_engine import (
    FastBitpackedSutherlandSieve,
    FastTupleResult,
    IncrementalTabuPolisher,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k


# ---------------------------------------------------------------------------
# Discovered Phase 13 KAIOKEN x200 Witness Specifications
# ---------------------------------------------------------------------------

DEFAULT_BV_3409_TUPLE_PATH = Path("results/classical-bv-30634/tuple-3409.txt")

CAMPAIGN_A_BV_30628_SPEC: dict[str, Any] = {
    "label": "H_2_BV_30628",
    "regime": "Classical Bombieri-Vinogradov (theta < 1/2)",
    "m": 3,
    "threshold": 8.0,
    "k": 3408,
    "A": 27741,  # round(8.14 * 3408)
    "offset": 6,
    "period": 10,
    "inv_h": 65536,  # fft_size = period * inv_h = 655,360
    "modes": 896,
    "tilt": "6",
    "eps_num": 9,
    "eps_den": 2048,
    "snap_den": 4096,
    "b_min": 0.04,
    "b_max": 0.50,
    "n_boxes": 28,
    "r_min": 0.64,
    "r_mid": 0.96,
    "n_r1": 95,
    "n_r2": 26,
    "n_r3": 18,
    "dps": 40,
    "diameter": 30628,
    "baseline_k": 3409,
    "baseline_diameter": 30634,
    "verified_full_quotient_lower": 8.000008746431282,
    "verified_full_quotient_lower_str": "8.00000874643128235",
}

CAMPAIGN_B1_EH_276_SPEC: dict[str, Any] = {
    "label": "H_2_EH_276",
    "regime": "Elliott-Halberstam (theta < 1, eps = 0)",
    "m": 3,
    "threshold": 4.0,
    "k": 54,
    "A": 216,  # 4.0 * 54
    "offset": 0,
    "period": 8,
    "fft_size": 16384,
    "modes": 256,
    "tilt": "6",
    "eps_num": 0,
    "eps_den": 1,
    "b_min": 0.05,
    "b_max": 0.75,
    "n_boxes": 12,
    "r_min": 0.40,
    "n_radii_inner": 32,
    "n_radii_outer": 1,
    "dps": 40,
    "diameter": 276,
    "baseline_diameter": 1452,
}

CAMPAIGN_B2_LT10K_SPEC: dict[str, Any] = {
    "label": "H_2_LT10K_9996",
    "regime": "Conditional H_2 < 10,000 (minimum theta < 0.60)",
    "m": 3,
    "threshold": 6.999,  # implies theta_certified = 4 / M_lo < 0.5715 < 0.60
    "k": 1223,
    "A": 8744,  # round(7.15 * 1223)
    "offset": 3,
    "period": 8,
    "fft_size": 32768,
    "modes": 512,
    "tilt": "6",
    "eps_num": 3,
    "eps_den": 512,
    "b_min": 0.03,
    "b_max": 0.52,
    "n_boxes": 18,
    "r_min": 0.60,
    "n_radii_inner": 48,
    "n_radii_outer": 10,
    "dps": 40,
    "diameter": 9996,
    "theta_target": 0.60,
}


# ---------------------------------------------------------------------------
# Result Data Structure
# ---------------------------------------------------------------------------


@dataclass
class KaiokenRecordResult:
    """Combined sieve-quotient + admissible-tuple certification outcome."""

    campaign: str
    label: str
    regime: str
    k: int
    diameter: int
    admissible: bool
    tuple_method: str
    float64_est: float
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    threshold: float
    sieve_certified: bool
    epsilon: str
    theta_min_certified: float
    theta_max_allowed: float
    backend: str
    dps: int
    cert_elapsed_seconds: float
    n_boxes: int
    n_radii: int
    modes: int
    fft_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Deterministic Admissible Tuple Helpers
# ---------------------------------------------------------------------------


def extract_narrowest_subtuple(
    source_tuple: Sequence[int],
    k: int,
) -> tuple[list[int], int, int]:
    """Extract the narrowest contiguous k-subtuple from a sorted admissible tuple.

    Any subset of an admissible tuple is automatically admissible; this function
    nonetheless deterministically verifies admissibility via BOTH
    `verify_admissible_large_k` and `verify_tuple_diameter_exact`.

    Returns `(normalized_subtuple, diameter, start_index)`.
    """
    arr = np.asarray(source_tuple, dtype=np.int64)
    if arr.ndim != 1 or arr.size < k or k < 2:
        raise ValueError(f"Cannot extract k={k} subtuple from array of size {arr.size}")
    if not bool(np.all(np.diff(arr) > 0)):
        raise ValueError("Source tuple must be strictly increasing")

    diffs = arr[k - 1 :] - arr[: arr.size - k + 1]
    best_idx = int(np.argmin(diffs))
    sub = arr[best_idx : best_idx + k]
    normalized = (sub - sub[0]).tolist()
    diam_exact = verify_tuple_diameter_exact(normalized, k)
    admissible, blocking = verify_admissible_large_k(normalized)
    if not admissible or blocking:
        raise ValueError(f"Extracted subtuple failed admissibility check: blocking={blocking}")
    return normalized, diam_exact, best_idx


def load_classical_bv_subtuple(
    k: int,
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> tuple[list[int], int, int]:
    """Load `tuple-3409.txt` and extract its deterministically verified narrowest k-subtuple."""
    path = Path(tuple_path)
    raw = [int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return extract_narrowest_subtuple(raw, k)


def find_fast_admissible_tuple(
    k: int,
    *,
    extra_shifts: Sequence[float] = (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04),
    max_steps: int = 150,
    n_boundary_primes: int = 40,
    seed: int = 42,
) -> FastTupleResult:
    """Generate and deterministically verify a narrow admissible k-tuple via the Phase 11 fast engine."""
    sieve = FastBitpackedSutherlandSieve()
    state, n_cfg = sieve.sweep_batch(k, extra_shifts=extra_shifts)
    polisher = IncrementalTabuPolisher(state, sieve.get_primes_up_to(k), seed=seed)
    res = polisher.polish(
        max_steps=max_steps,
        n_boundary_primes=n_boundary_primes,
        configs_swept=n_cfg,
    )
    if not res.admissible:
        raise RuntimeError(f"Fast tuple engine returned non-admissible tuple for k={k}")
    diam_exact = verify_tuple_diameter_exact(res.best_tuple, k)
    if diam_exact != res.diameter:
        raise RuntimeError(f"Diameter mismatch: {diam_exact} != {res.diameter}")
    return res


# ---------------------------------------------------------------------------
# Witness Builders (Exact Rational Grid-Aligned)
# ---------------------------------------------------------------------------


def build_campaign_a_witness(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    spec: dict[str, Any] = CAMPAIGN_A_BV_30628_SPEC,
) -> tuple[float, EnlargedSimplexWitness]:
    """Construct the exact rational 2D enlarged-simplex witness for Campaign A (k = 3,408).

    Cutoffs are snapped to `1 / snap_den` (`1 / 4096`) so both the float64 eigensolver
    (`period = 16, fft_size = 65536`) and the outward-rounded certifier (`period = 10,
    fft_size = 10 * inv_h` with `inv_h` a multiple of `4096`) are 100% grid-aligned.
    """
    k = int(spec["k"])
    A = int(spec["A"])
    offset = int(spec["offset"])
    period = int(spec["period"])
    eff_inv_h = int(inv_h if inv_h is not None else spec["inv_h"])
    eff_modes = int(modes if modes is not None else spec["modes"])
    snap_den = int(spec["snap_den"])
    if eff_inv_h % snap_den != 0:
        raise ValueError(f"inv_h={eff_inv_h} must be a multiple of snap_den={snap_den}")

    hq_snap = Fraction(1, snap_den)
    eps_q = Fraction(int(spec["eps_num"]), int(spec["eps_den"]))
    if (eps_q / hq_snap).denominator != 1:
        raise ValueError(f"epsilon={eps_q} is not aligned to 1/{snap_den}")
    eps_f = float(eps_q)

    def _snap(vals: np.ndarray) -> list[Fraction]:
        snapped = sorted({Fraction(int(round(float(v) / float(hq_snap))), 1) * hq_snap for v in vals})
        return [x for x in snapped if x > 0]

    boxes_q = _snap(np.geomspace(float(spec["b_min"]), float(spec["b_max"]), int(spec["n_boxes"])))
    r_raw = np.r_[
        np.linspace(float(spec["r_min"]), float(spec["r_mid"]), int(spec["n_r1"])),
        np.linspace(float(spec["r_mid"]) + 0.002, 1.0 - eps_f, int(spec["n_r2"])),
        np.linspace(1.0 - eps_f, 1.0 + eps_f, int(spec["n_r3"])),
    ]
    radii_q = [x for x in _snap(r_raw) if x <= 1 + eps_q]

    est, heights_f = evaluate_boxes_s_float64(
        k,
        float(A),
        [float(b) for b in boxes_q],
        eps_f,
        [float(r) for r in radii_q],
        offset=float(offset),
        period=16.0,
        fft_size=16 * snap_den,
        modes=1024,
        active_tol=1e-7,
    )
    heights_int = np.rint(heights_f * 1_000_000).astype(int).tolist()
    witness = EnlargedSimplexWitness(
        k=k,
        A=A,
        offset=offset,
        period=period,
        fft_size=period * eff_inv_h,
        modes=eff_modes,
        tilt=str(spec["tilt"]),
        epsilon=str(eps_q),
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=heights_int,
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
        diameter=int(spec["diameter"]),
    )
    return est, witness


def build_campaign_b1_eh_witness(
    spec: dict[str, Any] = CAMPAIGN_B1_EH_276_SPEC,
) -> tuple[float, EnlargedSimplexWitness]:
    """Construct the exact rational witness for Campaign B1 (EH, k = 54, eps = 0, H_2 <= 276)."""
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


def build_campaign_b2_lt10k_witness(
    spec: dict[str, Any] = CAMPAIGN_B2_LT10K_SPEC,
) -> tuple[float, EnlargedSimplexWitness]:
    """Construct the exact rational witness for Campaign B2 (H_2 <= 9,996 < 10,000, k = 1,223)."""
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


# ---------------------------------------------------------------------------
# End-to-End Rigorous Campaign Certifiers
# ---------------------------------------------------------------------------


def _package_result(
    *,
    campaign: str,
    regime: str,
    diameter: int,
    admissible: bool,
    tuple_method: str,
    float64_est: float,
    cert: EnlargedSimplexCertResult,
) -> KaiokenRecordResult:
    eps_f = float(Fraction(cert.epsilon))
    theta_min = (4.0 / cert.quotient_lower) if cert.quotient_lower > 0 else math.inf
    theta_max = 1.0 / (1.0 + eps_f)
    return KaiokenRecordResult(
        campaign=campaign,
        label=cert.label,
        regime=regime,
        k=cert.k,
        diameter=diameter,
        admissible=admissible,
        tuple_method=tuple_method,
        float64_est=float64_est,
        quotient_lower=cert.quotient_lower,
        quotient_upper=cert.quotient_upper,
        quotient_lower_str=cert.quotient_lower_str,
        threshold=cert.threshold,
        sieve_certified=cert.certified,
        epsilon=cert.epsilon,
        theta_min_certified=theta_min,
        theta_max_allowed=theta_max,
        backend=cert.backend,
        dps=cert.dps,
        cert_elapsed_seconds=cert.elapsed_seconds,
        n_boxes=cert.n_boxes,
        n_radii=cert.n_radii,
        modes=cert.modes,
        fft_size=cert.fft_size,
    )


def certify_campaign_a_bv_30628(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    dps: int | None = None,
    backend: str = "auto",
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> KaiokenRecordResult:
    """Certify Campaign A: Classical-BV H_2 <= 30,628 < 30,634 at k = 3,408."""
    spec = CAMPAIGN_A_BV_30628_SPEC
    k = int(spec["k"])
    _, diam, start_idx = load_classical_bv_subtuple(k, tuple_path=tuple_path)
    est, witness = build_campaign_a_witness(inv_h=inv_h, modes=modes, spec=spec)
    witness.diameter = diam
    eff_dps = int(dps if dps is not None else spec["dps"])
    cert = certify_enlarged_simplex(
        witness,
        threshold=float(spec["threshold"]),
        backend=backend,
        dps=eff_dps,
        compute_diameter=False,
    )
    return _package_result(
        campaign="Campaign A (Classical BV)",
        regime=str(spec["regime"]),
        diameter=diam,
        admissible=True,
        tuple_method=f"contiguous_subtuple(tuple-3409.txt[{start_idx}:{start_idx + k}])",
        float64_est=est,
        cert=cert,
    )


def certify_campaign_b1_eh_276(
    *,
    dps: int | None = None,
    backend: str = "auto",
) -> KaiokenRecordResult:
    """Certify Campaign B1: Elliott-Halberstam H_2 <= 276 < 1,000 at k = 54, eps = 0."""
    spec = CAMPAIGN_B1_EH_276_SPEC
    k = int(spec["k"])
    tup = find_fast_admissible_tuple(k, max_steps=80, n_boundary_primes=20, seed=42)
    est, witness = build_campaign_b1_eh_witness(spec=spec)
    witness.diameter = tup.diameter
    eff_dps = int(dps if dps is not None else spec["dps"])
    cert = certify_enlarged_simplex(
        witness,
        threshold=float(spec["threshold"]),
        backend=backend,
        dps=eff_dps,
        compute_diameter=False,
    )
    return _package_result(
        campaign="Campaign B1 (EH H_2 < 1,000)",
        regime=str(spec["regime"]),
        diameter=tup.diameter,
        admissible=tup.admissible,
        tuple_method=tup.strategy,
        float64_est=est,
        cert=cert,
    )


def certify_campaign_b2_lt10k(
    *,
    dps: int | None = None,
    backend: str = "auto",
) -> KaiokenRecordResult:
    """Certify Campaign B2: H_2 <= 9,996 < 10,000 at k = 1,223 with theta_certified < 0.5715."""
    spec = CAMPAIGN_B2_LT10K_SPEC
    k = int(spec["k"])
    tup = find_fast_admissible_tuple(k, max_steps=150, n_boundary_primes=40, seed=42)
    est, witness = build_campaign_b2_lt10k_witness(spec=spec)
    witness.diameter = tup.diameter
    eff_dps = int(dps if dps is not None else spec["dps"])
    cert = certify_enlarged_simplex(
        witness,
        threshold=float(spec["threshold"]),
        backend=backend,
        dps=eff_dps,
        compute_diameter=False,
    )
    return _package_result(
        campaign="Campaign B2 (H_2 < 10,000)",
        regime=str(spec["regime"]),
        diameter=tup.diameter,
        admissible=tup.admissible,
        tuple_method=tup.strategy,
        float64_est=est,
        cert=cert,
    )


def run_all_kaioken_campaigns(
    *,
    fast_campaign_a: bool = False,
    dps: int = 40,
    backend: str = "auto",
) -> list[KaiokenRecordResult]:
    """Run all three Phase 13 KAIOKEN x200 certification campaigns."""
    res_a = certify_campaign_a_bv_30628(
        inv_h=16384 if fast_campaign_a else None,
        modes=768 if fast_campaign_a else None,
        dps=dps,
        backend=backend,
    )
    res_b1 = certify_campaign_b1_eh_276(dps=dps, backend=backend)
    res_b2 = certify_campaign_b2_lt10k(dps=dps, backend=backend)
    return [res_a, res_b1, res_b2]
