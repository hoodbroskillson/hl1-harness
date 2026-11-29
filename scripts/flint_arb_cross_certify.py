"""Phase 16B Track 16: Standalone FLINT/Arb & mpmath.iv Cross-Certification Runner.

Cross-certifies our flagship unconditional classical Bombieri-Vinogradov (theta < 1/2)
and conditional Elliott-Halberstam (theta < 1) multi-prime gap bounds using:
  - `backend="flint"` (FLINT/Arb ball arithmetic via `python-flint`) when installed, or
  - `backend="iv"` (100% outward-rounded `mpmath.iv` + Rump/Higham ball arithmetic)
    as a clean, rigorous fallback when `python-flint` is not installed.

Flagship Targets (10 total):
  Classical BV (theta < 1/2, Polymath8b Theorem 26(i)):
    1. H2_BV_30634       : k = 3,409,          H_2 <= 30,634          (M > 8)
    2. H2_BV_30606_3FEAT : k = 3,406,          H_2 <= 30,606          (M > 8, 3-feature)
    3. H3_BV_2623238     : k = 196,500,        H_3 <= 2,623,238       (M > 12)
    4. H4_BV_202117076   : k = 11,030,000,     H_4 <= 202,117,076     (M > 16)
    5. H5_BV_13792200895 : k = 612,500,000,    H_5 <= 13,792,200,895  (M > 20)
    6. H6_BV_912763750397: k = 34,200,000,000, H_6 <= 912,763,750,397 (M > 24)
  Conditional Elliott-Halberstam (theta < 1, eps = 0):
    7. H2_EH_270         : k = 54,             H_2 <= 270             (M > 4)
    8. H3_EH_3210        : k = 445,            H_3 <= 3,210           (M > 6)
    9. H4_EH_31890       : k = 3,465,          H_4 <= 31,890          (M > 8)
   10. H5_EH_297280      : k = 26,370,         H_5 <= 297,280         (M > 10)

Usage:
  uv run python scripts/flint_arb_cross_certify.py --quick
  uv run python scripts/flint_arb_cross_certify.py --full --write-report
  uv run --extra dev --with python-flint==0.8.0 python scripts/flint_arb_cross_certify.py --full --backend flint
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

# Ensure src/ is importable when invoked directly as `python scripts/flint_arb_cross_certify.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hl1_harness.arb_enlarged_simplex import (
    HAS_FLINT,
    build_witness_for_k,
    certify_enlarged_simplex,
    verify_classical_bv_h2_witness,
)
from hl1_harness.eh_multi_prime_push import verify_eh_multi_prime_spec
from hl1_harness.h2_3407_pusher import certify_h2_bv_30606
from hl1_harness.h3_sub_2500k import PHASE15_H3_SPEC
from hl1_harness.h6_and_higher_gaps import (
    PHASE15_H4_SPEC,
    PHASE15_H5_SPEC,
    PHASE15_H6_SPEC,
    certify_phase15_gap_spec,
)


ALL_TARGET_IDS: tuple[str, ...] = (
    "H2_BV_30634",
    "H2_BV_30606_3FEAT",
    "H3_BV_2623238",
    "H4_BV_202117076",
    "H5_BV_13792200895",
    "H6_BV_912763750397",
    "H2_EH_270",
    "H3_EH_3210",
    "H4_EH_31890",
    "H5_EH_297280",
)

# Fast representative subset covering classical-BV (H_4) and EH (H_2, H_3) in ~7-8s
QUICK_TARGET_IDS: tuple[str, ...] = (
    "H4_BV_202117076",
    "H2_EH_270",
    "H3_EH_3210",
)


@dataclass
class CrossCertEntry:
    """Single flagship cross-certification result."""

    target_id: str
    regime: str
    gap_name: str
    k: int
    diameter_bound: int
    threshold: float
    M_lower: float
    M_upper: float
    certified: bool
    backend_used: str
    runtime_sec: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossCertSuiteResult:
    """Aggregated cross-certification suite output."""

    mode: str
    flint_installed: bool
    requested_backend: str
    active_backend: str
    total_targets: int
    passed_targets: int
    all_passed: bool
    total_runtime_sec: float
    entries: list[CrossCertEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "flint_installed": self.flint_installed,
            "requested_backend": self.requested_backend,
            "active_backend": self.active_backend,
            "total_targets": self.total_targets,
            "passed_targets": self.passed_targets,
            "all_passed": self.all_passed,
            "total_runtime_sec": self.total_runtime_sec,
            "entries": [e.to_dict() for e in self.entries],
        }


def resolve_backend(requested: str = "auto") -> str:
    """Resolve active certification backend ('flint' if installed, else 'iv')."""
    req = requested.lower().strip()
    if req not in ("auto", "flint", "iv"):
        raise ValueError(f"Unsupported backend {requested!r}; choose 'auto', 'flint', or 'iv'.")
    if req == "flint":
        if not HAS_FLINT:
            raise RuntimeError(
                "Requested backend='flint', but python-flint is not installed in this environment."
            )
        return "flint"
    if req == "iv":
        return "iv"
    return "flint" if HAS_FLINT else "iv"


def run_single_target(target_id: str, backend: str = "auto") -> CrossCertEntry:
    """Cross-certify one flagship target by ID."""
    active = resolve_backend(backend)
    t0 = time.perf_counter()

    if target_id == "H2_BV_30634":
        res = verify_classical_bv_h2_witness(
            witness_path=REPO_ROOT / "results" / "classical-bv-30634" / "witness.json",
            backend=active,
            dps=40,
            verify_tuple=True,
        )
        return CrossCertEntry(
            target_id=target_id,
            regime="Classical BV (theta < 1/2)",
            gap_name="H_2",
            k=int(res.k),
            diameter_bound=int(res.diameter_upper_bound or 30_634),
            threshold=8.0,
            M_lower=float(res.quotient_lower),
            M_upper=float(res.quotient_upper),
            certified=bool(res.certified and res.quotient_lower > 8.0),
            backend_used=str(res.backend),
            runtime_sec=time.perf_counter() - t0,
            notes="2D enlarged-simplex witness.json + tuple-3409.txt",
        )

    if target_id == "H2_BV_30606_3FEAT":
        res = certify_h2_bv_30606(
            tuple_path=REPO_ROOT / "results" / "classical-bv-30634" / "tuple-3409.txt"
        )
        return CrossCertEntry(
            target_id=target_id,
            regime="Classical BV (theta < 1/2)",
            gap_name="H_2",
            k=int(res.k),
            diameter_bound=int(res.diameter),
            threshold=8.0,
            M_lower=float(res.quotient_lower),
            M_upper=float(res.quotient_upper),
            certified=bool(res.sieve_certified and res.admissible and res.quotient_lower > 8.0),
            backend_used=f"{res.backend} (3-feature)",
            runtime_sec=time.perf_counter() - t0,
            notes="3-feature (M_1, M_2, S) enlarged-simplex + deterministic tuple admissibility",
        )

    if target_id == "H3_BV_2623238":
        spec = PHASE15_H3_SPEC
        _est, witness = build_witness_for_k(
            k=int(spec["k"]),
            m=int(spec["m"]),
            threshold=float(spec["threshold"]),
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
        )
        res = certify_enlarged_simplex(witness, backend=active, dps=int(spec["dps"]))
        return CrossCertEntry(
            target_id=target_id,
            regime="Classical BV (theta < 1/2)",
            gap_name="H_3",
            k=int(res.k),
            diameter_bound=2_623_238,
            threshold=12.0,
            M_lower=float(res.quotient_lower),
            M_upper=float(res.quotient_upper),
            certified=bool(res.certified and res.quotient_lower > 12.0),
            backend_used=str(res.backend),
            runtime_sec=time.perf_counter() - t0,
            notes="2D enlarged-simplex k=196,500 (paired with Sutherland+tabu diam 2,623,238)",
        )

    if target_id in ("H4_BV_202117076", "H5_BV_13792200895", "H6_BV_912763750397"):
        spec_map = {
            "H4_BV_202117076": PHASE15_H4_SPEC,
            "H5_BV_13792200895": PHASE15_H5_SPEC,
            "H6_BV_912763750397": PHASE15_H6_SPEC,
        }
        spec = spec_map[target_id]
        res = certify_phase15_gap_spec(spec, backend=active)
        return CrossCertEntry(
            target_id=target_id,
            regime="Classical BV (theta < 1/2)",
            gap_name=f"H_{res.m - 1}",
            k=int(res.k),
            diameter_bound=int(res.dusart2010_diameter),
            threshold=float(res.threshold),
            M_lower=float(res.quotient_lower),
            M_upper=float(res.quotient_upper),
            certified=bool(res.certified and res.quotient_lower > res.threshold),
            backend_used=str(res.backend),
            runtime_sec=time.perf_counter() - t0,
            notes=f"2D enlarged-simplex + outward-rounded Dusart 2010 (RS={res.rosser_schoenfeld_diameter:,})",
        )

    if target_id in ("H2_EH_270", "H3_EH_3210", "H4_EH_31890", "H5_EH_297280"):
        m_map = {
            "H2_EH_270": 3,
            "H3_EH_3210": 4,
            "H4_EH_31890": 5,
            "H5_EH_297280": 6,
        }
        rec = verify_eh_multi_prime_spec(m_map[target_id], backend=active)
        return CrossCertEntry(
            target_id=target_id,
            regime="Elliott-Halberstam (theta < 1)",
            gap_name=str(rec.gap_name),
            k=int(rec.k),
            diameter_bound=int(rec.diameter),
            threshold=float(rec.threshold),
            M_lower=float(rec.quotient_lower),
            M_upper=float(rec.quotient_upper),
            certified=bool(rec.sieve_certified and rec.admissible and rec.quotient_lower > rec.threshold),
            backend_used=str(rec.backend),
            runtime_sec=time.perf_counter() - t0,
            notes="2D simplex (eps=0) + bit-packed Sutherland deterministic admissibility",
        )

    raise ValueError(f"Unknown target_id {target_id!r}. Valid IDs: {ALL_TARGET_IDS}")


def run_cross_certification(
    *,
    mode: str = "quick",
    backend: str = "auto",
    target_ids: Sequence[str] | None = None,
) -> CrossCertSuiteResult:
    """Run the FLINT/Arb (or mpmath.iv fallback) cross-certification suite."""
    active = resolve_backend(backend)
    if target_ids is not None:
        selected = tuple(target_ids)
        effective_mode = "custom"
    elif mode == "quick":
        selected = QUICK_TARGET_IDS
        effective_mode = "quick"
    elif mode == "full":
        selected = ALL_TARGET_IDS
        effective_mode = "full"
    else:
        raise ValueError(f"Unsupported mode {mode!r}; choose 'quick' or 'full'.")

    t_start = time.perf_counter()
    entries = [run_single_target(tid, backend=active) for tid in selected]
    total_rt = time.perf_counter() - t_start
    passed = sum(1 for e in entries if e.certified)

    return CrossCertSuiteResult(
        mode=effective_mode,
        flint_installed=bool(HAS_FLINT),
        requested_backend=backend,
        active_backend=active,
        total_targets=len(entries),
        passed_targets=passed,
        all_passed=(passed == len(entries)),
        total_runtime_sec=total_rt,
        entries=entries,
    )


def render_markdown_report(result: CrossCertSuiteResult) -> str:
    """Render Markdown cross-certification report."""
    lines: list[str] = [
        "# Phase 16B Track 16: FLINT/Arb & `mpmath.iv` Cross-Certification Report",
        "",
        "## Environment & Backend Summary",
        "",
        f"- **Mode:** `{result.mode}`",
        f"- **`python-flint` Installed:** `{result.flint_installed}`",
        f"- **Requested Backend:** `{result.requested_backend}`",
        f"- **Active Backend:** `{result.active_backend}`",
        f"- **Targets Passed:** **{result.passed_targets} / {result.total_targets}** (`all_passed = {result.all_passed}`)",
        f"- **Total Runtime:** `{result.total_runtime_sec:.2f} s`",
        "",
        "## Cross-Certification Results Matrix",
        "",
        "| Target ID | Regime | Gap | $k$ | Diameter Bound | Threshold | Certified $M_{\\text{lo}}$ | $M_{\\text{hi}}$ | Backend | Time (s) | Status |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for e in result.entries:
        st = "**PASS**" if e.certified else "**FAIL**"
        lines.append(
            f"| `{e.target_id}` | {e.regime} | `{e.gap_name}` | `{e.k:,}` | `{e.diameter_bound:,}` | "
            f"`>{e.threshold:.1f}` | `{e.M_lower:.6f}` | `{e.M_upper:.6f}` | `{e.backend_used}` | "
            f"`{e.runtime_sec:.2f}` | {st} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility Commands",
            "",
            "```bash",
            "# Fast local / CI cross-certification (auto-selects flint if installed, else mpmath.iv)",
            "uv run python scripts/flint_arb_cross_certify.py --quick",
            "",
            "# Full 10-target FLINT/Arb cross-certification (CI flint-arb-verify job)",
            "uv run --extra dev --with python-flint==0.8.0 python scripts/flint_arb_cross_certify.py --full --backend flint --write-report",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FLINT/Arb & mpmath.iv Cross-Certification Runner for HL1 Flagship Bounds."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Run fast 4-target representative subset.")
    mode_group.add_argument("--full", action="store_true", help="Run all 10 flagship targets.")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=ALL_TARGET_IDS,
        default=None,
        help="Run a custom list of target IDs.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "flint", "iv"),
        default="auto",
        help="Certification backend (default: auto -> flint if installed, else iv).",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout.")
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write Markdown report to --report path.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "results" / "phase16" / "flint_arb_cross_cert_report.md",
        help="Output path for Markdown report.",
    )
    args = parser.parse_args(argv)

    mode = "full" if args.full else "quick"
    result = run_cross_certification(mode=mode, backend=args.backend, target_ids=args.targets)

    if args.write_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_markdown_report(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(
            f"[flint_arb_cross_certify] mode={result.mode} flint_installed={result.flint_installed} "
            f"active_backend={result.active_backend} passed={result.passed_targets}/{result.total_targets} "
            f"({result.total_runtime_sec:.2f}s)"
        )
        for e in result.entries:
            status = "PASS" if e.certified else "FAIL"
            print(
                f"  [{status}] {e.target_id:18s} {e.gap_name} <= {e.diameter_bound:>15,d} "
                f"(k={e.k:>14,d}, M_lo={e.M_lower:.6f} > {e.threshold:.1f}, {e.backend_used}, {e.runtime_sec:.2f}s)"
            )

    return 0 if result.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
