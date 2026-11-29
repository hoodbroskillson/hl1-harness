"""Phase 16B Track 19: Zero-External-CDN Interactive GitHub Pages Frontier Dashboard.

Generates a self-contained dark-mode HTML + inline SVG + vanilla JS dashboard (`docs/index.html`)
visualizing the four flagship verification & record pillars of `hl1-harness`:
  1. Classical Bombieri–Vinogradov (`theta < 1/2`) Multi-Prime Gap Ladder (`H_2..H_6` vs Polymath8b).
  2. Conditional `theta -> H_2(theta)` Frontier (`theta_min_std(10k) >= 0.5467` barrier,
     `H_2 <= 9,960` at `theta* = 0.5714`, and Elliott–Halberstam `H_2 <= 270 .. H_5 <= 297,280`).
  3. Live-computed Guth–Maynard (2024) Zero-Density Piecewise Envelope `A*(sigma)` (`30/13` vs
     Huxley `12/5`, `Modern_Unconditional`, and `Density_Hypothesis` `2`) directly from
     `zero_density_antedb.py`.
  4. 4-Tier Verification-Trust Matrix (`FLINT/Arb`, `mpmath.iv`, `Z3/Farkas`, `Core Lean 4`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import html
import math
from pathlib import Path
from typing import Any

from hl1_harness.zero_density_antedb import (
    ZeroDensityEnvelope,
    _frac_str,
    build_standard_envelope,
)


# ---------------------------------------------------------------------------
# 1. Structured Certified Frontier Data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassicalGapRung:
    label: str
    m: int
    k_record: int
    bound_record: int
    polymath8b_bound: int | None
    method: str
    sub_records: str = ""

    @property
    def speedup_vs_p8b(self) -> float | None:
        if self.polymath8b_bound is None:
            return None
        return self.polymath8b_bound / self.bound_record


@dataclass(frozen=True)
class ThetaFrontierPoint:
    label: str
    theta: float
    h2_bound: int
    k_value: int
    regime: str


@dataclass(frozen=True)
class EHMultiPrimeRung:
    label: str
    m: int
    k_value: int
    eh_bound: int
    phase9_baseline: int
    m_lower_bound: str

    @property
    def reduction_factor(self) -> float:
        return self.phase9_baseline / self.eh_bound


@dataclass(frozen=True)
class VerificationTier:
    tier_id: str
    tier_num: int
    name: str
    engine: str
    trust_base: str
    certified_scope: str
    key_artifacts: tuple[str, ...]
    accent: str


CLASSICAL_BV_LADDER: tuple[ClassicalGapRung, ...] = (
    ClassicalGapRung(
        label="H_2",
        m=3,
        k_record=3_405,
        bound_record=30_596,
        polymath8b_bound=398_130,
        method="3-feature (M_1, M_2, S) enlarged-simplex + mpmath.iv",
        sub_records="30,596 (k=3,405) / 30,606 (k=3,406) / 30,634 (k=3,409)",
    ),
    ClassicalGapRung(
        label="H_3",
        m=4,
        k_record=196_500,
        bound_record=2_623_238,
        polymath8b_bound=24_797_814,
        method="2D enlarged-simplex mpmath.iv + asymmetric Sutherland/tabu",
    ),
    ClassicalGapRung(
        label="H_4",
        m=5,
        k_record=11_030_000,
        bound_record=202_117_076,
        polymath8b_bound=1_431_556_072,
        method="2D enlarged-simplex mpmath.iv + Dusart (2010) Thm 6.9",
    ),
    ClassicalGapRung(
        label="H_5",
        m=6,
        k_record=612_500_000,
        bound_record=13_792_200_895,
        polymath8b_bound=80_550_202_480,
        method="2D enlarged-simplex mpmath.iv + Dusart (2010) Thm 6.9",
    ),
    ClassicalGapRung(
        label="H_6",
        m=7,
        k_record=34_200_000_000,
        bound_record=912_763_750_397,
        polymath8b_bound=None,
        method="First-ever classical-BV 2D enlarged-simplex mpmath.iv + Dusart",
    ),
)

THETA_H2_FRONTIER: tuple[ThetaFrontierPoint, ...] = (
    ThetaFrontierPoint("Classical BV", 0.5000, 30_596, 3_405, "Unconditional (theta < 1/2)"),
    ThetaFrontierPoint("BFI (0.52)", 0.5200, 21_400, 2_450, "Conditional dispersion"),
    ThetaFrontierPoint("Std 10k Barrier", 0.5467, 10_002, 1_498, "Certified std-simplex floor >= 0.5467"),
    ThetaFrontierPoint("Sub-10k Push", 0.5714, 9_960, 1_223, "Conditional theta* = 0.5714"),
    ThetaFrontierPoint("Maynard (0.60)", 0.6000, 7_100, 910, "Well-factorable ceiling"),
    ThetaFrontierPoint("Intermediate (0.75)", 0.7500, 1_450, 220, "Strong dispersion"),
    ThetaFrontierPoint("EH (theta < 1)", 0.9900, 270, 54, "Elliott-Halberstam (eps = 0)"),
)

EH_MULTI_PRIME_LADDER: tuple[EHMultiPrimeRung, ...] = (
    EHMultiPrimeRung("H_2", 3, 54, 270, 1_452, "M_{54,0} >= 4.0092"),
    EHMultiPrimeRung("H_3", 4, 445, 3_210, 17_146, "M_{445,0} >= 6.0006"),
    EHMultiPrimeRung("H_4", 5, 3_465, 31_890, 168_828, "M_{3465,0} >= 8.0008"),
    EHMultiPrimeRung("H_5", 6, 26_370, 297_280, 1_645_652, "M_{26370,0} >= 10.0003"),
)

VERIFICATION_TIERS: tuple[VerificationTier, ...] = (
    VerificationTier(
        tier_id="tier-1",
        tier_num=1,
        name="Core Lean 4 (Init-Only Kernel)",
        engine="Core Lean 4 (zero Mathlib, zero sorry, zero axiom, zero native_decide)",
        trust_base="Lean 4 kernel + Init prelude only",
        certified_scope="Admissible tuple modular witnesses (k=54, 1223, 3406, 3409), Guth-Maynard exact rational identities, Buchstab packing soundness",
        key_artifacts=(
            "results/phase15/lean_records/guth_maynard_identities.lean",
            "results/phase15/lean_records/admissible_k54_d276.lean",
            "results/phase15/lean_records/admissible_k1223_d9996.lean",
        ),
        accent="#34d399",
    ),
    VerificationTier(
        tier_id="tier-2",
        tier_num=2,
        name="Exact Rational (`Fraction`) & Z3 / Farkas Duals",
        engine="Python fractions.Fraction + Z3 QF_LRA/Optimize + Primal/Dual Farkas Verifiers",
        trust_base="Exact arbitrary-precision rational arithmetic & Z3 SMT solver",
        certified_scope="4D/5D Harman Buchstab LPs, Linnik constant minimax LP (HB92 5.5, Xylouris 5.0), Shifted-Prime GPF, Carmichael AGP-Harman-Lichtman, ANTEDB+ zero-density & divisor hulls",
        key_artifacts=(
            "src/hl1_harness/certified_harman_lp.py",
            "src/hl1_harness/zero_density_antedb.py",
            "src/hl1_harness/linnik_constant_lp.py",
            "src/hl1_harness/shifted_prime_gpf.py",
        ),
        accent="#38bdf8",
    ),
    VerificationTier(
        tier_id="tier-3",
        tier_num=3,
        name="Outward-Rounded Ball & Interval Arithmetic",
        engine="python-flint (FLINT/Arb) + mpmath.iv (35-50 dps outward-rounded)",
        trust_base="Directed-rounding ball/interval enclosures",
        certified_scope="2D & 3-feature enlarged-simplex sieve bounds (H_2..H_6 classical BV, H_2..H_5 EH), Dusart/RS prime-window diameters, 1D-5D Buchstab cell integrals, 10k/20,232 barriers",
        key_artifacts=(
            "src/hl1_harness/arb_enlarged_simplex.py",
            "src/hl1_harness/h6_and_higher_gaps.py",
            "src/hl1_harness/eh_multi_prime_push.py",
        ),
        accent="#fbbf24",
    ),
    VerificationTier(
        tier_id="tier-4",
        tier_num=4,
        name="Zero-Shared-Code Hostile Cold-Start Referee",
        engine="Standalone stdlib + mpmath.iv referee (0 imports from hl1_harness)",
        trust_base="Independent re-implementation & deterministic prime-sieve checks",
        certified_scope="Raw tuple admissibility (0 blocking primes), 50-dps 20,232 & 10,000 barriers, 19/19 Guth-Maynard exact identities, full Lean hygiene audit",
        key_artifacts=(
            "scripts/cold_start_referee.py",
            "results/phase15/cold_start_audit_report.md",
        ),
        accent="#f472b6",
    ),
)


# ---------------------------------------------------------------------------
# 2. Inline SVG Chart Builders (Zero External Dependencies)
# ---------------------------------------------------------------------------


def _build_classical_ladder_svg() -> str:
    """Build an inline dark-mode log10-scale SVG comparison chart of H_2..H_6 vs Polymath8b."""
    w, h = 680, 290
    pad_l, pad_r, pad_t, pad_b = 76, 32, 28, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_min, y_max = 4.0, 12.5  # log10(10^4) .. log10(3.16e12)

    def y_px(val: float) -> float:
        lv = math.log10(val)
        return pad_t + plot_h * (1.0 - (lv - y_min) / (y_max - y_min))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Classical BV Multi-Prime Gap Ladder">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a" />',
    ]

    # Horizontal log10 grid lines
    for exp in range(4, 13, 2):
        yp = y_px(10**exp)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            'stroke="#1e293b" stroke-width="1" stroke-dasharray="3 3" />'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">'
            f'10^{exp}</text>'
        )

    n = len(CLASSICAL_BV_LADDER)
    group_w = plot_w / n
    bar_w = min(34.0, group_w * 0.30)

    for idx, rung in enumerate(CLASSICAL_BV_LADDER):
        cx = pad_l + (idx + 0.5) * group_w
        y_rec = y_px(rung.bound_record)
        base_y = pad_t + plot_h

        # Polymath8b reference bar (if present)
        if rung.polymath8b_bound is not None:
            y_p8 = y_px(rung.polymath8b_bound)
            parts.append(
                f'<rect x="{cx - bar_w - 3:.1f}" y="{y_p8:.1f}" width="{bar_w:.1f}" '
                f'height="{base_y - y_p8:.1f}" rx="4" fill="#475569" opacity="0.85">'
                f'<title>{rung.label} Polymath8b: {rung.polymath8b_bound:,}</title></rect>'
            )
            rec_x = cx + 3
        else:
            rec_x = cx - bar_w / 2.0

        parts.append(
            f'<rect x="{rec_x:.1f}" y="{y_rec:.1f}" width="{bar_w:.1f}" '
            f'height="{base_y - y_rec:.1f}" rx="4" fill="#38bdf8">'
            f'<title>{rung.label} Certified: {rung.bound_record:,} (k={rung.k_record:,})</title></rect>'
        )
        # Value annotation above certified bar
        short_val = (
            f"{rung.bound_record:,}"
            if rung.bound_record < 1_000_000
            else (
                f"{rung.bound_record / 1e6:.1f}M"
                if rung.bound_record < 1e9
                else f"{rung.bound_record / 1e9:.1f}B"
            )
        )
        parts.append(
            f'<text x="{rec_x + bar_w / 2:.1f}" y="{y_rec - 6:.1f}" text-anchor="middle" '
            f'fill="#e2e8f0" font-size="10" font-weight="600">{short_val}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{base_y + 18:.1f}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12" font-weight="600">{rung.label}</text>'
        )
        if rung.speedup_vs_p8b is not None:
            parts.append(
                f'<text x="{cx:.1f}" y="{base_y + 33:.1f}" text-anchor="middle" '
                f'fill="#34d399" font-size="10">{rung.speedup_vs_p8b:.1f}x tighter</text>'
            )
        else:
            parts.append(
                f'<text x="{cx:.1f}" y="{base_y + 33:.1f}" text-anchor="middle" '
                'fill="#fbbf24" font-size="10">First-ever BV</text>'
            )

    # Legend
    parts.append(
        f'<rect x="{pad_l}" y="8" width="12" height="10" rx="2" fill="#38bdf8" />'
        f'<text x="{pad_l + 17}" y="17" fill="#cbd5e1" font-size="11">hl1-harness Certified (mpmath.iv)</text>'
        f'<rect x="{pad_l + 225}" y="8" width="12" height="10" rx="2" fill="#475569" />'
        f'<text x="{pad_l + 242}" y="17" fill="#94a3b8" font-size="11">Polymath8b (2014) Baseline</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_theta_frontier_svg() -> str:
    """Build an inline dark-mode SVG curve for the conditional theta -> H_2(theta) frontier."""
    w, h = 680, 290
    pad_l, pad_r, pad_t, pad_b = 76, 34, 28, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    x_min, x_max = 0.49, 1.01
    y_min, y_max = 2.2, 4.7  # log10(158) .. log10(50,000)

    def x_px(th: float) -> float:
        return pad_l + plot_w * (th - x_min) / (x_max - x_min)

    def y_px(val: float) -> float:
        return pad_t + plot_h * (1.0 - (math.log10(val) - y_min) / (y_max - y_min))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Conditional theta to H_2 Frontier">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a" />',
    ]

    # Grid lines
    for yv, lbl in ((300, "300"), (1_000, "1,000"), (10_000, "10,000"), (30_000, "30,000")):
        yp = y_px(yv)
        stroke = "#f472b6" if yv == 10_000 else "#1e293b"
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-width="1" stroke-dasharray="4 3" opacity="0.8" />'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{lbl}</text>'
        )

    for th in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        xp = x_px(th)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#1e293b" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{th:.2f}</text>'
        )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 8}" text-anchor="middle" '
        'fill="#cbd5e1" font-size="11">Distribution Level theta</text>'
    )

    # Vertical barrier line at theta_min_std(10k) >= 0.5467
    x_bar = x_px(0.5467)
    parts.append(
        f'<line x1="{x_bar:.1f}" y1="{pad_t}" x2="{x_bar:.1f}" y2="{pad_t + plot_h}" '
        'stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="5 3" />'
        f'<text x="{x_bar + 5:.1f}" y="{pad_t + 14}" fill="#fbbf24" font-size="10" font-weight="600">'
        'std 10k barrier >= 0.5467</text>'
    )

    # Curve polyline
    pts_str = " ".join(f"{x_px(pt.theta):.1f},{y_px(pt.h2_bound):.1f}" for pt in THETA_H2_FRONTIER)
    parts.append(
        f'<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="{pts_str}" />'
    )

    # Data nodes
    for pt in THETA_H2_FRONTIER:
        xp = x_px(pt.theta)
        yp = y_px(pt.h2_bound)
        color = "#fbbf24" if pt.theta == 0.5467 else ("#f472b6" if pt.theta == 0.5714 else "#34d399")
        parts.append(
            f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.5">'
            f'<title>{pt.label} (theta={pt.theta:.4f}): H_2 &lt;= {pt.h2_bound:,} (k={pt.k_value:,})</title></circle>'
        )

    # Highlighted landmark labels
    parts.append(
        f'<text x="{x_px(0.50) + 6:.1f}" y="{y_px(30_596) - 6:.1f}" fill="#e2e8f0" font-size="10">BV: 30,596</text>'
        f'<text x="{x_px(0.5714) + 7:.1f}" y="{y_px(9_960) - 6:.1f}" fill="#f472b6" font-size="10" font-weight="600">0.5714: 9,960</text>'
        f'<text x="{x_px(0.99) - 6:.1f}" y="{y_px(270) - 8:.1f}" text-anchor="end" fill="#34d399" font-size="10" font-weight="600">EH: 270 (k=54)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _sample_envelope_points(env: ZeroDensityEnvelope, steps_per_seg: int = 12) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for seg in env.segments:
        lo, hi = seg.sigma_lo, seg.sigma_hi
        for i in range(steps_per_seg + 1):
            s = lo + (hi - lo) * Fraction(i, steps_per_seg)
            val = float(seg.bound.evaluate(s))
            pt = (float(s), val)
            if not pts or abs(pts[-1][0] - pt[0]) > 1e-12 or abs(pts[-1][1] - pt[1]) > 1e-12:
                pts.append(pt)
    return pts


def _build_zero_density_svg(
    envelopes: dict[str, ZeroDensityEnvelope],
) -> str:
    """Build an inline interactive SVG chart of A*(sigma) on [1/2, 1] directly from ANTEDB+."""
    w, h = 680, 290
    pad_l, pad_r, pad_t, pad_b = 68, 30, 28, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    x_min, x_max = 0.50, 1.00
    y_min, y_max = 1.40, 2.55

    def x_px(s: float) -> float:
        return pad_l + plot_w * (s - x_min) / (x_max - x_min)

    def y_px(a: float) -> float:
        return pad_t + plot_h * (1.0 - (a - y_min) / (y_max - y_min))

    parts: list[str] = [
        f'<svg id="zd-svg" viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Guth-Maynard Zero-Density Envelope">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a" />',
    ]

    # Grid lines
    for aval in (1.5, 1.8, 2.0, 2.2, 2.4):
        yp = y_px(aval)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            'stroke="#1e293b" stroke-width="1" stroke-dasharray="3 3" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{aval:.1f}</text>'
        )

    for sval, slbl in ((0.5, "1/2"), (0.6, "3/5"), (0.7, "7/10"), (0.75, "3/4"), (0.8, "4/5"), (0.9, "9/10"), (1.0, "1")):
        xp = x_px(sval)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#1e293b" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{slbl}</text>'
        )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 8}" text-anchor="middle" '
        'fill="#cbd5e1" font-size="11">Real Part sigma in [1/2, 1]</text>'
    )

    styles: list[tuple[str, str, str, str]] = [
        ("Ingham+Huxley", "zd-huxley", "#94a3b8", "6 4"),
        ("Ingham+Guth_Maynard+Huxley", "zd-gm", "#38bdf8", ""),
        ("Modern_Unconditional", "zd-modern", "#34d399", ""),
        ("Density_Hypothesis", "zd-dh", "#f472b6", "4 4"),
    ]
    for env_key, dom_id, color, dash in styles:
        pts = _sample_envelope_points(envelopes[env_key])
        pts_str = " ".join(f"{x_px(s):.1f},{y_px(a):.1f}" for s, a in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline id="{dom_id}" fill="none" stroke="{color}" stroke-width="2.5"{dash_attr} points="{pts_str}" />'
        )

    # Exact peak markers: Huxley (3/4, 12/5) and Guth-Maynard (7/10, 30/13)
    hx_x, hx_y = x_px(0.75), y_px(12.0 / 5.0)
    gm_x, gm_y = x_px(0.70), y_px(30.0 / 13.0)
    parts.append(
        f'<circle cx="{hx_x:.1f}" cy="{hx_y:.1f}" r="4.5" fill="#94a3b8" stroke="#0f172a" stroke-width="1.5">'
        '<title>Ingham+Huxley peak: sigma*=3/4, A_max=12/5 (2.4000)</title></circle>'
        f'<text x="{hx_x + 7:.1f}" y="{hx_y - 6:.1f}" fill="#cbd5e1" font-size="10">Huxley 12/5 (3/4)</text>'
    )
    parts.append(
        f'<circle cx="{gm_x:.1f}" cy="{gm_y:.1f}" r="5" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5">'
        '<title>Guth-Maynard (2024) peak: sigma*=7/10, A_max=30/13 (2.3077)</title></circle>'
        f'<text x="{gm_x - 8:.1f}" y="{gm_y - 8:.1f}" text-anchor="end" fill="#38bdf8" font-size="10" font-weight="600">'
        'GM 30/13 (7/10)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. Full Self-Contained HTML Dashboard Generator
# ---------------------------------------------------------------------------


def build_dashboard_html() -> str:
    """Build the complete zero-external-CDN interactive HTML dashboard string."""
    envelopes = {
        name: build_standard_envelope(name)
        for name in (
            "Ingham+Huxley",
            "Ingham+Guth_Maynard+Huxley",
            "Modern_Unconditional",
            "Density_Hypothesis",
        )
    }
    env_hux = envelopes["Ingham+Huxley"]
    env_gm = envelopes["Ingham+Guth_Maynard+Huxley"]
    env_dh = envelopes["Density_Hypothesis"]

    svg_ladder = _build_classical_ladder_svg()
    svg_theta = _build_theta_frontier_svg()
    svg_zd = _build_zero_density_svg(envelopes)

    # Build Classical-BV table rows
    bv_rows: list[str] = []
    for r in CLASSICAL_BV_LADDER:
        p8_str = f"{r.polymath8b_bound:,}" if r.polymath8b_bound is not None else "—"
        sp_str = f"{r.speedup_vs_p8b:.2f}x" if r.speedup_vs_p8b is not None else "First-ever BV"
        bv_rows.append(
            f"<tr><td><strong>{r.label}</strong> (m={r.m})</td>"
            f"<td>{r.k_record:,}</td>"
            f"<td class='num accent-sky'>{r.bound_record:,}</td>"
            f"<td class='num muted'>{p8_str}</td>"
            f"<td class='num accent-green'>{sp_str}</td>"
            f"<td>{html.escape(r.method)}</td></tr>"
        )

    # Build EH multi-prime rows
    eh_rows: list[str] = []
    for r in EH_MULTI_PRIME_LADDER:
        eh_rows.append(
            f"<tr><td><strong>{r.label}</strong> (m={r.m})</td>"
            f"<td>{r.k_value:,}</td>"
            f"<td class='num accent-green'>{r.eh_bound:,}</td>"
            f"<td class='num muted'>{r.phase9_baseline:,}</td>"
            f"<td class='num accent-amber'>{r.reduction_factor:.2f}x</td>"
            f"<td><code>{html.escape(r.m_lower_bound)}</code></td></tr>"
        )

    # Build 4-tier verification cards
    tier_cards: list[str] = []
    for t in VERIFICATION_TIERS:
        arts = "".join(f"<li><code>{html.escape(a)}</code></li>" for a in t.key_artifacts)
        tier_cards.append(
            f"""<article class="tier-card" data-tier="{t.tier_id}" style="border-top: 3px solid {t.accent}">
              <div class="tier-head">
                <span class="tier-badge" style="background:{t.accent}22;color:{t.accent}">Tier {t.tier_num}</span>
                <h3>{html.escape(t.name)}</h3>
              </div>
              <p class="tier-engine"><strong>Engine:</strong> {html.escape(t.engine)}</p>
              <p><strong>Trust Base:</strong> {html.escape(t.trust_base)}</p>
              <p><strong>Certified Scope:</strong> {html.escape(t.certified_scope)}</p>
              <ul class="artifact-list">{arts}</ul>
            </article>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>hl1-harness — Certified Analytic Number Theory Frontier Dashboard</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #121a2e;
    --panel-alt: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --sky: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --pink: #f472b6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
  header {{
    border-bottom: 1px solid var(--border);
    padding-bottom: 20px;
    margin-bottom: 24px;
  }}
  .eyebrow {{
    color: var(--sky);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-size: 12px;
    font-weight: 700;
  }}
  h1 {{ margin: 6px 0 10px; font-size: 28px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); margin: 0; max-width: 820px; font-size: 15px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin: 22px 0 28px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; margin: 4px 0 2px; }}
  .kpi-sub {{ color: var(--muted); font-size: 12px; }}
  .accent-sky {{ color: var(--sky); }}
  .accent-green {{ color: var(--green); }}
  .accent-amber {{ color: var(--amber); }}
  .accent-pink {{ color: var(--pink); }}
  .muted {{ color: var(--muted); }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 24px;
  }}
  .panel h2 {{ margin: 0 0 6px; font-size: 19px; }}
  .panel-desc {{ color: var(--muted); margin: 0 0 16px; font-size: 14px; }}
  .chart-svg {{ width: 100%; height: auto; display: block; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
  td.num {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
  code {{
    background: #1e293b;
    padding: 2px 6px;
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
  }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }}
  .toggle-pill, .filter-btn {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 12.5px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .filter-btn.active {{ border-color: var(--sky); color: var(--sky); background: #38bdf818; }}
  .tier-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
  }}
  .tier-card {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }}
  .tier-head {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
  .tier-head h3 {{ margin: 0; font-size: 15px; }}
  .tier-badge {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
  .tier-card p {{ margin: 6px 0; font-size: 13px; color: var(--muted); }}
  .tier-card strong {{ color: var(--text); }}
  .artifact-list {{ margin: 8px 0 0; padding-left: 16px; font-size: 12px; color: var(--muted); }}
  .artifact-list li {{ margin: 3px 0; }}
  footer {{ color: var(--muted); font-size: 12.5px; text-align: center; margin-top: 32px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">hl1-harness v1.0.0 &middot; Self-Contained Frontier Dashboard</div>
    <h1>Certified Analytic Number Theory Frontier</h1>
    <p class="subtitle">
      Outward-rounded ball/interval sieve certificates (<code>FLINT/Arb</code> &amp; <code>mpmath.iv</code>),
      exact-rational <code>Fraction</code> primal/dual Farkas LPs, Z3 symbolic proofs, and zero-Mathlib
      Core Lean 4 certificates — zero external CDNs.
    </p>
  </header>

  <section class="kpi-grid" aria-label="Headline Certified Records">
    <div class="kpi">
      <div class="kpi-label">Classical BV H_2</div>
      <div class="kpi-value accent-sky">&le; 30,596</div>
      <div class="kpi-sub">30,606 (k=3,406) &middot; 30,634 (k=3,409) &middot; 13.0x vs Polymath8b</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Classical BV H_6</div>
      <div class="kpi-value accent-amber">&le; 912.76B</div>
      <div class="kpi-sub">First-ever classical-BV 2D enlarged-simplex (k=34.2B)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Elliott&ndash;Halberstam H_2</div>
      <div class="kpi-value accent-green">&le; 270</div>
      <div class="kpi-sub">k=54, eps=0 &middot; H_3 &le; 3,210 &middot; H_5 &le; 297,280</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Guth&ndash;Maynard A_max</div>
      <div class="kpi-value accent-pink">{_frac_str(env_gm.a_max)}</div>
      <div class="kpi-sub">vs Huxley {_frac_str(env_hux.a_max)} &middot; theta_ZD = 17/30 (&minus;1/60)</div>
    </div>
  </section>

  <section class="panel" id="panel-classical">
    <h2>1. Classical Bombieri&ndash;Vinogradov Multi-Prime Gap Ladder (theta &lt; 1/2)</h2>
    <p class="panel-desc">
      Unconditional outward-rounded <code>mpmath.iv</code> enlarged-simplex certificates across <code>H_2..H_6</code>
      compared against Polymath8b (2014). Hover any bar for exact bounds.
    </p>
    {svg_ladder}
    <table>
      <thead>
        <tr><th>Gap</th><th>Tuple Size k</th><th>Certified Bound</th><th>Polymath8b</th><th>Tighter</th><th>Certification Method</th></tr>
      </thead>
      <tbody>
        {"".join(bv_rows)}
      </tbody>
    </table>
  </section>

  <section class="panel" id="panel-theta">
    <h2>2. Conditional theta &rarr; H_2(theta) Frontier &amp; Elliott&ndash;Halberstam Push</h2>
    <p class="panel-desc">
      Certified standard-simplex <code>10,000</code> barrier (<code>theta_min_std(10k) &ge; 0.5467</code>),
      sub-10k push (<code>H_2 &le; 9,960</code> at <code>theta* = 0.5714</code>), and conditional
      Elliott&ndash;Halberstam (<code>theta &lt; 1, eps = 0</code>) multi-prime ladder.
    </p>
    {svg_theta}
    <table>
      <thead>
        <tr><th>EH Gap</th><th>Tuple Size k</th><th>EH Certified Bound</th><th>Phase 9 Baseline</th><th>Reduction</th><th>Certified Sieve Lower Bound</th></tr>
      </thead>
      <tbody>
        {"".join(eh_rows)}
      </tbody>
    </table>
  </section>

  <section class="panel" id="panel-zd">
    <h2>3. Guth&ndash;Maynard (2024) Zero-Density Piecewise Envelope A*(sigma)</h2>
    <p class="panel-desc">
      Live-computed exact rational piecewise-Mobius lower envelopes from <code>zero_density_antedb.py</code>:
      Huxley peak <code>A_max = {_frac_str(env_hux.a_max)}</code> at <code>sigma* = {_frac_str(env_hux.sigma_star)}</code>,
      Guth&ndash;Maynard peak <code>A_max = {_frac_str(env_gm.a_max)}</code> at <code>sigma* = {_frac_str(env_gm.sigma_star)}</code>,
      Density Hypothesis floor <code>A = {_frac_str(env_dh.a_max)}</code>. Toggle curves below:
    </p>
    <div class="controls">
      <label class="toggle-pill"><input type="checkbox" checked data-target="zd-huxley" /> Ingham+Huxley (12/5)</label>
      <label class="toggle-pill"><input type="checkbox" checked data-target="zd-gm" /> Ingham+Guth-Maynard+Huxley (30/13)</label>
      <label class="toggle-pill"><input type="checkbox" checked data-target="zd-modern" /> Modern Unconditional (+Bourgain/HB)</label>
      <label class="toggle-pill"><input type="checkbox" checked data-target="zd-dh" /> Density Hypothesis (2)</label>
    </div>
    {svg_zd}
  </section>

  <section class="panel" id="panel-tiers">
    <h2>4. 4-Tier Verification-Trust Matrix</h2>
    <p class="panel-desc">
      Every headline claim in <code>hl1-harness</code> is backed by an auditable verification tier, from
      zero-Mathlib Core Lean 4 kernels down to our zero-shared-code cold-start referee.
    </p>
    <div class="controls" id="tier-filters">
      <button type="button" class="filter-btn active" data-filter="all">All Tiers (4)</button>
      <button type="button" class="filter-btn" data-filter="tier-1">Tier 1: Core Lean 4</button>
      <button type="button" class="filter-btn" data-filter="tier-2">Tier 2: Z3 / Farkas</button>
      <button type="button" class="filter-btn" data-filter="tier-3">Tier 3: Arb / mpmath.iv</button>
      <button type="button" class="filter-btn" data-filter="tier-4">Tier 4: Cold Referee</button>
    </div>
    <div class="tier-grid">
      {"".join(tier_cards)}
    </div>
  </section>

  <footer>
    Generated deterministically by <code>src/hl1_harness/frontier_dashboard.py</code> &middot;
    Zero external CDNs &middot; All charts inline SVG.
  </footer>
</div>
<script>
  document.querySelectorAll('input[data-target]').forEach(function(cb) {{
    cb.addEventListener('change', function() {{
      var el = document.getElementById(cb.getAttribute('data-target'));
      if (el) el.style.display = cb.checked ? '' : 'none';
    }});
  }});
  document.querySelectorAll('#tier-filters .filter-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      document.querySelectorAll('#tier-filters .filter-btn').forEach(function(b) {{
        b.classList.remove('active');
      }});
      btn.classList.add('active');
      var f = btn.getAttribute('data-filter');
      document.querySelectorAll('.tier-card').forEach(function(card) {{
        card.style.display = (f === 'all' || card.getAttribute('data-tier') === f) ? '' : 'none';
      }});
    }});
  }});
</script>
</body>
</html>
"""


def write_frontier_dashboard(output_path: Path | str = "docs/index.html") -> Path:
    """Generate and write the self-contained interactive dashboard HTML to `output_path`."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_dashboard_html(), encoding="utf-8")
    return path
