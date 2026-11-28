"""Certified witness registry, frontier aggregation, and Markdown/HTML dashboards."""

from __future__ import annotations

import hashlib
import html
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from hl1_harness.harness import ObstructionLedger

BV_THRESHOLD = Fraction(4, 1)
EH_THRESHOLD = Fraction(2, 1)

_CANONICAL_FIELDS = (
    "k",
    "ansatz_type",
    "M_k_exact",
    "M_k_float",
    "beats_bv_threshold",
    "beats_eh_threshold",
    "h_tuple",
    "diameter",
    "singular_series",
    "regime",
    "basis_labels",
    "coefficients_exact",
    "metadata",
)


def _compute_canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute the full SHA-256 hex digest over canonical witness fields."""
    canonical = {key: payload[key] for key in _CANONICAL_FIELDS}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_exact_value(value: str | Fraction) -> tuple[str, Fraction | None]:
    """Return string representation and optional exact Fraction."""
    if isinstance(value, Fraction):
        return str(value), value
    text = str(value).strip()
    try:
        return text, Fraction(text)
    except (ValueError, ZeroDivisionError):
        return text, None


@dataclass
class WitnessRecord:
    """Immutable-style record of a certified sieve witness."""

    witness_id: str
    timestamp: str
    k: int
    ansatz_type: str
    M_k_exact: str
    M_k_float: float
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    h_tuple: list[int] | None = None
    diameter: int | None = None
    singular_series: float | None = None
    regime: str | None = None
    basis_labels: list[str] = field(default_factory=list)
    coefficients_exact: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "witness_id": self.witness_id,
            "timestamp": self.timestamp,
            "k": self.k,
            "ansatz_type": self.ansatz_type,
            "M_k_exact": self.M_k_exact,
            "M_k_float": self.M_k_float,
            "beats_bv_threshold": self.beats_bv_threshold,
            "beats_eh_threshold": self.beats_eh_threshold,
            "h_tuple": list(self.h_tuple) if self.h_tuple is not None else None,
            "diameter": self.diameter,
            "singular_series": self.singular_series,
            "regime": self.regime,
            "basis_labels": list(self.basis_labels),
            "coefficients_exact": list(self.coefficients_exact),
            "metadata": dict(self.metadata),
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WitnessRecord:
        h_tuple_raw = data.get("h_tuple")
        return cls(
            witness_id=str(data["witness_id"]),
            timestamp=str(data["timestamp"]),
            k=int(data["k"]),
            ansatz_type=str(data["ansatz_type"]),
            M_k_exact=str(data["M_k_exact"]),
            M_k_float=float(data["M_k_float"]),
            beats_bv_threshold=bool(data["beats_bv_threshold"]),
            beats_eh_threshold=bool(data["beats_eh_threshold"]),
            h_tuple=[int(x) for x in h_tuple_raw] if h_tuple_raw is not None else None,
            diameter=int(data["diameter"]) if data.get("diameter") is not None else None,
            singular_series=(
                float(data["singular_series"]) if data.get("singular_series") is not None else None
            ),
            regime=str(data["regime"]) if data.get("regime") is not None else None,
            basis_labels=[str(x) for x in data.get("basis_labels", [])],
            coefficients_exact=[str(x) for x in data.get("coefficients_exact", [])],
            metadata=dict(data.get("metadata", {})),
            sha256=str(data.get("sha256", "")),
        )


class WitnessRegistry:
    """Append-only JSONL registry for certified sieve witnesses."""

    def __init__(self, path: str | Path = "witnesses.jsonl"):
        self.path = Path(path)

    def record(
        self,
        k: int,
        ansatz_type: str,
        M_k_exact: str | Fraction,
        M_k_float: float | None = None,
        h_tuple: Sequence[int] | None = None,
        diameter: int | None = None,
        singular_series: float | None = None,
        regime: str | None = None,
        basis_labels: Sequence[str] | None = None,
        coefficients_exact: Sequence[str | Fraction] | None = None,
        metadata: dict[str, Any] | None = None,
        beats_bv_threshold: bool | None = None,
        beats_eh_threshold: bool | None = None,
        timestamp: str | None = None,
    ) -> WitnessRecord:
        """Compute canonical SHA-256, append witness JSONL line, and return WitnessRecord."""
        exact_str, exact_frac = _parse_exact_value(M_k_exact)
        if M_k_float is None:
            m_float = float(exact_frac) if exact_frac is not None else float(exact_str)
        else:
            m_float = float(M_k_float)

        if beats_bv_threshold is None:
            bv = (exact_frac > BV_THRESHOLD) if exact_frac is not None else (m_float > 4.0)
        else:
            bv = bool(beats_bv_threshold)

        if beats_eh_threshold is None:
            eh = (exact_frac > EH_THRESHOLD) if exact_frac is not None else (m_float > 2.0)
        else:
            eh = bool(beats_eh_threshold)

        norm_tuple = [int(x) for x in h_tuple] if h_tuple is not None else None
        if diameter is None and norm_tuple:
            norm_diameter: int | None = max(norm_tuple) - min(norm_tuple)
        else:
            norm_diameter = int(diameter) if diameter is not None else None

        payload: dict[str, Any] = {
            "k": int(k),
            "ansatz_type": str(ansatz_type),
            "M_k_exact": exact_str,
            "M_k_float": m_float,
            "beats_bv_threshold": bv,
            "beats_eh_threshold": eh,
            "h_tuple": norm_tuple,
            "diameter": norm_diameter,
            "singular_series": float(singular_series) if singular_series is not None else None,
            "regime": str(regime) if regime is not None else None,
            "basis_labels": [str(x) for x in basis_labels] if basis_labels is not None else [],
            "coefficients_exact": (
                [str(x) for x in coefficients_exact] if coefficients_exact is not None else []
            ),
            "metadata": dict(metadata) if metadata is not None else {},
        }

        digest = _compute_canonical_sha256(payload)
        witness_id = digest[:16]
        record = WitnessRecord(
            witness_id=witness_id,
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
            sha256=digest,
            **payload,
        )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
        return record

    def load_all(self) -> list[WitnessRecord]:
        """Load all recorded witnesses in append order."""
        if not self.path.exists():
            return []
        records: list[WitnessRecord] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(WitnessRecord.from_dict(json.loads(line)))
        return records

    def get(self, witness_id: str) -> WitnessRecord | None:
        """Retrieve a witness by its short witness_id (or full sha256)."""
        for rec in self.load_all():
            if rec.witness_id == witness_id or rec.sha256 == witness_id:
                return rec
        return None

    @staticmethod
    def verify_integrity(record: WitnessRecord) -> bool:
        """Recompute canonical SHA-256 and verify both sha256 and witness_id match."""
        expected = _compute_canonical_sha256(record.to_dict())
        return record.sha256 == expected and record.witness_id == expected[:16]

    def best_for_k(self, k: int) -> WitnessRecord | None:
        """Return the witness with the highest M_k_float for a given k."""
        candidates = [rec for rec in self.load_all() if rec.k == k]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.M_k_float)

    def frontier(self) -> list[dict[str, Any]]:
        """Aggregate best M_k, narrowest diameter, and implied BV/EH gap bounds per k."""
        grouped: dict[int, list[WitnessRecord]] = {}
        for rec in self.load_all():
            grouped.setdefault(rec.k, []).append(rec)

        rows: list[dict[str, Any]] = []
        for k in sorted(grouped):
            recs = grouped[k]
            best = max(recs, key=lambda r: r.M_k_float)
            with_diameter = [r for r in recs if r.diameter is not None]
            narrowest = min(with_diameter, key=lambda r: r.diameter) if with_diameter else None  # type: ignore[arg-type,return-value]

            diameter = narrowest.diameter if narrowest is not None else None
            h_tuple = narrowest.h_tuple if narrowest is not None else best.h_tuple
            implied_gap_bv = diameter if (best.beats_bv_threshold and diameter is not None) else None
            implied_gap_eh = diameter if (best.beats_eh_threshold and diameter is not None) else None

            rows.append(
                {
                    "k": k,
                    "M_k_float": best.M_k_float,
                    "M_k_exact": best.M_k_exact,
                    "ansatz_type": best.ansatz_type,
                    "diameter": diameter,
                    "h_tuple": h_tuple,
                    "witness_id": best.witness_id,
                    "beats_bv_threshold": best.beats_bv_threshold,
                    "beats_eh_threshold": best.beats_eh_threshold,
                    "implied_gap_bv": implied_gap_bv,
                    "implied_gap_eh": implied_gap_eh,
                    "witness_count": len(recs),
                }
            )
        return rows

    def multi_prime_frontier(self, max_m: int = 5) -> list[dict[str, Any]]:
        """Aggregate best implied prime gap bounds for m = 2..max_m consecutive primes.

        For m consecutive primes:
          - Unconditional (Bombieri-Vinogradov, theta = 1/2): requires M_k > 4*(m - 1).
          - Conditional (Elliott-Halberstam, theta = 1): requires M_k > 2*(m - 1).
        """
        if max_m < 2:
            raise ValueError("max_m must be >= 2.")
        frontier_rows = self.frontier()
        out: list[dict[str, Any]] = []
        for m in range(2, max_m + 1):
            bv_thresh = Fraction(4 * (m - 1), 1)
            eh_thresh = Fraction(2 * (m - 1), 1)
            bv_candidates: list[dict[str, Any]] = []
            eh_candidates: list[dict[str, Any]] = []
            for row in frontier_rows:
                _, exact_frac = _parse_exact_value(row["M_k_exact"])
                beats_bv_m = (
                    (exact_frac > bv_thresh)
                    if exact_frac is not None
                    else (row["M_k_float"] > float(bv_thresh))
                )
                beats_eh_m = (
                    (exact_frac > eh_thresh)
                    if exact_frac is not None
                    else (row["M_k_float"] > float(eh_thresh))
                )
                if beats_bv_m and row["diameter"] is not None:
                    bv_candidates.append(row)
                if beats_eh_m and row["diameter"] is not None:
                    eh_candidates.append(row)

            best_bv = min(bv_candidates, key=lambda r: r["diameter"]) if bv_candidates else None
            best_eh = min(eh_candidates, key=lambda r: r["diameter"]) if eh_candidates else None
            out.append(
                {
                    "m": m,
                    "bv_threshold": int(bv_thresh),
                    "eh_threshold": int(eh_thresh),
                    "best_bv_gap": best_bv["diameter"] if best_bv is not None else None,
                    "best_bv_k": best_bv["k"] if best_bv is not None else None,
                    "best_bv_M_k": best_bv["M_k_float"] if best_bv is not None else None,
                    "best_bv_witness_id": best_bv["witness_id"] if best_bv is not None else None,
                    "best_eh_gap": best_eh["diameter"] if best_eh is not None else None,
                    "best_eh_k": best_eh["k"] if best_eh is not None else None,
                    "best_eh_M_k": best_eh["M_k_float"] if best_eh is not None else None,
                    "best_eh_witness_id": best_eh["witness_id"] if best_eh is not None else None,
                }
            )
        return out


def build_frontier_summary(
    witness_registry: WitnessRegistry,
    obstruction_ledger: ObstructionLedger | None = None,
    recent_limit: int = 10,
) -> dict[str, Any]:
    """Combine the M_k / H(k) frontier with obstruction category counts and recent obstructions."""
    witnesses = witness_registry.load_all()
    integrity_failures = [
        rec.witness_id for rec in witnesses if not witness_registry.verify_integrity(rec)
    ]
    frontier_rows = witness_registry.frontier()

    best_overall_m = max((row["M_k_float"] for row in frontier_rows), default=None)
    bv_gaps = [row["implied_gap_bv"] for row in frontier_rows if row["implied_gap_bv"] is not None]
    eh_gaps = [row["implied_gap_eh"] for row in frontier_rows if row["implied_gap_eh"] is not None]

    obstructions = obstruction_ledger.load_all() if obstruction_ledger is not None else []
    counts = Counter(str(entry.get("category", "uncategorized")) for entry in obstructions)
    sorted_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    recent = list(reversed(obstructions[-recent_limit:])) if recent_limit > 0 else []

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_witnesses": len(witnesses),
        "verified_witnesses": len(witnesses) - len(integrity_failures),
        "integrity_failures": integrity_failures,
        "frontier": frontier_rows,
        "best_overall_M_k": best_overall_m,
        "best_bv_gap": min(bv_gaps) if bv_gaps else None,
        "best_eh_gap": min(eh_gaps) if eh_gaps else None,
        "total_obstructions": len(obstructions),
        "obstruction_counts": sorted_counts,
        "recent_obstructions": recent,
    }


def _escape_md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_frontier_markdown(summary: dict[str, Any]) -> str:
    """Render a GFM report for the certified frontier and obstruction taxonomy."""
    lines: list[str] = [
        "# HL1 Certified Frontier & Obstruction Report",
        "",
        f"- **Generated:** `{summary.get('generated_at', '')}`",
        f"- **Certified Witnesses:** {summary.get('verified_witnesses', 0)} / {summary.get('total_witnesses', 0)} verified",
        (
            f"- **Best $M_k$:** `{summary['best_overall_M_k']:.6f}`"
            if summary.get("best_overall_M_k") is not None
            else "- **Best $M_k$:** `N/A`"
        ),
        (
            f"- **Best Implied BV Gap ($M_k > 4$):** `{summary['best_bv_gap']}`"
            if summary.get("best_bv_gap") is not None
            else "- **Best Implied BV Gap ($M_k > 4$):** `None`"
        ),
        (
            f"- **Best Implied EH Gap ($M_k > 2$):** `{summary['best_eh_gap']}`"
            if summary.get("best_eh_gap") is not None
            else "- **Best Implied EH Gap ($M_k > 2$):** `None`"
        ),
        f"- **Recorded Obstructions:** {summary.get('total_obstructions', 0)}",
        "",
        "## Certified $M_k$ / $H(k)$ Frontier",
        "",
    ]

    frontier_rows: list[dict[str, Any]] = summary.get("frontier", [])
    if not frontier_rows:
        lines.append("_No certified witnesses recorded yet._")
    else:
        lines.extend(
            [
                "| k | Best M_k | Exact M_k | Ansatz | Diameter H(k) | BV Gap (M_k > 4) | EH Gap (M_k > 2) | Witness ID |",
                "| ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in frontier_rows:
            diameter_str = str(row["diameter"]) if row.get("diameter") is not None else "—"
            bv_str = str(row["implied_gap_bv"]) if row.get("implied_gap_bv") is not None else "—"
            eh_str = str(row["implied_gap_eh"]) if row.get("implied_gap_eh") is not None else "—"
            lines.append(
                f"| {row['k']} | {row['M_k_float']:.6f} | `{_escape_md(row['M_k_exact'])}` "
                f"| `{_escape_md(row['ansatz_type'])}` | {diameter_str} | {bv_str} | {eh_str} "
                f"| `{_escape_md(row['witness_id'])}` |"
            )

    lines.extend(["", "## Obstruction Taxonomy", ""])
    obstruction_counts: dict[str, int] = summary.get("obstruction_counts", {})
    total_obs = int(summary.get("total_obstructions", 0))
    if not obstruction_counts:
        lines.append("_No obstructions recorded._")
    else:
        lines.extend(
            [
                "| Category | Count | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for category, count in obstruction_counts.items():
            share = (100.0 * count / total_obs) if total_obs > 0 else 0.0
            lines.append(f"| `{_escape_md(category)}` | {count} | {share:.1f}% |")

    recent: list[dict[str, Any]] = summary.get("recent_obstructions", [])
    if recent:
        lines.extend(
            [
                "",
                "## Recent Obstructions",
                "",
                "| Timestamp | Claim | Category | Obstruction |",
                "| --- | --- | --- | --- |",
            ]
        )
        for entry in recent:
            lines.append(
                f"| `{_escape_md(entry.get('timestamp', ''))}` "
                f"| `{_escape_md(entry.get('claim_name', ''))}` "
                f"| `{_escape_md(entry.get('category', ''))}` "
                f"| {_escape_md(entry.get('obstruction', ''))} |"
            )

    lines.append("")
    return "\n".join(lines)


def _render_mk_svg(frontier_rows: list[dict[str, Any]]) -> str:
    """Render an inline SVG scatter/line chart of M_k vs k with EH (y=2) and BV (y=4) lines."""
    width, height = 620, 300
    pad_l, pad_r, pad_t, pad_b = 58, 28, 24, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not frontier_rows:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
            f'aria-label="M_k versus k frontier chart">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'fill="#8b949e" font-size="14">No certified witnesses yet</text></svg>'
        )

    ks = [row["k"] for row in frontier_rows]
    ms = [row["M_k_float"] for row in frontier_rows]
    k_min, k_max = min(ks), max(ks)
    if k_min == k_max:
        k_min -= 1
        k_max += 1
    y_max = max(4.6, max(ms) * 1.12)
    y_min = 0.0

    def sx(k_val: float) -> float:
        return pad_l + (k_val - k_min) / (k_max - k_min) * plot_w

    def sy(m_val: float) -> float:
        return pad_t + (1.0 - (m_val - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="M_k versus k frontier chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    # Horizontal grid lines & Y axis ticks
    tick_count = 5
    for i in range(tick_count + 1):
        val = y_min + (y_max - y_min) * i / tick_count
        y = sy(val)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="#21262d" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#8b949e" font-size="11">{val:.1f}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#30363d" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#30363d" stroke-width="1.5"/>'
    )

    # EH threshold (y = 2) and BV threshold (y = 4)
    for thresh, color, label in (
        (2.0, "#f0883e", "EH threshold (y = 2)"),
        (4.0, "#3fb950", "BV threshold (y = 4)"),
    ):
        y_t = sy(thresh)
        parts.append(
            f'<line x1="{pad_l}" y1="{y_t:.1f}" x2="{width - pad_r}" y2="{y_t:.1f}" '
            f'stroke="{color}" stroke-width="1.5" stroke-dasharray="6,4"/>'
        )
        parts.append(
            f'<text x="{width - pad_r - 4}" y="{y_t - 5:.1f}" text-anchor="end" '
            f'fill="{color}" font-size="11" font-weight="600">{label}</text>'
        )

    # Polyline connecting frontier points
    if len(frontier_rows) > 1:
        pts = " ".join(f"{sx(r['k']):.1f},{sy(r['M_k_float']):.1f}" for r in frontier_rows)
        parts.append(
            f'<polyline fill="none" stroke="#58a6ff" stroke-width="2" points="{pts}"/>'
        )

    # Data points and X-axis tick labels
    for row in frontier_rows:
        cx = sx(row["k"])
        cy = sy(row["M_k_float"])
        if row["beats_bv_threshold"]:
            dot_color = "#3fb950"
        elif row["beats_eh_threshold"]:
            dot_color = "#f0883e"
        else:
            dot_color = "#58a6ff"
        tooltip = html.escape(
            f"k={row['k']} | M_k={row['M_k_float']:.6f} ({row['ansatz_type']}) | id={row['witness_id']}"
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{dot_color}" stroke="#0d1117" stroke-width="1.5">'
            f"<title>{tooltip}</title></circle>"
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - pad_b + 16}" text-anchor="middle" '
            f'fill="#8b949e" font-size="11">{row["k"]}</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
        f'fill="#c9d1d9" font-size="12">Tuple size k</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'fill="#c9d1d9" font-size="12" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">Best M_k</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _render_obstruction_svg(obstruction_counts: dict[str, int]) -> str:
    """Render an inline horizontal bar chart of obstruction counts by category."""
    width = 620
    if not obstruction_counts:
        height = 180
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
            f'aria-label="Obstruction taxonomy bar chart">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'fill="#8b949e" font-size="14">No obstructions recorded</text></svg>'
        )

    items = list(obstruction_counts.items())
    row_h = 34
    pad_l, pad_r, pad_t, pad_b = 180, 56, 20, 20
    height = max(160, pad_t + pad_b + len(items) * row_h)
    bar_max_w = width - pad_l - pad_r
    max_count = max(obstruction_counts.values())

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Obstruction taxonomy bar chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    for idx, (category, count) in enumerate(items):
        y = pad_t + idx * row_h
        bar_w = (count / max_count) * bar_max_w if max_count > 0 else 0.0
        label = html.escape(category if len(category) <= 24 else category[:21] + "...")
        parts.append(
            f'<text x="{pad_l - 10}" y="{y + 18}" text-anchor="end" '
            f'fill="#c9d1d9" font-size="12">{label}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 5}" width="{max(bar_w, 2.0):.1f}" height="18" '
            f'rx="4" fill="#f85149" opacity="0.85"><title>{html.escape(category)}: {count}</title></rect>'
        )
        parts.append(
            f'<text x="{pad_l + bar_w + 8:.1f}" y="{y + 18}" fill="#e6edf3" '
            f'font-size="12" font-weight="600">{count}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def render_frontier_html(
    summary: dict[str, Any],
    output_path: str | Path | None = None,
) -> str:
    """Render a self-contained single-file dark-mode HTML dashboard with inline SVG plots."""
    mk_svg = _render_mk_svg(summary.get("frontier", []))
    obs_svg = _render_obstruction_svg(summary.get("obstruction_counts", {}))

    best_m = (
        f"{summary['best_overall_M_k']:.6f}"
        if summary.get("best_overall_M_k") is not None
        else "N/A"
    )
    best_bv = str(summary["best_bv_gap"]) if summary.get("best_bv_gap") is not None else "None"
    best_eh = str(summary["best_eh_gap"]) if summary.get("best_eh_gap") is not None else "None"
    verified = f"{summary.get('verified_witnesses', 0)} / {summary.get('total_witnesses', 0)}"
    total_obs = str(summary.get("total_obstructions", 0))
    generated_at = html.escape(str(summary.get("generated_at", "")))

    frontier_rows_html: list[str] = []
    for row in summary.get("frontier", []):
        badge = (
            '<span class="badge badge-bv">BV &amp; EH</span>'
            if row["beats_bv_threshold"]
            else (
                '<span class="badge badge-eh">EH only</span>'
                if row["beats_eh_threshold"]
                else '<span class="badge badge-below">Below EH</span>'
            )
        )
        diam = str(row["diameter"]) if row.get("diameter") is not None else "&mdash;"
        bv_gap = str(row["implied_gap_bv"]) if row.get("implied_gap_bv") is not None else "&mdash;"
        eh_gap = str(row["implied_gap_eh"]) if row.get("implied_gap_eh") is not None else "&mdash;"
        frontier_rows_html.append(
            "<tr>"
            f"<td>{row['k']}</td>"
            f"<td><strong>{row['M_k_float']:.6f}</strong></td>"
            f"<td><code>{html.escape(str(row['M_k_exact']))}</code></td>"
            f"<td><code>{html.escape(str(row['ansatz_type']))}</code></td>"
            f"<td>{diam}</td>"
            f"<td>{bv_gap}</td>"
            f"<td>{eh_gap}</td>"
            f"<td>{badge}</td>"
            f"<td><code>{html.escape(str(row['witness_id']))}</code></td>"
            "</tr>"
        )

    if not frontier_rows_html:
        frontier_table_body = '<tr><td colspan="9" class="muted">No certified witnesses recorded yet.</td></tr>'
    else:
        frontier_table_body = "\n".join(frontier_rows_html)

    recent_rows_html: list[str] = []
    for entry in summary.get("recent_obstructions", []):
        recent_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(entry.get('timestamp', '')))}</code></td>"
            f"<td><code>{html.escape(str(entry.get('claim_name', '')))}</code></td>"
            f"<td><span class=\"badge badge-obs\">{html.escape(str(entry.get('category', '')))}</span></td>"
            f"<td>{html.escape(str(entry.get('obstruction', '')))}</td>"
            "</tr>"
        )

    if not recent_rows_html:
        recent_table_body = '<tr><td colspan="4" class="muted">No obstructions recorded.</td></tr>'
    else:
        recent_table_body = "\n".join(recent_rows_html)

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HL1 Certified Frontier Dashboard</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --blue: #58a6ff;
    --green: #3fb950;
    --amber: #f0883e;
    --red: #f85149;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
  }}
  h1 {{ margin: 0; font-size: 1.6rem; }}
  h2 {{ margin: 0 0 12px; font-size: 1.15rem; color: var(--text); }}
  .timestamp {{ color: var(--muted); font-size: 0.9rem; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--blue); }}
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
    margin-bottom: 24px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 20px;
  }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
  code {{
    background: #0d1117;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.85em;
  }}
  .muted {{ color: var(--muted); text-align: center; padding: 20px; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }}
  .badge-bv {{ background: rgba(63, 185, 80, 0.18); color: var(--green); }}
  .badge-eh {{ background: rgba(240, 136, 62, 0.18); color: var(--amber); }}
  .badge-below {{ background: rgba(88, 166, 255, 0.18); color: var(--blue); }}
  .badge-obs {{ background: rgba(248, 81, 73, 0.18); color: var(--red); }}
  .table-wrap {{ overflow-x: auto; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>HL1 Certified Frontier &amp; Obstruction Dashboard</h1>
    <div class="timestamp">Generated: {generated_at}</div>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Verified Witnesses</div><div class="kpi-value">{verified}</div></div>
    <div class="kpi"><div class="kpi-label">Best M_k</div><div class="kpi-value">{best_m}</div></div>
    <div class="kpi"><div class="kpi-label">Best BV Gap (M_k &gt; 4)</div><div class="kpi-value">{best_bv}</div></div>
    <div class="kpi"><div class="kpi-label">Best EH Gap (M_k &gt; 2)</div><div class="kpi-value">{best_eh}</div></div>
    <div class="kpi"><div class="kpi-label">Recorded Obstructions</div><div class="kpi-value">{total_obs}</div></div>
  </section>

  <section class="charts-grid">
    <div class="card">
      <h2>Certified M_k vs k Frontier</h2>
      {mk_svg}
    </div>
    <div class="card">
      <h2>Obstruction Taxonomy</h2>
      {obs_svg}
    </div>
  </section>

  <section class="card">
    <h2>Certified Witness Frontier</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>k</th>
            <th>Best M_k</th>
            <th>Exact M_k</th>
            <th>Ansatz</th>
            <th>Diameter H(k)</th>
            <th>BV Gap</th>
            <th>EH Gap</th>
            <th>Threshold</th>
            <th>Witness ID</th>
          </tr>
        </thead>
        <tbody>
          {frontier_table_body}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Recent Obstructions</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Timestamp</th>
            <th>Claim</th>
            <th>Category</th>
            <th>Obstruction</th>
          </tr>
        </thead>
        <tbody>
          {recent_table_body}
        </tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(document, encoding="utf-8")

    return document
