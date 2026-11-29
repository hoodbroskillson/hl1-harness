"""Phase 11 Workstream 4: Symbolic Exponent-Pair & Spectral/Kloosterman Deduction Engine.

Inspired by Tao-Trudgian-Yang's Analytic Number Theory Exponent Database (ANTEDB).

Implements:
1. Exact rational exponent-pair algebra (`ExponentPair`, `DerivationStep`, `ExponentPairEngine`)
   over Q^2 using `fractions.Fraction`, with exact van der Corput A-process (Weyl differencing),
   B-process (Poisson summation), and rational convex combination / interpolation, preserving
   full replayable derivation provenance.
2. Exact literature axiom base (`BASE_EXPONENT_PAIRS`):
   - trivial: (0, 1)
   - van_der_corput_B: (1/2, 1/2)
   - Bombieri_Iwaniec_1986: (9/56, 37/56)
   - Huxley_2005: (32/205, 269/410)
   - Bourgain_2017: (13/84, 55/84)
3. Exact BFS + lower-left convex Pareto-hull deduction (`generate_pareto_hull(max_depth=4)`)
   retaining the shortest derivation word for every Pareto-optimal exponent pair.
4. Exact analytic number theory implications & Z3-verified composite spectral/Kloosterman
   deduction (`verify_composite_regime`, `check_bound_claim`, `run_deduction`):
   - Riemann zeta critical-line growth: mu(1/2) <= (k + l - 1/2) / 2
   - Dirichlet divisor problem exponent: Delta_div <= (k + l) / (2k + 2)
     (Graham & Kolesnik, Theorem 4.2, exact for all 0 <= k <= 1/2 <= l <= 1)
   - Ingham (1937) zero-density bridge: A(sigma) <= 2 + 4 * mu(1/2)
   - Short-interval prime gap exponent: theta_short = 1 - 1 / A
   - Z3-verified composition with Deshouillers-Iwaniec spectral large sieve (Kim-Sarnak 7/64
     or Selberg 0) and BFI / Deligne-Kloosterman Type I/II/III bilinear/trilinear regions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import z3

from hl1_harness.exponent_checker import parse_constraint

# Spectral gap parameter theta_spec in Deshouillers-Iwaniec spectral large sieve.
SPECTRAL_ASSUMPTIONS: dict[str, Fraction] = {
    "kim_sarnak": Fraction(7, 64),  # Unconditional Kim-Sarnak (2003) bound
    "selberg": Fraction(0, 1),  # Selberg Eigenvalue Conjecture (Ramanujan-Petersson)
    "luo_rudnick_sarnak": Fraction(7, 64),  # Alias for modern unconditional bound
}


def _to_fraction(value: Fraction | int | str | float) -> Fraction:
    """Convert an int, str, float, or Fraction into an exact Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, str):
        return Fraction(value.strip())
    return Fraction(value).limit_denominator(10**9)


def _frac_str(val: Fraction) -> str:
    """Format a Fraction as 'p/q' (or 'p' if denominator is 1)."""
    return f"{val.numerator}" if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _z3_real_val(val: Fraction) -> z3.RatNumRef:
    """Convert a Python Fraction to an exact Z3 rational literal."""
    return z3.Q(val.numerator, val.denominator)


def _z3_val_to_fraction(val: Any) -> Fraction | None:
    """Convert a Z3 numeric value (rational, int, or epsilon-shifted) to an exact Fraction."""
    if isinstance(val, z3.RatNumRef):
        return Fraction(val.numerator_as_long(), val.denominator_as_long())
    if isinstance(val, z3.IntNumRef):
        return Fraction(val.as_long(), 1)
    text = str(val)
    if "oo" in text:
        return None
    if "epsilon" in text and isinstance(val, z3.ArithRef):
        eps = z3.Real("epsilon")
        cleaned = z3.simplify(z3.substitute(val, (eps, z3.RealVal(0))))
        if isinstance(cleaned, z3.RatNumRef):
            return Fraction(cleaned.numerator_as_long(), cleaned.denominator_as_long())
        if isinstance(cleaned, z3.IntNumRef):
            return Fraction(cleaned.as_long(), 1)
        try:
            return Fraction(str(cleaned))
        except ValueError:
            return None
    try:
        return Fraction(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class DerivationStep:
    """Single verified step in an exponent-pair derivation DAG."""

    op: str  # "axiom" | "A" | "B" | "convex"
    label: str
    inputs: tuple[tuple[Fraction, Fraction], ...]
    output: tuple[Fraction, Fraction]
    weight: Fraction | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "label": self.label,
            "inputs": [[_frac_str(k), _frac_str(l)] for k, l in self.inputs],
            "output": [_frac_str(self.output[0]), _frac_str(self.output[1])],
            "weight": _frac_str(self.weight) if self.weight is not None else None,
        }


@dataclass
class ExponentPair:
    """Exact rational exponent pair (k, l) in Q^2 with full derivation provenance.

    Valid exponent pairs satisfy 0 <= k <= 1/2 <= l <= 1.
    """

    k: Fraction
    l: Fraction
    name: str
    derivation: list[DerivationStep] = field(default_factory=list)
    citation: str = ""

    def __post_init__(self) -> None:
        self.k = _to_fraction(self.k)
        self.l = _to_fraction(self.l)
        half = Fraction(1, 2)
        if not (Fraction(0) <= self.k <= half <= self.l <= Fraction(1)):
            raise ValueError(
                f"Invalid exponent pair ({self.k}, {self.l}): "
                "must satisfy 0 <= k <= 1/2 <= l <= 1."
            )
        if not self.derivation:
            self.derivation = [
                DerivationStep(
                    op="axiom",
                    label=self.name,
                    inputs=(),
                    output=(self.k, self.l),
                )
            ]

    @property
    def coords(self) -> tuple[Fraction, Fraction]:
        return (self.k, self.l)

    @property
    def depth(self) -> int:
        """Number of process applications (non-axiom steps) in the derivation."""
        return sum(1 for step in self.derivation if step.op != "axiom")

    @property
    def word(self) -> str:
        """Compact canonical derivation word (e.g. 'BA', 'AB(trivial)', 'A(Bourgain_2017)')."""
        return self.name

    @property
    def mu_half_bound(self) -> Fraction:
        """Exact implied Riemann zeta growth exponent bound on the critical line.

        Textbook formula (Titchmarsh §5.18, Graham-Kolesnik):
            mu(1/2) <= (k + l - 1/2) / 2.
        """
        return (self.k + self.l - Fraction(1, 2)) / 2

    @property
    def divisor_delta_bound(self) -> Fraction:
        """Exact implied Dirichlet divisor problem exponent bound Delta_div.

        Textbook formula (Graham & Kolesnik, Theorem 4.2):
            Delta_div <= (k + l) / (2k + 2).
        For every exponent pair 0 <= k <= 1/2 <= l <= 1, optimizing the Fourier
        truncation parameter H(N) per dyadic scale N <= x^{1/2} yields error
        x^{k/(k+1)} N^{(l-k)/(k+1)}, which is increasing in N (since l >= k)
        and maximized at N = x^{1/2}, giving exponent (k + l) / (2k + 2).
        """
        return (self.k + self.l) / (2 * self.k + 2)

    @property
    def zero_density_A_bound(self) -> Fraction:
        """Exact implied Ingham (1937) zero-density exponent A(sigma) <= 2 + 4 * mu(1/2)."""
        return Fraction(2) + 4 * self.mu_half_bound

    @property
    def short_interval_theta_bound(self) -> Fraction:
        """Exact implied short-interval prime gap exponent theta = 1 - 1 / A."""
        a_bound = self.zero_density_A_bound
        return Fraction(1) - Fraction(1, 1) / a_bound

    def mu_sigma_bound(self, sigma: Fraction | str | float) -> Fraction:
        """Phragmen-Lindelof convexity bound mu(sigma) <= 2*(1 - sigma)*mu(1/2) for sigma in [1/2, 1]."""
        s = _to_fraction(sigma)
        if not (Fraction(1, 2) <= s <= Fraction(1)):
            raise ValueError(f"sigma={s} must lie in [1/2, 1].")
        return 2 * (Fraction(1) - s) * self.mu_half_bound

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "k": _frac_str(self.k),
            "l": _frac_str(self.l),
            "k_float": float(self.k),
            "l_float": float(self.l),
            "depth": self.depth,
            "citation": self.citation,
            "mu_half_bound": _frac_str(self.mu_half_bound),
            "mu_half_float": float(self.mu_half_bound),
            "divisor_delta_bound": _frac_str(self.divisor_delta_bound),
            "divisor_delta_float": float(self.divisor_delta_bound),
            "zero_density_A_bound": _frac_str(self.zero_density_A_bound),
            "short_interval_theta_bound": _frac_str(self.short_interval_theta_bound),
            "derivation": [step.to_dict() for step in self.derivation],
        }


def _compose_process_word(op: str, pair: ExponentPair) -> str:
    """Format a clean derivation word when applying A or B to `pair`."""
    if pair.depth == 0:
        return f"{op}({pair.name})"
    # If pair.name already looks like 'OPS(base)', prepend op cleanly: 'A(B(base))' -> 'AB(base)'
    if "(" in pair.name and pair.name.endswith(")") and not pair.name.startswith("conv("):
        prefix, rest = pair.name.split("(", 1)
        if all(ch in ("A", "B") for ch in prefix):
            return f"{op}{prefix}({rest}"
    return f"{op}({pair.name})"


def apply_A(pair: ExponentPair) -> ExponentPair:
    """Apply the van der Corput A-process (Weyl differencing).

    A(k, l) = (k / (2k + 2), (k + l + 1) / (2k + 2)).
    """
    denom = 2 * pair.k + 2
    new_k = pair.k / denom
    new_l = (pair.k + pair.l + 1) / denom
    step = DerivationStep(
        op="A",
        label="A",
        inputs=(pair.coords,),
        output=(new_k, new_l),
    )
    return ExponentPair(
        k=new_k,
        l=new_l,
        name=_compose_process_word("A", pair),
        derivation=[*pair.derivation, step],
        citation=pair.citation,
    )


def apply_B(pair: ExponentPair) -> ExponentPair:
    """Apply the van der Corput B-process (Poisson summation).

    B(k, l) = (l - 1/2, k + 1/2).
    """
    half = Fraction(1, 2)
    new_k = pair.l - half
    new_l = pair.k + half
    step = DerivationStep(
        op="B",
        label="B",
        inputs=(pair.coords,),
        output=(new_k, new_l),
    )
    return ExponentPair(
        k=new_k,
        l=new_l,
        name=_compose_process_word("B", pair),
        derivation=[*pair.derivation, step],
        citation=pair.citation,
    )


def convex_combine(
    p1: ExponentPair,
    p2: ExponentPair,
    lam: Fraction | int | str | float,
) -> ExponentPair:
    """Exact rational convex combination lambda * p1 + (1 - lambda) * p2 for lambda in [0, 1]."""
    w = _to_fraction(lam)
    if not (Fraction(0) <= w <= Fraction(1)):
        raise ValueError(f"Convex weight lambda={w} must lie in [0, 1].")
    new_k = w * p1.k + (Fraction(1) - w) * p2.k
    new_l = w * p1.l + (Fraction(1) - w) * p2.l
    # Merge derivations without duplicating identical steps
    merged: list[DerivationStep] = list(p1.derivation)
    seen = set(merged)
    for st in p2.derivation:
        if st not in seen:
            merged.append(st)
            seen.add(st)
    step = DerivationStep(
        op="convex",
        label=f"convex({_frac_str(w)})",
        inputs=(p1.coords, p2.coords),
        output=(new_k, new_l),
        weight=w,
    )
    merged.append(step)
    return ExponentPair(
        k=new_k,
        l=new_l,
        name=f"conv({_frac_str(w)}; {p1.name}, {p2.name})",
        derivation=merged,
        citation="; ".join(c for c in (p1.citation, p2.citation) if c),
    )


# Verified literature axiom base for exponent pairs (exact rationals).
BASE_EXPONENT_PAIRS: dict[str, ExponentPair] = {
    "trivial": ExponentPair(
        k=Fraction(0, 1),
        l=Fraction(1, 1),
        name="trivial",
        citation="Trivial bound |S| <= N = M^0 N^1",
    ),
    "van_der_corput_B": ExponentPair(
        k=Fraction(1, 2),
        l=Fraction(1, 2),
        name="van_der_corput_B",
        citation="J. G. van der Corput (1922), Math. Ann. 87, B(0, 1)",
    ),
    "Bombieri_Iwaniec_1986": ExponentPair(
        k=Fraction(9, 56),
        l=Fraction(37, 56),
        name="Bombieri_Iwaniec_1986",
        citation="E. Bombieri & H. Iwaniec (1986), Ann. Scuola Norm. Sup. Pisa 13, 449-472",
    ),
    "Huxley_2005": ExponentPair(
        k=Fraction(32, 205),
        l=Fraction(269, 410),
        name="Huxley_2005",
        citation="M. N. Huxley (2005), Proc. London Math. Soc. 90, 1-41",
    ),
    "Bourgain_2017": ExponentPair(
        k=Fraction(13, 84),
        l=Fraction(55, 84),
        name="Bourgain_2017",
        citation="J. Bourgain (2017), J. Amer. Math. Soc. 30, 205-224",
    ),
}


def verify_derivation(
    pair: ExponentPair,
    base_pairs: dict[str, ExponentPair] | None = None,
) -> bool:
    """Replay `pair.derivation` from base axioms and verify exact rational equality."""
    axioms = base_pairs if base_pairs is not None else BASE_EXPONENT_PAIRS
    if not pair.derivation:
        return False

    available: set[tuple[Fraction, Fraction]] = set()
    for step in pair.derivation:
        if step.op == "axiom":
            base = axioms.get(step.label)
            if base is None or base.coords != step.output:
                return False
            available.add(step.output)
        elif step.op == "A":
            if len(step.inputs) != 1 or step.inputs[0] not in available:
                return False
            k, l = step.inputs[0]
            expected = (k / (2 * k + 2), (k + l + 1) / (2 * k + 2))
            if step.output != expected:
                return False
            available.add(step.output)
        elif step.op == "B":
            if len(step.inputs) != 1 or step.inputs[0] not in available:
                return False
            k, l = step.inputs[0]
            expected = (l - Fraction(1, 2), k + Fraction(1, 2))
            if step.output != expected:
                return False
            available.add(step.output)
        elif step.op == "convex":
            if len(step.inputs) != 2 or step.weight is None:
                return False
            if step.inputs[0] not in available or step.inputs[1] not in available:
                return False
            w = step.weight
            if not (Fraction(0) <= w <= Fraction(1)):
                return False
            (k1, l1), (k2, l2) = step.inputs
            expected = (
                w * k1 + (Fraction(1) - w) * k2,
                w * l1 + (Fraction(1) - w) * l2,
            )
            if step.output != expected:
                return False
            available.add(step.output)
        else:
            return False

    return pair.derivation[-1].output == pair.coords


def _cross_2d(
    o: tuple[Fraction, Fraction],
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
) -> Fraction:
    """Exact 2D cross product (a - o) x (b - o) over Q."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _lower_left_convex_hull(pairs: list[ExponentPair]) -> list[ExponentPair]:
    """Compute the exact lower-left Pareto convex hull of exponent pairs in Q^2.

    Every returned point is an extreme vertex of the convex hull of
    {(k, l) + R_{>=0}^2}, sorted by strictly increasing k and strictly decreasing l.
    """
    if not pairs:
        return []

    # For each distinct k, keep only the pair with minimal l (breaking ties by shortest depth, then name).
    best_by_k: dict[Fraction, ExponentPair] = {}
    for p in pairs:
        existing = best_by_k.get(p.k)
        if existing is None or (p.l, p.depth, p.name) < (existing.l, existing.depth, existing.name):
            best_by_k[p.k] = p

    sorted_pts = [best_by_k[k] for k in sorted(best_by_k)]

    # Andrew's monotone chain for the lower convex hull.
    hull: list[ExponentPair] = []
    for p in sorted_pts:
        while len(hull) >= 2 and _cross_2d(hull[-2].coords, hull[-1].coords, p.coords) <= 0:
            hull.pop()
        hull.append(p)

    # Trim any right-tail points where l is non-decreasing (dominated by an earlier point with smaller k, l).
    pareto_hull: list[ExponentPair] = []
    for p in hull:
        if not pareto_hull or p.l < pareto_hull[-1].l:
            pareto_hull.append(p)
    return pareto_hull


@dataclass
class CompositeZ3Result:
    """Result of Z3-verified composite exponent-pair + spectral/Kloosterman deduction."""

    pair_name: str
    feasible: bool
    status: str  # "sat" | "unsat" | "unknown"
    spectral_assumption: str
    assume_rh: bool
    optimal_theta_ap: Fraction | None
    proved_mu_half: Fraction
    proved_divisor_delta: Fraction
    proved_zero_density_A: Fraction
    proved_short_interval_theta: Fraction
    witness: dict[str, Fraction] | None
    constraints_checked: list[str]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_name": self.pair_name,
            "feasible": self.feasible,
            "status": self.status,
            "spectral_assumption": self.spectral_assumption,
            "assume_rh": self.assume_rh,
            "optimal_theta_ap": (
                _frac_str(self.optimal_theta_ap) if self.optimal_theta_ap is not None else None
            ),
            "optimal_theta_ap_float": (
                float(self.optimal_theta_ap) if self.optimal_theta_ap is not None else None
            ),
            "proved_mu_half": _frac_str(self.proved_mu_half),
            "proved_divisor_delta": _frac_str(self.proved_divisor_delta),
            "proved_zero_density_A": _frac_str(self.proved_zero_density_A),
            "proved_short_interval_theta": _frac_str(self.proved_short_interval_theta),
            "witness": (
                {k: _frac_str(v) for k, v in self.witness.items()}
                if self.witness is not None
                else None
            ),
            "constraints_checked": list(self.constraints_checked),
            "diagnostics": list(self.diagnostics),
        }


@dataclass
class DeductionReport:
    """Full report from Pareto-hull exponent-pair deduction and Z3 verification."""

    max_depth: int
    base_axioms: list[str]
    total_discovered: int
    pareto_hull: list[ExponentPair]
    best_mu_half_pair: ExponentPair
    best_divisor_pair: ExponentPair
    all_derivations_verified: bool
    z3_verification: CompositeZ3Result

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "base_axioms": list(self.base_axioms),
            "total_discovered": self.total_discovered,
            "pareto_hull": [p.to_dict() for p in self.pareto_hull],
            "best_mu_half_pair": self.best_mu_half_pair.to_dict(),
            "best_divisor_pair": self.best_divisor_pair.to_dict(),
            "all_derivations_verified": self.all_derivations_verified,
            "z3_verification": self.z3_verification.to_dict(),
        }

    def render_markdown(self) -> str:
        """Render a clean GitHub-flavored Markdown report of the deduction."""
        lines: list[str] = [
            "# Symbolic Exponent-Pair & Spectral/Kloosterman Deduction Report",
            "",
            f"- **Max BFS Depth**: `{self.max_depth}`",
            f"- **Base Axioms**: {', '.join(f'`{a}`' for a in self.base_axioms)}",
            f"- **Total Distinct Pairs Discovered**: `{self.total_discovered}`",
            f"- **Pareto-Hull Vertices**: `{len(self.pareto_hull)}`",
            f"- **All Derivations Replay-Verified**: `{'PASS' if self.all_derivations_verified else 'FAIL'}`",
            "",
            "## Key Implied Bounds",
            "",
            (
                f"- **Best Zeta Critical-Line Bound** $\\mu(1/2)$: "
                f"`{_frac_str(self.best_mu_half_pair.mu_half_bound)}` "
                f"({float(self.best_mu_half_pair.mu_half_bound):.6f}) "
                f"from `{self.best_mu_half_pair.word}` "
                f"$({_frac_str(self.best_mu_half_pair.k)}, {_frac_str(self.best_mu_half_pair.l)})$"
            ),
            (
                f"- **Best Dirichlet Divisor Bound** $\\Delta_{{\\mathrm{{div}}}}$: "
                f"`{_frac_str(self.best_divisor_pair.divisor_delta_bound)}` "
                f"({float(self.best_divisor_pair.divisor_delta_bound):.6f}) "
                f"from `{self.best_divisor_pair.word}` "
                f"$({_frac_str(self.best_divisor_pair.k)}, {_frac_str(self.best_divisor_pair.l)})$"
            ),
            (
                f"- **Ingham Zero-Density Bridge** $A(\\sigma)$: "
                f"`{_frac_str(self.best_mu_half_pair.zero_density_A_bound)}` "
                f"({float(self.best_mu_half_pair.zero_density_A_bound):.6f})"
            ),
            "",
            "## Pareto-Optimal Lower Convex Hull",
            "",
            "| Derivation Word | $k$ | $\\ell$ | Depth | $\\mu(1/2) \\le$ | $\\Delta_{\\mathrm{div}} \\le$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for p in self.pareto_hull:
            lines.append(
                f"| `{p.word}` | `{_frac_str(p.k)}` | `{_frac_str(p.l)}` | "
                f"{p.depth} | `{_frac_str(p.mu_half_bound)}` ({float(p.mu_half_bound):.5f}) | "
                f"`{_frac_str(p.divisor_delta_bound)}` ({float(p.divisor_delta_bound):.5f}) |"
            )

        z = self.z3_verification
        theta_str = (
            f"`{_frac_str(z.optimal_theta_ap)}` ({float(z.optimal_theta_ap):.6f})"
            if z.optimal_theta_ap is not None
            else "`N/A`"
        )
        lines.extend(
            [
                "",
                "## Z3 Composite Spectral / Kloosterman Verification",
                "",
                f"- **Status**: `{z.status.upper()}` (`feasible={z.feasible}`)",
                f"- **Exponent Pair**: `{z.pair_name}`",
                f"- **Spectral Assumption**: `{z.spectral_assumption}`",
                f"- **RH / Lindelof Assumed**: `{z.assume_rh}`",
                f"- **Optimal AP Level of Distribution** $\\theta$: {theta_str}",
                f"- **Proved $\\mu(1/2)$ Upper Bound**: `{_frac_str(z.proved_mu_half)}`",
                f"- **Proved $\\Delta_{{\\mathrm{{div}}}}$ Upper Bound**: `{_frac_str(z.proved_divisor_delta)}`",
            ]
        )
        if z.diagnostics:
            lines.append("- **Diagnostics**:")
            for d in z.diagnostics:
                lines.append(f"  - {d}")
        return "\n".join(lines) + "\n"


class ExponentPairEngine:
    """Symbolic exact-rational exponent-pair and Z3 spectral/Kloosterman deduction engine."""

    def __init__(self, base_pairs: dict[str, ExponentPair] | None = None) -> None:
        self.base_pairs: dict[str, ExponentPair] = (
            dict(base_pairs) if base_pairs is not None else dict(BASE_EXPONENT_PAIRS)
        )
        self._last_discovered: dict[tuple[Fraction, Fraction], ExponentPair] = {}

    def apply_A(self, pair: ExponentPair) -> ExponentPair:
        return apply_A(pair)

    def apply_B(self, pair: ExponentPair) -> ExponentPair:
        return apply_B(pair)

    def convex_combine(
        self,
        p1: ExponentPair,
        p2: ExponentPair,
        lam: Fraction | int | str | float,
    ) -> ExponentPair:
        return convex_combine(p1, p2, lam)

    def verify_derivation(self, pair: ExponentPair) -> bool:
        return verify_derivation(pair, self.base_pairs)

    def generate_pareto_hull(self, max_depth: int = 4) -> list[ExponentPair]:
        """Run BFS applying A and B processes up to `max_depth` and return the exact lower convex hull.

        Retains the shortest derivation word for every distinct (k, l) discovered.
        """
        if max_depth < 0:
            raise ValueError("max_depth must be >= 0")

        best_by_coords: dict[tuple[Fraction, Fraction], ExponentPair] = {}
        queue: deque[tuple[ExponentPair, int]] = deque()

        for pair in self.base_pairs.values():
            existing = best_by_coords.get(pair.coords)
            if existing is None or (pair.depth, pair.name) < (existing.depth, existing.name):
                best_by_coords[pair.coords] = pair
                queue.append((pair, 0))

        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for nxt in (apply_A(current), apply_B(current)):
                existing = best_by_coords.get(nxt.coords)
                if existing is None or (nxt.depth, nxt.name) < (existing.depth, existing.name):
                    best_by_coords[nxt.coords] = nxt
                    queue.append((nxt, depth + 1))

        self._last_discovered = best_by_coords
        return _lower_left_convex_hull(list(best_by_coords.values()))

    def verify_composite_regime(
        self,
        pair: ExponentPair,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
        extra_constraints: list[str] | None = None,
    ) -> CompositeZ3Result:
        """Compose `pair` with Deshouillers-Iwaniec spectral large sieve & Deligne/Kloosterman axioms in Z3.

        Uses exact linear rational arithmetic (`z3.Optimize`) to check consistency and maximize
        the composite AP level of distribution `theta` subject to:
          - Exponent-pair implied zeta growth bound `mu_proved` (0 if `assume_rh` else `(k + l - 1/2)/2`),
          - Unconditional non-negativity `mu_half >= 0` and `mu_half <= mu_proved`,
          - Dirichlet divisor bound `delta_div >= 1/4` and `delta_div <= (k + l) / (2k + 2)`,
          - Ingham zero-density bridge `A_density >= 2` and `A_density <= 2 + 4 * mu_proved`,
          - Deshouillers-Iwaniec spectral large sieve parameter `theta_spec` (7/64 Kim-Sarnak or 0 Selberg),
          - BFI / Kloosterman Type I/II bilinear support window (`3*theta + alpha + theta_spec <= 2`,
            `4*theta - alpha <= 2`, `alpha + beta == 1`),
          - Deligne / Kloosterman Type III trilinear simplex (`alpha3 + beta3 + gamma3 == 1`,
            `0 < alpha3, beta3, gamma3 <= 1/2`, `theta + alpha3 <= 1`),
          - Any caller-supplied `extra_constraints` (e.g. testing impossible claims).
        """
        if spectral_assumption not in SPECTRAL_ASSUMPTIONS:
            raise ValueError(
                f"Unknown spectral_assumption {spectral_assumption!r}; "
                f"choose from {sorted(SPECTRAL_ASSUMPTIONS)}."
            )

        theta_spec_val = SPECTRAL_ASSUMPTIONS[spectral_assumption]
        proved_mu = Fraction(0) if assume_rh else pair.mu_half_bound
        proved_div = Fraction(1, 4) if assume_rh else pair.divisor_delta_bound
        proved_A = Fraction(2) if assume_rh else pair.zero_density_A_bound
        proved_short = Fraction(1) - Fraction(1, 1) / proved_A

        var_names = [
            "k",
            "l",
            "mu_proved",
            "mu_half",
            "delta_div",
            "A_density",
            "theta_spec",
            "theta",
            "delta",
            "alpha",
            "beta",
            "alpha3",
            "beta3",
            "gamma3",
        ]
        env: dict[str, z3.ArithRef] = {name: z3.Real(name) for name in var_names}

        base_constraints: list[str] = [
            f"k == {_frac_str(pair.k)}",
            f"l == {_frac_str(pair.l)}",
            f"mu_proved == {_frac_str(proved_mu)}",
            "mu_half >= 0",
            "mu_half <= mu_proved",
            "delta_div >= 1/4",
            f"delta_div <= {_frac_str(proved_div)}",
            "A_density >= 2",
            "A_density <= 2 + 4 * mu_proved",
            f"theta_spec == {_frac_str(theta_spec_val)}",
            # BFI + Deshouillers-Iwaniec bilinear Type I/II dispersion region
            "theta == 1/2 + delta",
            "delta >= 0",
            "alpha + beta == 1",
            "alpha > 0",
            "beta > 0",
            "3 * theta + alpha + theta_spec <= 2",
            "4 * theta - alpha <= 2",
            # Deligne / Kloosterman trilinear Type III simplex
            "alpha3 + beta3 + gamma3 == 1",
            "alpha3 > 0",
            "beta3 > 0",
            "gamma3 > 0",
            "alpha3 <= 1/2",
            "beta3 <= 1/2",
            "gamma3 <= 1/2",
            "theta + alpha3 <= 1",
        ]

        all_constraints = list(base_constraints)
        if extra_constraints:
            all_constraints.extend(extra_constraints)

        opt = z3.Optimize()
        for expr_str in all_constraints:
            opt.add(parse_constraint(expr_str, env))

        obj = opt.maximize(env["theta"])
        check_res = opt.check()
        diagnostics: list[str] = []

        if check_res == z3.sat:
            model = opt.model()
            opt_theta = _z3_val_to_fraction(opt.upper(obj))
            witness: dict[str, Fraction] = {}
            for name, sym in env.items():
                fval = _z3_val_to_fraction(model.eval(sym, model_completion=True))
                if fval is not None:
                    witness[name] = fval
            if opt_theta is not None:
                witness["theta"] = opt_theta
                witness["delta"] = opt_theta - Fraction(1, 2)
            diagnostics.append(
                f"Composite spectral ({spectral_assumption}) + exponent-pair regime is SAT; "
                f"optimal AP level theta = {_frac_str(opt_theta) if opt_theta is not None else 'N/A'}."
            )
            return CompositeZ3Result(
                pair_name=pair.word,
                feasible=True,
                status="sat",
                spectral_assumption=spectral_assumption,
                assume_rh=assume_rh,
                optimal_theta_ap=opt_theta,
                proved_mu_half=proved_mu,
                proved_divisor_delta=proved_div,
                proved_zero_density_A=proved_A,
                proved_short_interval_theta=proved_short,
                witness=witness,
                constraints_checked=all_constraints,
                diagnostics=diagnostics,
            )

        status_str = "unsat" if check_res == z3.unsat else "unknown"
        diagnostics.append(
            f"Composite constraints are {status_str.upper()} under pair '{pair.word}' "
            f"(assume_rh={assume_rh}, spectral={spectral_assumption})."
        )
        return CompositeZ3Result(
            pair_name=pair.word,
            feasible=False,
            status=status_str,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
            optimal_theta_ap=None,
            proved_mu_half=proved_mu,
            proved_divisor_delta=proved_div,
            proved_zero_density_A=proved_A,
            proved_short_interval_theta=proved_short,
            witness=None,
            constraints_checked=all_constraints,
            diagnostics=diagnostics,
        )

    def check_bound_claim(
        self,
        pair: ExponentPair,
        claimed_mu_half: Fraction | int | str | float,
        assume_rh: bool = False,
        spectral_assumption: str = "kim_sarnak",
    ) -> CompositeZ3Result:
        """Check in Z3 whether `mu(1/2) <= claimed_mu_half` is provable from `pair` (and `assume_rh`).

        A claimed provable upper bound C is consistent with the deduction axioms iff:
          - C >= 0 (impossible to have mu(1/2) < 0), AND
          - mu_proved <= C (the proved upper bound is at least as strong as the claim).
        For example:
          - claimed_mu_half = -1/100 -> UNSAT (violates mu(1/2) >= 0).
          - claimed_mu_half = 0 with assume_rh=False on Bourgain -> UNSAT (Lindelof not proved without RH).
          - claimed_mu_half = 0 with assume_rh=True -> SAT.
          - claimed_mu_half = 13/84 on Bourgain -> SAT.
        """
        target = _to_fraction(claimed_mu_half)
        target_str = _frac_str(target)
        return self.verify_composite_regime(
            pair=pair,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
            extra_constraints=[
                f"mu_half <= {target_str}",
                f"mu_proved <= {target_str}",
            ],
        )

    def run_deduction(
        self,
        max_depth: int = 4,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
    ) -> DeductionReport:
        """Run full Pareto-hull BFS deduction, replay-verify every hull vertex, and run Z3 verification."""
        hull = self.generate_pareto_hull(max_depth=max_depth)
        all_verified = all(self.verify_derivation(p) for p in hull)
        best_mu = min(hull, key=lambda p: (p.mu_half_bound, p.depth, p.name))
        best_div = min(hull, key=lambda p: (p.divisor_delta_bound, p.depth, p.name))
        z3_res = self.verify_composite_regime(
            pair=best_mu,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
        )
        return DeductionReport(
            max_depth=max_depth,
            base_axioms=list(self.base_pairs.keys()),
            total_discovered=len(self._last_discovered),
            pareto_hull=hull,
            best_mu_half_pair=best_mu,
            best_divisor_pair=best_div,
            all_derivations_verified=all_verified,
            z3_verification=z3_res,
        )
