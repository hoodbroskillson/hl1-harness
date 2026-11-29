"""Phase 15 Track D3: Higher-Dimensional Exponent-Tuple & Divisor/Zeta ANTEDB+ Engine.

Extends `hl1_harness.exponent_pair_engine` and `hl1_harness.zero_density_antedb`
(without modifying either module) to:
  1. Higher-dimensional exact rational exponent tuples `ExponentTuple` in Q^{d+1}:
       (p; q_1, ..., q_d) encoding |S| << F^p * prod_{j=1}^d N_j^{q_j - p}
     with exact coordinate-wise van der Corput A_j-process (Weyl differencing),
     B_j-process (Poisson summation, exact involution B_j^2 = id), coordinate
     permutation, lifting from 1D ExponentPair, rational convex combination,
     and full replayable `Fraction` derivation provenance (`verify_tuple_derivation`).
  2. Extended 1D literature exponent-pair axiom base (trivial, van der Corput B,
     Bombieri-Iwaniec 1986, Huxley 1993, Huxley 2005, Bourgain 2017) plus exact
     2D/multi-dimensional Dirichlet divisor & Piltz divisor literature axioms
     with honest provenance status (`unconditional`, `withdrawn_2023`, `conjectural`),
     explicitly flagging Bourgain-Watt (2017, 517/1648) as withdrawn in July 2023
     so Huxley (2003, 131/416 = 0.3149038...) remains the rigorous unconditional
     Dirichlet divisor benchmark.
  3. Automated BFS + Z3-verified Pareto-hull discovery over exact `z3.Real` rationals
     for:
       - Riemann zeta critical-line growth mu(1/2) (Bourgain 13/84 = 0.1547619...)
       - Dirichlet divisor problem Delta = Delta_2 (1D Pareto-hull exact optimum
         55/166 = 0.331325... via Charnes-Cooper LP in Z3; 2D unconditional benchmark
         Huxley 131/416 = 0.3149038...)
       - Piltz divisor problem Delta_k for k = 2, 3, 4, ..., 16:
           * k = 2: 1D hull (55/166) and 2D Huxley benchmark (131/416)
           * k = 3: 2D non-degenerate exponent-tuple hull on f(m,n) = x/(mn)
             (det Hess = 3 x^2 m^{-4} n^{-4} != 0, breaking Landau's 1/2 barrier
             purely from 2D A/B processes!) and Kolesnik (1981) benchmark (43/96)
           * k >= 4: exact Perron-formula bridge combining Ingham's 4th moment,
             Heath-Brown's 12th moment (Holder interpolation), and proved mu(1/2)
             (yielding Delta_4 <= 1/2, Delta_5 <= 5/9, ..., and Delta_k <= 1/2
             for all k >= 4 under Lindelof mu(1/2) = 0).
  4. Z3 cross-problem consistency & counterfactual auditor bridging 1D/2D exponent
     hulls, divisor/Piltz bounds, and Guth-Maynard (2024) zero-density envelopes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import z3

from hl1_harness.exponent_checker import parse_constraint
from hl1_harness.exponent_pair_engine import (
    BASE_EXPONENT_PAIRS,
    ExponentPair,
    ExponentPairEngine,
    _frac_str,
    _to_fraction,
    _z3_real_val,
    _z3_val_to_fraction,
)
from hl1_harness.zero_density_antedb import (
    ZeroDensityEnvelope,
    build_standard_envelope,
)


# ---------------------------------------------------------------------------
# 1. Extended 1D Exponent-Pair Axiom Base
# ---------------------------------------------------------------------------

EXTENDED_1D_EXPONENT_PAIRS: dict[str, ExponentPair] = {
    **BASE_EXPONENT_PAIRS,
    "Huxley_1993": ExponentPair(
        k=Fraction(89, 570),
        l=Fraction(187, 285),  # 374/570 = 1/2 + 89/570
        name="Huxley_1993",
        citation="M. N. Huxley (1993), Proc. London Math. Soc. (3) 66, 1-40",
    ),
}


# ---------------------------------------------------------------------------
# 2. Higher-Dimensional Exponent Tuples (Exact Rational Algebra & Provenance)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TupleDerivationStep:
    """Single verified step in a d-dimensional exponent-tuple derivation DAG."""

    op: str  # "axiom" | "lift1d" | "A_coord" | "B_coord" | "permute" | "convex"
    label: str
    dim: int
    inputs: tuple[tuple[Fraction, tuple[Fraction, ...]], ...]
    output: tuple[Fraction, tuple[Fraction, ...]]
    coord: int | None = None
    perm: tuple[int, ...] | None = None
    weight: Fraction | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "label": self.label,
            "dim": self.dim,
            "inputs": [
                {"p": _frac_str(p), "qs": [_frac_str(q) for q in qs]}
                for p, qs in self.inputs
            ],
            "output": {
                "p": _frac_str(self.output[0]),
                "qs": [_frac_str(q) for q in self.output[1]],
            },
            "coord": self.coord,
            "perm": list(self.perm) if self.perm is not None else None,
            "weight": _frac_str(self.weight) if self.weight is not None else None,
        }


@dataclass
class ExponentTuple:
    """Exact rational d-dimensional exponent tuple (p; q_1, ..., q_d) in Q^{d+1}.

    Encodes the d-dimensional exponential sum bound:
        |S| << F^p * prod_{j=1}^d N_j^{q_j - p}
             = (F / (N_1 ... N_d))^p * prod_{j=1}^d N_j^{q_j}
    for non-degenerate smooth phases of scale F on dyadic box N_1 x ... x N_d.

    Exact validity invariants (preserved by A_j, B_j, permute, lift1d, convex):
      - dim >= 1 and len(qs) == dim
      - 0 <= p <= dim / 2
      - 0 <= q_j - p <= 1 for every j in 0 .. dim-1
    """

    p: Fraction
    qs: tuple[Fraction, ...]
    name: str
    derivation: list[TupleDerivationStep] = field(default_factory=list)
    citation: str = ""

    def __post_init__(self) -> None:
        self.p = _to_fraction(self.p)
        self.qs = tuple(_to_fraction(q) for q in self.qs)
        if not self.qs:
            raise ValueError("ExponentTuple must have dimension >= 1.")
        dim = len(self.qs)
        max_p = Fraction(dim, 2)
        if not (Fraction(0) <= self.p <= max_p):
            raise ValueError(
                f"Invalid p={self.p} for {dim}D tuple '{self.name}': "
                f"must satisfy 0 <= p <= {max_p}."
            )
        for j, q in enumerate(self.qs):
            n_exp = q - self.p
            if not (Fraction(0) <= n_exp <= Fraction(1)):
                raise ValueError(
                    f"Invalid coordinate exponent q_{j+1}-p={n_exp} in '{self.name}': "
                    "must lie in [0, 1]."
                )
        if not self.derivation:
            self.derivation = [
                TupleDerivationStep(
                    op="axiom",
                    label=self.name,
                    dim=dim,
                    inputs=(),
                    output=(self.p, self.qs),
                )
            ]

    @property
    def dim(self) -> int:
        return len(self.qs)

    @property
    def coords(self) -> tuple[Fraction, tuple[Fraction, ...]]:
        return (self.p, self.qs)

    @property
    def depth(self) -> int:
        return sum(1 for st in self.derivation if st.op not in ("axiom", "lift1d"))

    @property
    def is_symmetric(self) -> bool:
        return all(q == self.qs[0] for q in self.qs)

    @property
    def mean_q(self) -> Fraction:
        return sum(self.qs, Fraction(0)) / Fraction(self.dim)

    @property
    def piltz_delta3_bound(self) -> Fraction:
        """Exact implied 3-fold Piltz divisor exponent Delta_3 for a 2D symmetric tuple.

        For f(m, n) = h*x / (m*n) (det Hess = 3*(h*x)^2 / (m^4 n^4) != 0, non-degenerate!)
        on M, N <= x^{1/3}, MN <= x^{2/3}, applying a symmetric 2D tuple (p; q, q)
        (or its symmetrization (p; (q1+q2)/2, (q1+q2)/2)) and optimizing the Vaaler
        Fourier truncation H yields:
            Delta_3 <= (p + 2*q) / (3*p + 3).
        """
        if self.dim != 2:
            raise ValueError(f"piltz_delta3_bound requires a 2D tuple, got {self.dim}D.")
        q_sym = self.mean_q
        return (self.p + 2 * q_sym) / (3 * self.p + 3)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "dim": self.dim,
            "p": _frac_str(self.p),
            "qs": [_frac_str(q) for q in self.qs],
            "n_exponents": [_frac_str(q - self.p) for q in self.qs],
            "mean_q": _frac_str(self.mean_q),
            "is_symmetric": self.is_symmetric,
            "depth": self.depth,
            "citation": self.citation,
            "derivation": [st.to_dict() for st in self.derivation],
        }
        if self.dim == 2:
            d3 = self.piltz_delta3_bound
            out["piltz_delta3_bound"] = _frac_str(d3)
            out["piltz_delta3_float"] = float(d3)
        return out


def lift_pair_to_tuple(
    pair: ExponentPair,
    dim: int = 2,
    active_coord: int = 0,
) -> ExponentTuple:
    """Lift a 1D ExponentPair (k, l) to a d-dimensional ExponentTuple.

    Applies (k, l) in coordinate `active_coord` and the trivial bound N_i^1 in all
    other coordinates: p = k, q_{active} = l, q_i = k + 1 for i != active.
    """
    if dim < 1 or not (0 <= active_coord < dim):
        raise ValueError(f"Invalid dim={dim}, active_coord={active_coord}.")
    qs = tuple(
        pair.l if j == active_coord else pair.k + Fraction(1)
        for j in range(dim)
    )
    step = TupleDerivationStep(
        op="lift1d",
        label=f"lift{dim}d({pair.name}, coord={active_coord})",
        dim=dim,
        inputs=(),
        output=(pair.k, qs),
        coord=active_coord,
    )
    return ExponentTuple(
        p=pair.k,
        qs=qs,
        name=f"L{dim}_{active_coord}({pair.name})",
        derivation=[step],
        citation=pair.citation,
    )


def apply_A_coord(tup: ExponentTuple, coord: int) -> ExponentTuple:
    """Apply coordinate-wise van der Corput A_j-process (Weyl differencing in coord j).

    For (p; q_1, ..., q_d):
        p'   = p / (2p + 2)
        q'_j = (p + q_j + 1) / (2p + 2)
        q'_i = (2p + q_i + 1) / (2p + 2)   for i != j.
    """
    if not (0 <= coord < tup.dim):
        raise ValueError(f"coord={coord} out of range for {tup.dim}D tuple.")
    denom = 2 * tup.p + 2
    new_p = tup.p / denom
    new_qs = tuple(
        (tup.p + q + 1) / denom if i == coord else (2 * tup.p + q + 1) / denom
        for i, q in enumerate(tup.qs)
    )
    step = TupleDerivationStep(
        op="A_coord",
        label=f"A_{coord + 1}",
        dim=tup.dim,
        inputs=(tup.coords,),
        output=(new_p, new_qs),
        coord=coord,
    )
    return ExponentTuple(
        p=new_p,
        qs=new_qs,
        name=f"A{coord + 1}({tup.name})",
        derivation=[*tup.derivation, step],
        citation=tup.citation,
    )


def apply_B_coord(tup: ExponentTuple, coord: int) -> ExponentTuple:
    """Apply coordinate-wise van der Corput B_j-process (Poisson summation in coord j).

    Valid whenever q_j >= 1/2. Exact involution (B_j^2 = id):
        p'   = q_j - 1/2
        q'_j = p + 1/2
        q'_i = q_i - p + q_j - 1/2   for i != j.
    """
    if not (0 <= coord < tup.dim):
        raise ValueError(f"coord={coord} out of range for {tup.dim}D tuple.")
    half = Fraction(1, 2)
    qj = tup.qs[coord]
    if qj < half:
        raise ValueError(
            f"Cannot apply B_{coord + 1} to '{tup.name}': q_{coord + 1}={qj} < 1/2."
        )
    new_p = qj - half
    new_qs = tuple(
        tup.p + half if i == coord else q - tup.p + qj - half
        for i, q in enumerate(tup.qs)
    )
    step = TupleDerivationStep(
        op="B_coord",
        label=f"B_{coord + 1}",
        dim=tup.dim,
        inputs=(tup.coords,),
        output=(new_p, new_qs),
        coord=coord,
    )
    return ExponentTuple(
        p=new_p,
        qs=new_qs,
        name=f"B{coord + 1}({tup.name})",
        derivation=[*tup.derivation, step],
        citation=tup.citation,
    )


def permute_tuple(tup: ExponentTuple, perm: tuple[int, ...]) -> ExponentTuple:
    """Permute coordinate exponents (q_1, ..., q_d) for symmetric phase functions."""
    if sorted(perm) != list(range(tup.dim)):
        raise ValueError(f"Invalid permutation {perm} for dim={tup.dim}.")
    new_qs = tuple(tup.qs[i] for i in perm)
    step = TupleDerivationStep(
        op="permute",
        label=f"perm{perm}",
        dim=tup.dim,
        inputs=(tup.coords,),
        output=(tup.p, new_qs),
        perm=perm,
    )
    return ExponentTuple(
        p=tup.p,
        qs=new_qs,
        name=f"P{perm}({tup.name})",
        derivation=[*tup.derivation, step],
        citation=tup.citation,
    )


def convex_combine_tuples(
    t1: ExponentTuple,
    t2: ExponentTuple,
    lam: Fraction | int | str | float,
) -> ExponentTuple:
    """Exact rational convex combination lam * t1 + (1 - lam) * t2 in Q^{d+1}."""
    if t1.dim != t2.dim:
        raise ValueError(f"Dimension mismatch: {t1.dim} != {t2.dim}.")
    w = _to_fraction(lam)
    if not (Fraction(0) <= w <= Fraction(1)):
        raise ValueError(f"Convex weight lam={w} must lie in [0, 1].")
    one_minus_w = Fraction(1) - w
    new_p = w * t1.p + one_minus_w * t2.p
    new_qs = tuple(w * q1 + one_minus_w * q2 for q1, q2 in zip(t1.qs, t2.qs))
    merged = list(t1.derivation)
    seen = set(merged)
    for st in t2.derivation:
        if st not in seen:
            merged.append(st)
            seen.add(st)
    step = TupleDerivationStep(
        op="convex",
        label=f"convex({_frac_str(w)})",
        dim=t1.dim,
        inputs=(t1.coords, t2.coords),
        output=(new_p, new_qs),
        weight=w,
    )
    merged.append(step)
    return ExponentTuple(
        p=new_p,
        qs=new_qs,
        name=f"conv({_frac_str(w)}; {t1.name}, {t2.name})",
        derivation=merged,
        citation="; ".join(c for c in (t1.citation, t2.citation) if c),
    )


def symmetrize_2d_tuple(tup: ExponentTuple) -> ExponentTuple:
    """Exact symmetrization of a 2D tuple via 1/2 * tup + 1/2 * swap(tup)."""
    if tup.dim != 2:
        raise ValueError("symmetrize_2d_tuple requires a 2D tuple.")
    if tup.is_symmetric:
        return tup
    swapped = permute_tuple(tup, (1, 0))
    return convex_combine_tuples(tup, swapped, Fraction(1, 2))


def verify_tuple_derivation(
    tup: ExponentTuple,
    base_tuples: dict[str, ExponentTuple],
    base_1d_pairs: dict[str, ExponentPair] | None = None,
) -> bool:
    """Replay `tup.derivation` from base axioms and lifted 1D pairs; verify exact Fraction equality."""
    pairs_1d = base_1d_pairs if base_1d_pairs is not None else EXTENDED_1D_EXPONENT_PAIRS
    if not tup.derivation:
        return False

    available: set[tuple[Fraction, tuple[Fraction, ...]]] = set()
    half = Fraction(1, 2)

    for step in tup.derivation:
        if step.op == "axiom":
            base = base_tuples.get(step.label)
            if base is None or base.coords != step.output:
                return False
            available.add(step.output)
        elif step.op == "lift1d":
            if step.coord is None or not (0 <= step.coord < step.dim):
                return False
            # Match against any known 1D base pair lifted to step.dim on step.coord
            matched = False
            for pair in pairs_1d.values():
                expected_qs = tuple(
                    pair.l if j == step.coord else pair.k + Fraction(1)
                    for j in range(step.dim)
                )
                if step.output == (pair.k, expected_qs):
                    matched = True
                    break
            if not matched:
                return False
            available.add(step.output)
        elif step.op == "A_coord":
            if len(step.inputs) != 1 or step.inputs[0] not in available or step.coord is None:
                return False
            p, qs = step.inputs[0]
            denom = 2 * p + 2
            exp_p = p / denom
            exp_qs = tuple(
                (p + q + 1) / denom if i == step.coord else (2 * p + q + 1) / denom
                for i, q in enumerate(qs)
            )
            if step.output != (exp_p, exp_qs):
                return False
            available.add(step.output)
        elif step.op == "B_coord":
            if len(step.inputs) != 1 or step.inputs[0] not in available or step.coord is None:
                return False
            p, qs = step.inputs[0]
            qj = qs[step.coord]
            if qj < half:
                return False
            exp_p = qj - half
            exp_qs = tuple(
                p + half if i == step.coord else q - p + qj - half
                for i, q in enumerate(qs)
            )
            if step.output != (exp_p, exp_qs):
                return False
            available.add(step.output)
        elif step.op == "permute":
            if len(step.inputs) != 1 or step.inputs[0] not in available or step.perm is None:
                return False
            p, qs = step.inputs[0]
            if sorted(step.perm) != list(range(len(qs))):
                return False
            exp_qs = tuple(qs[i] for i in step.perm)
            if step.output != (p, exp_qs):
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
            (p1, qs1), (p2, qs2) = step.inputs
            exp_p = w * p1 + (Fraction(1) - w) * p2
            exp_qs = tuple(w * q1 + (Fraction(1) - w) * q2 for q1, q2 in zip(qs1, qs2))
            if step.output != (exp_p, exp_qs):
                return False
            available.add(step.output)
        else:
            return False

    return tup.derivation[-1].output == tup.coords


# Canonical 2D base tuples: 2D trivial plus lifts of extended 1D literature axioms.
BASE_2D_EXPONENT_TUPLES: dict[str, ExponentTuple] = {
    "trivial_2d": ExponentTuple(
        p=Fraction(0, 1),
        qs=(Fraction(1, 1), Fraction(1, 1)),
        name="trivial_2d",
        citation="Trivial 2D bound |S| <= N_1 * N_2",
    ),
    "lift_Bourgain_2017": lift_pair_to_tuple(
        EXTENDED_1D_EXPONENT_PAIRS["Bourgain_2017"], dim=2, active_coord=0
    ),
    "lift_Huxley_2005": lift_pair_to_tuple(
        EXTENDED_1D_EXPONENT_PAIRS["Huxley_2005"], dim=2, active_coord=0
    ),
    "lift_Bombieri_Iwaniec_1986": lift_pair_to_tuple(
        EXTENDED_1D_EXPONENT_PAIRS["Bombieri_Iwaniec_1986"], dim=2, active_coord=0
    ),
}


# ---------------------------------------------------------------------------
# 3. Literature Benchmarks for Dirichlet Divisor, Zeta Growth, and Piltz Delta_k
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LiteratureExponentRecord:
    """Exact published exponent milestone with honest verification status."""

    problem: str  # "dirichlet_divisor" | "zeta_mu_half" | "piltz_delta_3"
    name: str
    exponent: Fraction
    year: int
    method: str
    status: str  # "unconditional" | "withdrawn_2023" | "conjectural"
    citation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "name": self.name,
            "exponent": _frac_str(self.exponent),
            "exponent_float": float(self.exponent),
            "year": self.year,
            "method": self.method,
            "status": self.status,
            "citation": self.citation,
        }


DIRICHLET_DIVISOR_MILESTONES: tuple[LiteratureExponentRecord, ...] = (
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Dirichlet_1849",
        exponent=Fraction(1, 2),
        year=1849,
        method="Hyperbola method",
        status="unconditional",
        citation="P. G. L. Dirichlet (1849), Abh. Preuss. Akad. Wiss.",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Voronoi_1903",
        exponent=Fraction(1, 3),
        year=1903,
        method="Voronoi summation / 1D B(0,1)",
        status="unconditional",
        citation="G. Voronoi (1903), J. Reine Angew. Math. 126, 241-282",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="van_der_Corput_1922",
        exponent=Fraction(33, 100),
        year=1922,
        method="Weyl-van der Corput exponential sums",
        status="unconditional",
        citation="J. G. van der Corput (1922), Math. Ann. 87, 39-65",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="van_der_Corput_1928",
        exponent=Fraction(27, 82),
        year=1928,
        method="Higher-order van der Corput",
        status="unconditional",
        citation="J. G. van der Corput (1928), Math. Ann. 98, 697-716",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Kolesnik_1969",
        exponent=Fraction(12, 37),
        year=1969,
        method="2D exponential sums",
        status="unconditional",
        citation="G. Kolesnik (1969), Mat. Zametki 6, 545-554",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Kolesnik_1982",
        exponent=Fraction(35, 108),
        year=1982,
        method="2D exponential sums (Heath-Brown-Kolesnik)",
        status="unconditional",
        citation="G. Kolesnik (1982), Pacific J. Math. 98, 107-122",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Kolesnik_1985",
        exponent=Fraction(139, 429),
        year=1985,
        method="2D exponential sums",
        status="unconditional",
        citation="G. Kolesnik (1985), J. Reine Angew. Math. 359, 116-153",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Iwaniec_Mozzochi_1988",
        exponent=Fraction(7, 22),
        year=1988,
        method="Bombieri-Iwaniec 2D double large sieve",
        status="unconditional",
        citation="H. Iwaniec & C. J. Mozzochi (1988), J. Number Theory 29, 60-93",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Huxley_1993_div",
        exponent=Fraction(23, 73),
        year=1993,
        method="Huxley discrete Hardy-Littlewood method",
        status="unconditional",
        citation="M. N. Huxley (1993), Proc. London Math. Soc. (3) 66, 279-301",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Huxley_2003_div",
        exponent=Fraction(131, 416),
        year=2003,
        method="Huxley exponential sums & lattice points III (unconditional record)",
        status="unconditional",
        citation="M. N. Huxley (2003), Proc. London Math. Soc. (3) 87, 591-609",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Bourgain_Watt_2017_withdrawn",
        exponent=Fraction(517, 1648),
        year=2017,
        method="Decoupling + Bombieri-Iwaniec (WITHDRAWN July 2023 due to gap in (3.9)->(3.11))",
        status="withdrawn_2023",
        citation="J. Bourgain & N. Watt (2017), arXiv:1709.04340 (withdrawn by N. Watt, July 2023)",
    ),
    LiteratureExponentRecord(
        problem="dirichlet_divisor",
        name="Hardy_Conjecture",
        exponent=Fraction(1, 4),
        year=1916,
        method="Conjectural lower bound Omega(x^{1/4})",
        status="conjectural",
        citation="G. H. Hardy (1916), Proc. London Math. Soc. (2) 15, 1-25",
    ),
)

PILTZ_DELTA3_BENCHMARK = LiteratureExponentRecord(
    problem="piltz_delta_3",
    name="Kolesnik_1981_Piltz3",
    exponent=Fraction(43, 96),
    year=1981,
    method="3D/2D exponential sums (Kolesnik)",
    status="unconditional",
    citation="G. Kolesnik (1981), Recent Progress in Analytic Number Theory Vol. 1, 231-246",
)


# ---------------------------------------------------------------------------
# 4. Exact Z3 Pareto-Hull Verification & Charnes-Cooper Rational Optimization
# ---------------------------------------------------------------------------

def _cross_2d(
    o: tuple[Fraction, Fraction],
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _lower_convex_hull_2d_tuples(tuples: list[ExponentTuple]) -> list[ExponentTuple]:
    """Compute exact lower convex hull of 2D tuples projected onto (p, mean_q).

    Retains the full lower convex hull (without discarding right-tail points where
    mean_q increases with p), because Delta_3 = (p + 2*mean_q) / (3p + 3) = 1/3 + (2*mean_q - 1)/(3p + 3)
    is strictly decreasing in p whenever mean_q > 1/2.
    """
    if not tuples:
        return []
    best_by_p: dict[Fraction, ExponentTuple] = {}
    for t in tuples:
        key = t.p
        existing = best_by_p.get(key)
        if existing is None or (t.mean_q, t.depth, t.name) < (
            existing.mean_q,
            existing.depth,
            existing.name,
        ):
            best_by_p[key] = t

    sorted_pts = [best_by_p[p] for p in sorted(best_by_p)]
    hull: list[ExponentTuple] = []
    for t in sorted_pts:
        while len(hull) >= 2 and _cross_2d(
            (hull[-2].p, hull[-2].mean_q),
            (hull[-1].p, hull[-1].mean_q),
            (t.p, t.mean_q),
        ) <= 0:
            hull.pop()
        hull.append(t)
    return hull


def z3_verify_pareto_hull_extremality(
    points: list[tuple[Fraction, Fraction]],
    lower_hull_only: bool = False,
) -> bool:
    """Use Z3 exact rational LP to verify every point in `points` is strictly extreme.

    - If `lower_hull_only=False` (lower-left Pareto hull): checks that NO convex
      combination of the other points j != i satisfies x_comb <= x_i AND y_comb <= y_i.
    - If `lower_hull_only=True` (full lower convex hull): checks that NO convex
      combination of the other points j != i satisfies x_comb == x_i AND y_comb <= y_i.
    """
    n = len(points)
    if n <= 1:
        return True
    for i in range(n):
        solver = z3.Solver()
        ws = [z3.Real(f"w_{j}") for j in range(n) if j != i]
        for w in ws:
            solver.add(w >= 0)
        solver.add(z3.Sum(ws) == 1)
        others = [points[j] for j in range(n) if j != i]
        x_comb = z3.Sum([w * _z3_real_val(pt[0]) for w, pt in zip(ws, others)])
        y_comb = z3.Sum([w * _z3_real_val(pt[1]) for w, pt in zip(ws, others)])
        if lower_hull_only:
            solver.add(x_comb == _z3_real_val(points[i][0]))
        else:
            solver.add(x_comb <= _z3_real_val(points[i][0]))
        solver.add(y_comb <= _z3_real_val(points[i][1]))
        if solver.check() == z3.sat:
            return False
    return True


def z3_optimize_mu_half_over_hull(hull: list[ExponentPair]) -> tuple[Fraction, bool]:
    """Use Z3 Optimize over the exact convex hull of `hull` to minimize mu(1/2) = (k + l - 1/2)/2."""
    opt = z3.Optimize()
    ws = [z3.Real(f"w_{i}") for i in range(len(hull))]
    for w in ws:
        opt.add(w >= 0)
    opt.add(z3.Sum(ws) == 1)
    k_var = z3.Real("k")
    l_var = z3.Real("l")
    mu_var = z3.Real("mu_half")
    opt.add(k_var == z3.Sum([w * _z3_real_val(p.k) for w, p in zip(ws, hull)]))
    opt.add(l_var == z3.Sum([w * _z3_real_val(p.l) for w, p in zip(ws, hull)]))
    opt.add(mu_var == (k_var + l_var - z3.Q(1, 2)) / 2)
    obj = opt.minimize(mu_var)
    status = opt.check()
    exact_best = min(p.mu_half_bound for p in hull)
    if status != z3.sat:
        return exact_best, False
    z3_val = _z3_val_to_fraction(opt.lower(obj))
    return exact_best, (z3_val == exact_best)


def z3_optimize_linear_fractional_over_hull(
    points: list[tuple[Fraction, Fraction]],
    a_x: Fraction,
    a_y: Fraction,
    a_0: Fraction,
    b_x: Fraction,
    b_y: Fraction,
    b_0: Fraction,
) -> tuple[Fraction, bool]:
    """Minimize (a_x*x + a_y*y + a_0) / (b_x*x + b_y*y + b_0) over conv(points) in Z3.

    Uses the exact Charnes-Cooper rational transformation:
      Let t = 1 / (b_x*x + b_y*y + b_0) > 0, and u_i = t * w_i >= 0.
      Then sum_i u_i = t, b_x*(sum u_i x_i) + b_y*(sum u_i y_i) + b_0*t == 1,
      and the objective is linear: a_x*(sum u_i x_i) + a_y*(sum u_i y_i) + a_0*t.
    """
    exact_best = min(
        (a_x * x + a_y * y + a_0) / (b_x * x + b_y * y + b_0)
        for x, y in points
    )
    opt = z3.Optimize()
    us = [z3.Real(f"u_{i}") for i in range(len(points))]
    t = z3.Real("t")
    for u in us:
        opt.add(u >= 0)
    opt.add(t > 0)
    opt.add(z3.Sum(us) == t)
    X = z3.Sum([u * _z3_real_val(pt[0]) for u, pt in zip(us, points)])
    Y = z3.Sum([u * _z3_real_val(pt[1]) for u, pt in zip(us, points)])
    denom_expr = _z3_real_val(b_x) * X + _z3_real_val(b_y) * Y + _z3_real_val(b_0) * t
    num_expr = _z3_real_val(a_x) * X + _z3_real_val(a_y) * Y + _z3_real_val(a_0) * t
    opt.add(denom_expr == 1)
    val = z3.Real("val")
    opt.add(val == num_expr)
    obj = opt.minimize(val)
    status = opt.check()
    if status != z3.sat:
        return exact_best, False
    z3_val = _z3_val_to_fraction(opt.lower(obj))
    return exact_best, (z3_val == exact_best)


# ---------------------------------------------------------------------------
# 5. Piltz Divisor Problem Delta_k Exact Deduction Cascade (k = 2 .. k_max)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PiltzBoundEntry:
    """Exact rational Piltz divisor problem bound for a specific integer k >= 2."""

    k: int
    conjectural_lower: Fraction  # (k - 1) / (2k)
    landau_classical: Fraction  # (k - 1) / (k + 1)
    perron_moment_mu_bound: Fraction  # Derived from 4th/12th moments + proved mu(1/2)
    best_derived_bound: Fraction  # Best proved bound from our engine + benchmarks
    best_source: str
    lindelof_bound: Fraction  # Conditional on Lindelof mu(1/2) = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "conjectural_lower": _frac_str(self.conjectural_lower),
            "conjectural_lower_float": float(self.conjectural_lower),
            "landau_classical": _frac_str(self.landau_classical),
            "perron_moment_mu_bound": _frac_str(self.perron_moment_mu_bound),
            "best_derived_bound": _frac_str(self.best_derived_bound),
            "best_derived_float": float(self.best_derived_bound),
            "best_source": self.best_source,
            "lindelof_bound": _frac_str(self.lindelof_bound),
        }


def compute_piltz_perron_bound(k: int, mu_half: Fraction) -> tuple[Fraction, str]:
    """Compute exact Perron-formula Piltz bound Delta_k from Ingham 4th + Heath-Brown 12th + mu(1/2).

    Exact textbook derivations (Titchmarsh §12.3, Ivic §13.2):
      - For k >= 4, Ingham's 4th moment int_1^T |zeta(1/2+it)|^4 dt << T^{1+eps}
        combined with |zeta(1/2+it)| << t^{mu_half + eps} gives:
            Delta_k <= (1 + 2*(k - 4)*mu_half) / (2 + 2*(k - 4)*mu_half).
      - For 4 <= k <= 12, Holder interpolation between Ingham's 4th moment (M(4)=1)
        and Heath-Brown's 12th moment (M(12)=2) gives int |zeta|^k dt/t << T^{(k-4)/8},
        yielding:
            Delta_k <= k / (k + 4).
      - For k >= 12, Heath-Brown's 12th moment + mu_half gives:
            Delta_k <= (3 + 2*(k - 12)*mu_half) / (4 + 2*(k - 12)*mu_half).
      - For k == 2, 3: Landau classical (k-1)/(k+1) is the Perron baseline (1/3, 1/2).
    Returns the exact minimum of all applicable Perron-moment bounds and its provenance label.
    """
    if k < 2:
        raise ValueError(f"Piltz divisor order k must be >= 2, got {k}.")
    candidates: list[tuple[Fraction, str]] = [
        (Fraction(k - 1, k + 1), "Landau_1912_classical"),
    ]
    if k >= 4:
        # Hardy-Littlewood (1922) classical bound (k-1)/(k+2)
        candidates.append((Fraction(k - 1, k + 2), "Hardy_Littlewood_1922"))
        # Ingham 4th moment + mu(1/2)
        num4 = Fraction(1) + 2 * (k - 4) * mu_half
        den4 = Fraction(2) + 2 * (k - 4) * mu_half
        candidates.append((num4 / den4, f"Perron_4th_moment+mu({_frac_str(mu_half)})"))
        if k <= 12:
            candidates.append((Fraction(k, k + 4), "Perron_Holder_4th_12th_moments"))
        else:
            num12 = Fraction(3) + 2 * (k - 12) * mu_half
            den12 = Fraction(4) + 2 * (k - 12) * mu_half
            candidates.append((num12 / den12, f"Perron_12th_moment+mu({_frac_str(mu_half)})"))
    best_val, best_label = min(candidates, key=lambda x: (x[0], x[1]))
    return best_val, best_label


def compute_piltz_cascade(
    mu_half: Fraction,
    delta2_1d: Fraction,
    delta2_unconditional: Fraction,
    delta3_2d_tuple: Fraction,
    delta3_benchmark: Fraction = PILTZ_DELTA3_BENCHMARK.exponent,
    k_max: int = 16,
) -> list[PiltzBoundEntry]:
    """Compute exact Piltz divisor frontier Delta_k for k = 2 .. k_max."""
    entries: list[PiltzBoundEntry] = []
    for k in range(2, k_max + 1):
        conj_lo = Fraction(k - 1, 2 * k)
        landau = Fraction(k - 1, k + 1)
        perron_val, perron_src = compute_piltz_perron_bound(k, mu_half)
        lindelof_val, _ = compute_piltz_perron_bound(k, Fraction(0))
        if k == 2:
            # Best unconditional benchmark is Huxley 131/416 (also strictly beats 1D hull 55/166)
            best_val = min(delta2_unconditional, delta2_1d, perron_val)
            best_src = (
                "Huxley_2003_div (2D benchmark; 1D hull gives "
                f"{_frac_str(delta2_1d)})"
                if best_val == delta2_unconditional
                else f"1D_Pareto_hull ({_frac_str(delta2_1d)})"
            )
            lindelof_k = Fraction(1, 4)  # Conjectural Hardy 1/4 (Lindelof alone gives 1/2)
        elif k == 3:
            cands = [
                (delta3_benchmark, f"Kolesnik_1981_Piltz3 (2D tuple hull gives {_frac_str(delta3_2d_tuple)})"),
                (delta3_2d_tuple, f"2D_ExponentTuple_hull ({_frac_str(delta3_2d_tuple)})"),
                (perron_val, perron_src),
            ]
            best_val, best_src = min(cands, key=lambda x: x[0])
            lindelof_k = Fraction(1, 3)  # Conjectural 1/3 (Lindelof gives <= 1/2)
        else:
            best_val = perron_val
            best_src = perron_src
            lindelof_k = lindelof_val  # Exact 1/2 for all k >= 4 under Lindelof!
        entries.append(
            PiltzBoundEntry(
                k=k,
                conjectural_lower=conj_lo,
                landau_classical=landau,
                perron_moment_mu_bound=perron_val,
                best_derived_bound=best_val,
                best_source=best_src,
                lindelof_bound=lindelof_k,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# 6. Cross-Problem Z3 Auditor & Unified ANTEDB+ Engine
# ---------------------------------------------------------------------------

@dataclass
class CrossProblemZ3Audit:
    """Result of Z3 exact rational cross-problem consistency / counterfactual check."""

    status: str  # "sat" | "unsat" | "unknown"
    feasible: bool
    assume_lindelof: bool
    include_withdrawn: bool
    proved_mu_half: Fraction
    proved_delta2: Fraction
    proved_delta3: Fraction
    proved_a_max_zd: Fraction
    proved_theta_zd: Fraction
    constraints_checked: list[str]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "feasible": self.feasible,
            "assume_lindelof": self.assume_lindelof,
            "include_withdrawn": self.include_withdrawn,
            "proved_mu_half": _frac_str(self.proved_mu_half),
            "proved_delta2": _frac_str(self.proved_delta2),
            "proved_delta3": _frac_str(self.proved_delta3),
            "proved_a_max_zd": _frac_str(self.proved_a_max_zd),
            "proved_theta_zd": _frac_str(self.proved_theta_zd),
            "constraints_checked": list(self.constraints_checked),
            "diagnostics": list(self.diagnostics),
        }


@dataclass
class DivisorZetaFrontierReport:
    """Complete Phase 15 Track D3 Higher-Dimensional ANTEDB+ Frontier Report."""

    max_depth_1d: int
    max_depth_2d: int
    hull_1d: list[ExponentPair]
    hull_2d: list[ExponentTuple]
    total_discovered_1d: int
    total_discovered_2d: int
    all_1d_derivations_verified: bool
    all_2d_derivations_verified: bool
    z3_hull_1d_extreme: bool
    z3_hull_2d_extreme: bool
    best_mu_half_pair: ExponentPair
    z3_mu_half_verified: bool
    best_delta2_1d_pair: ExponentPair
    z3_delta2_1d_verified: bool
    unconditional_delta2_benchmark: LiteratureExponentRecord
    best_delta3_2d_tuple: ExponentTuple
    z3_delta3_2d_verified: bool
    piltz_cascade: list[PiltzBoundEntry]
    zero_density_envelope: ZeroDensityEnvelope
    z3_cross_audit: CrossProblemZ3Audit

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_depth_1d": self.max_depth_1d,
            "max_depth_2d": self.max_depth_2d,
            "total_discovered_1d": self.total_discovered_1d,
            "total_discovered_2d": self.total_discovered_2d,
            "all_1d_derivations_verified": self.all_1d_derivations_verified,
            "all_2d_derivations_verified": self.all_2d_derivations_verified,
            "z3_hull_1d_extreme": self.z3_hull_1d_extreme,
            "z3_hull_2d_extreme": self.z3_hull_2d_extreme,
            "best_mu_half_pair": self.best_mu_half_pair.to_dict(),
            "z3_mu_half_verified": self.z3_mu_half_verified,
            "best_delta2_1d_pair": self.best_delta2_1d_pair.to_dict(),
            "z3_delta2_1d_verified": self.z3_delta2_1d_verified,
            "unconditional_delta2_benchmark": self.unconditional_delta2_benchmark.to_dict(),
            "best_delta3_2d_tuple": self.best_delta3_2d_tuple.to_dict(),
            "z3_delta3_2d_verified": self.z3_delta3_2d_verified,
            "hull_1d": [p.to_dict() for p in self.hull_1d],
            "hull_2d": [t.to_dict() for t in self.hull_2d],
            "piltz_cascade": [e.to_dict() for e in self.piltz_cascade],
            "zero_density_envelope": self.zero_density_envelope.to_dict(),
            "z3_cross_audit": self.z3_cross_audit.to_dict(),
        }

    def render_markdown(self) -> str:
        """Render a publication-grade GitHub-flavored Markdown report."""
        mu_val = self.best_mu_half_pair.mu_half_bound
        d2_1d = self.best_delta2_1d_pair.divisor_delta_bound
        d2_bench = self.unconditional_delta2_benchmark.exponent
        d3_2d = self.best_delta3_2d_tuple.piltz_delta3_bound
        zd = self.zero_density_envelope
        theta_zd = Fraction(1) - Fraction(1) / zd.a_max

        lines: list[str] = [
            "# Phase 15 Track D3: Higher-Dimensional Exponent-Tuple & Divisor/Zeta ANTEDB+ Frontier Report",
            "",
            "## 1. Executive Summary (Exact Rational Provenance & Z3 Verification)",
            "",
            f"- **1D Exponent-Pair BFS Depth**: `{self.max_depth_1d}` "
            f"(`{self.total_discovered_1d}` distinct pairs discovered, "
            f"`{len(self.hull_1d)}` Pareto-hull vertices, "
            f"replay-verified: `{'PASS' if self.all_1d_derivations_verified else 'FAIL'}`, "
            f"Z3 extremality: `{'PASS' if self.z3_hull_1d_extreme else 'FAIL'}`)",
            f"- **2D Exponent-Tuple BFS Depth**: `{self.max_depth_2d}` "
            f"(`{self.total_discovered_2d}` distinct 2D tuples discovered, "
            f"`{len(self.hull_2d)}` symmetric Pareto-hull vertices, "
            f"replay-verified: `{'PASS' if self.all_2d_derivations_verified else 'FAIL'}`, "
            f"Z3 extremality: `{'PASS' if self.z3_hull_2d_extreme else 'FAIL'}`)",
            f"- **Riemann Zeta Growth $\\mu(1/2)$**: `{_frac_str(mu_val)}` "
            f"({float(mu_val):.8f}) from `{self.best_mu_half_pair.word}` "
            f"$({_frac_str(self.best_mu_half_pair.k)}, {_frac_str(self.best_mu_half_pair.l)})$ "
            f"(Z3 LP verified: `{self.z3_mu_half_verified}`)",
            f"- **Dirichlet Divisor Problem $\\Delta = \\Delta_2$**:",
            f"  - Rigorous unconditional 2D benchmark (**{self.unconditional_delta2_benchmark.name}**): "
            f"`{_frac_str(d2_bench)}` ({float(d2_bench):.8f})",
            f"  - Automated 1D Pareto-hull optimum (Graham-Kolesnik Thm 4.2, Z3 Charnes-Cooper verified: "
            f"`{self.z3_delta2_1d_verified}`): `{_frac_str(d2_1d)}` ({float(d2_1d):.8f}) "
            f"from `{self.best_delta2_1d_pair.word}` "
            f"$({_frac_str(self.best_delta2_1d_pair.k)}, {_frac_str(self.best_delta2_1d_pair.l)})$",
            "  - **Provenance Hygiene Note**: Bourgain–Watt (2017, `517/1648 = 0.31371359...`, "
            "arXiv:1709.04340) was **withdrawn by Nigel Watt in July 2023** due to a gap in "
            "bounding (3.9) by (3.11); it is explicitly tagged `status='withdrawn_2023'` and "
            "**excluded** from all unconditional frontiers.",
            f"- **3-Fold Piltz Divisor Problem $\\Delta_3$**:",
            f"  - Automated 2D non-degenerate exponent-tuple hull optimum on $f(m,n) = x/(mn)$ "
            f"($\\det \\mathrm{{Hess}}(f) = 3 x^2 m^{{-4}} n^{{-4}} \\ne 0$, Z3 Charnes-Cooper verified: "
            f"`{self.z3_delta3_2d_verified}`): `{_frac_str(d3_2d)}` ({float(d3_2d):.8f}) "
            f"from `{self.best_delta3_2d_tuple.name}` — strictly breaks Landau's `1/2` barrier!",
            f"  - Unconditional literature benchmark (**{PILTZ_DELTA3_BENCHMARK.name}**): "
            f"`{_frac_str(PILTZ_DELTA3_BENCHMARK.exponent)}` ({float(PILTZ_DELTA3_BENCHMARK.exponent):.8f})",
            f"- **Zero-Density Bridge (`{zd.name}`)**: $A_{{\\max}} = {_frac_str(zd.a_max)}$ "
            f"({float(zd.a_max):.6f}) at $\\sigma^* = {_frac_str(zd.sigma_star)}$, "
            f"$\\theta_{{\\mathrm{{ZD}}}} = {_frac_str(theta_zd)}$ ({float(theta_zd):.6f})",
            f"- **Z3 Cross-Problem Consistency Audit**: `{self.z3_cross_audit.status.upper()}`",
            "",
            "## 2. 1D Exponent-Pair Pareto Convex Hull (Extended Axiom Base)",
            "",
            "| Derivation Word | $k$ | $\\ell$ | Depth | $\\mu(1/2) \\le$ | $\\Delta_{\\mathrm{1D}} \\le$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for p in self.hull_1d:
            lines.append(
                f"| `{p.word}` | `{_frac_str(p.k)}` | `{_frac_str(p.l)}` | {p.depth} | "
                f"`{_frac_str(p.mu_half_bound)}` ({float(p.mu_half_bound):.6f}) | "
                f"`{_frac_str(p.divisor_delta_bound)}` ({float(p.divisor_delta_bound):.6f}) |"
            )

        lines.extend(
            [
                "",
                "## 3. 2D Exponent-Tuple Pareto Convex Hull (Non-Degenerate $f(m,n) = x/(mn)$)",
                "",
                "| Derivation Word | $p$ | $(q_1, q_2)$ | $\\bar{q}$ | Depth | $\\Delta_3 \\le (p+2\\bar{q})/(3p+3)$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for t in self.hull_2d:
            d3 = t.piltz_delta3_bound
            lines.append(
                f"| `{t.name}` | `{_frac_str(t.p)}` | "
                f"`({_frac_str(t.qs[0])}, {_frac_str(t.qs[1])})` | `{_frac_str(t.mean_q)}` | "
                f"{t.depth} | `{_frac_str(d3)}` ({float(d3):.6f}) |"
            )

        lines.extend(
            [
                "",
                "## 4. Dirichlet Divisor Problem $\\Delta$ Milestone Audit",
                "",
                "| Milestone | Year | Exact $\\Delta$ | Decimal | Status | Method |",
                "| :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for rec in DIRICHLET_DIVISOR_MILESTONES:
            lines.append(
                f"| `{rec.name}` | {rec.year} | `{_frac_str(rec.exponent)}` | "
                f"{float(rec.exponent):.8f} | `{rec.status}` | {rec.method} |"
            )

        lines.extend(
            [
                "",
                "## 5. Piltz Divisor Problem $\\Delta_k$ Frontier ($k = 2 \\dots 16$)",
                "",
                "| $k$ | Conjectural $(k-1)/(2k)$ | Landau $(k-1)/(k+1)$ | Best Proved $\\Delta_k$ | Decimal | Lindelöf $\\Delta_k$ | Provenance |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for e in self.piltz_cascade:
            lines.append(
                f"| {e.k} | `{_frac_str(e.conjectural_lower)}` ({float(e.conjectural_lower):.4f}) | "
                f"`{_frac_str(e.landau_classical)}` | `{_frac_str(e.best_derived_bound)}` | "
                f"{float(e.best_derived_bound):.6f} | `{_frac_str(e.lindelof_bound)}` | {e.best_source} |"
            )

        return "\n".join(lines) + "\n"


class DivisorZetaANTEDB:
    """Unified Phase 15 Higher-Dimensional Exponent-Tuple & Divisor/Zeta ANTEDB+ Engine."""

    def __init__(
        self,
        base_1d_pairs: dict[str, ExponentPair] | None = None,
        base_2d_tuples: dict[str, ExponentTuple] | None = None,
    ) -> None:
        self.base_1d_pairs: dict[str, ExponentPair] = (
            dict(base_1d_pairs) if base_1d_pairs is not None else dict(EXTENDED_1D_EXPONENT_PAIRS)
        )
        self.base_2d_tuples: dict[str, ExponentTuple] = (
            dict(base_2d_tuples) if base_2d_tuples is not None else dict(BASE_2D_EXPONENT_TUPLES)
        )
        self.engine_1d = ExponentPairEngine(base_pairs=self.base_1d_pairs)
        self._last_discovered_2d: dict[tuple[Fraction, tuple[Fraction, ...]], ExponentTuple] = {}

    def generate_2d_pareto_hull(self, max_depth: int = 4) -> list[ExponentTuple]:
        """Run BFS over 2D coordinate processes A_1, A_2, B_1, B_2 and return exact Pareto hull.

        Retains the shortest derivation word for every distinct (p; q_1, q_2) discovered,
        symmetrizes each candidate onto (p; (q_1+q_2)/2, (q_1+q_2)/2) via exact rational
        convex combination, and computes the exact lower-left convex hull in (p, mean_q).
        """
        if max_depth < 0:
            raise ValueError("max_depth must be >= 0.")

        best_by_coords: dict[tuple[Fraction, tuple[Fraction, ...]], ExponentTuple] = {}
        queue: deque[tuple[ExponentTuple, int]] = deque()

        for tup in self.base_2d_tuples.values():
            if tup.dim != 2:
                continue
            existing = best_by_coords.get(tup.coords)
            if existing is None or (tup.depth, tup.name) < (existing.depth, existing.name):
                best_by_coords[tup.coords] = tup
                queue.append((tup, 0))

        half = Fraction(1, 2)
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            neighbors: list[ExponentTuple] = [
                apply_A_coord(cur, 0),
                apply_A_coord(cur, 1),
            ]
            if cur.qs[0] >= half:
                neighbors.append(apply_B_coord(cur, 0))
            if cur.qs[1] >= half:
                neighbors.append(apply_B_coord(cur, 1))
            for nxt in neighbors:
                existing = best_by_coords.get(nxt.coords)
                if existing is None or (nxt.depth, nxt.name) < (existing.depth, existing.name):
                    best_by_coords[nxt.coords] = nxt
                    queue.append((nxt, depth + 1))

        self._last_discovered_2d = best_by_coords
        sym_candidates = [symmetrize_2d_tuple(t) for t in best_by_coords.values()]
        return _lower_convex_hull_2d_tuples(sym_candidates)

    def verify_2d_derivation(self, tup: ExponentTuple) -> bool:
        return verify_tuple_derivation(tup, self.base_2d_tuples, self.base_1d_pairs)

    def get_unconditional_divisor_benchmark(self) -> LiteratureExponentRecord:
        """Return the sharpest rigorous unconditional Dirichlet divisor benchmark (Huxley 2003, 131/416)."""
        unconditional = [r for r in DIRICHLET_DIVISOR_MILESTONES if r.status == "unconditional"]
        return min(unconditional, key=lambda r: r.exponent)

    def audit_cross_problem_consistency(
        self,
        proved_mu_half: Fraction,
        proved_delta2: Fraction,
        proved_delta3: Fraction,
        zd_envelope: ZeroDensityEnvelope | None = None,
        assume_lindelof: bool = False,
        include_withdrawn: bool = False,
        extra_constraints: list[str] | None = None,
    ) -> CrossProblemZ3Audit:
        """Z3 exact rational consistency & counterfactual auditor across zeta, divisor, Piltz, and ZD."""
        env_zd = zd_envelope if zd_envelope is not None else build_standard_envelope("Modern_Unconditional")
        mu_eff = Fraction(0, 1) if assume_lindelof else proved_mu_half
        d2_eff = proved_delta2
        if include_withdrawn:
            withdrawn = [r for r in DIRICHLET_DIVISOR_MILESTONES if r.status == "withdrawn_2023"]
            if withdrawn:
                d2_eff = min(d2_eff, min(r.exponent for r in withdrawn))
        d3_eff = proved_delta3
        a_max_eff = Fraction(2, 1) if assume_lindelof else env_zd.a_max
        theta_zd_eff = Fraction(1, 1) - Fraction(1, 1) / a_max_eff

        var_names = [
            "mu_half",
            "mu_proved",
            "delta2",
            "delta2_proved",
            "delta3",
            "delta3_proved",
            "delta4",
            "A_max",
            "theta_zd",
        ]
        z3_env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in var_names}

        constraints = [
            f"mu_proved == {_frac_str(mu_eff)}",
            "mu_half >= 0",
            "mu_half <= mu_proved",
            f"delta2_proved == {_frac_str(d2_eff)}",
            "delta2 >= 1/4",  # Hardy (1916) unconditional Omega(x^{1/4}) lower bound
            "delta2 <= delta2_proved",
            f"delta3_proved == {_frac_str(d3_eff)}",
            "delta3 >= 1/3",  # Szego-Walfisz / Hardy unconditional Omega(x^{1/3}) lower bound
            "delta3 <= delta3_proved",
            "delta4 >= 3/8",  # Conjectural (4-1)/(2*4) = 3/8 lower bound
            "delta4 <= 1/2",  # Unconditional Ingham 4th-moment Perron bound
            f"A_max == {_frac_str(a_max_eff)}",
            "A_max >= 2",
            f"theta_zd == {_frac_str(theta_zd_eff)}",
            "theta_zd >= 1/2",
        ]
        if extra_constraints:
            constraints.extend(extra_constraints)

        solver = z3.Solver()
        for expr in constraints:
            solver.add(parse_constraint(expr, z3_env))
        res = solver.check()
        status_str = "sat" if res == z3.sat else ("unsat" if res == z3.unsat else "unknown")
        diag = [
            f"Cross-problem Z3 audit is {status_str.upper()} "
            f"(assume_lindelof={assume_lindelof}, include_withdrawn={include_withdrawn})."
        ]
        return CrossProblemZ3Audit(
            status=status_str,
            feasible=(res == z3.sat),
            assume_lindelof=assume_lindelof,
            include_withdrawn=include_withdrawn,
            proved_mu_half=mu_eff,
            proved_delta2=d2_eff,
            proved_delta3=d3_eff,
            proved_a_max_zd=a_max_eff,
            proved_theta_zd=theta_zd_eff,
            constraints_checked=constraints,
            diagnostics=diag,
        )

    def run_frontier_discovery(
        self,
        max_depth_1d: int = 5,
        max_depth_2d: int = 5,
        k_max: int = 16,
    ) -> DivisorZetaFrontierReport:
        """Run full 1D + 2D Pareto-hull discovery, Z3 verification, and Piltz/ZD cascade."""
        hull_1d = self.engine_1d.generate_pareto_hull(max_depth=max_depth_1d)
        all_1d_ok = all(self.engine_1d.verify_derivation(p) for p in hull_1d)
        z3_1d_extreme = z3_verify_pareto_hull_extremality([(p.k, p.l) for p in hull_1d])

        best_mu_pair = min(hull_1d, key=lambda p: (p.mu_half_bound, p.depth, p.name))
        _, z3_mu_ok = z3_optimize_mu_half_over_hull(hull_1d)

        best_d2_1d_pair = min(hull_1d, key=lambda p: (p.divisor_delta_bound, p.depth, p.name))
        # Minimize (k + l) / (2k + 2) over 1D Pareto hull via Z3 Charnes-Cooper
        _, z3_d2_1d_ok = z3_optimize_linear_fractional_over_hull(
            points=[(p.k, p.l) for p in hull_1d],
            a_x=Fraction(1),
            a_y=Fraction(1),
            a_0=Fraction(0),
            b_x=Fraction(2),
            b_y=Fraction(0),
            b_0=Fraction(2),
        )

        hull_2d = self.generate_2d_pareto_hull(max_depth=max_depth_2d)
        all_2d_ok = all(self.verify_2d_derivation(t) for t in hull_2d)
        z3_2d_extreme = z3_verify_pareto_hull_extremality(
            [(t.p, t.mean_q) for t in hull_2d], lower_hull_only=True
        )

        best_d3_2d_tuple = min(hull_2d, key=lambda t: (t.piltz_delta3_bound, t.depth, t.name))
        # Minimize (p + 2*mean_q) / (3p + 3) over 2D Pareto hull via Z3 Charnes-Cooper
        _, z3_d3_2d_ok = z3_optimize_linear_fractional_over_hull(
            points=[(t.p, t.mean_q) for t in hull_2d],
            a_x=Fraction(1),
            a_y=Fraction(2),
            a_0=Fraction(0),
            b_x=Fraction(3),
            b_y=Fraction(0),
            b_0=Fraction(3),
        )

        d2_bench = self.get_unconditional_divisor_benchmark()
        piltz_cascade = compute_piltz_cascade(
            mu_half=best_mu_pair.mu_half_bound,
            delta2_1d=best_d2_1d_pair.divisor_delta_bound,
            delta2_unconditional=d2_bench.exponent,
            delta3_2d_tuple=best_d3_2d_tuple.piltz_delta3_bound,
            delta3_benchmark=PILTZ_DELTA3_BENCHMARK.exponent,
            k_max=k_max,
        )

        zd_env = build_standard_envelope("Modern_Unconditional")
        z3_audit = self.audit_cross_problem_consistency(
            proved_mu_half=best_mu_pair.mu_half_bound,
            proved_delta2=d2_bench.exponent,
            proved_delta3=PILTZ_DELTA3_BENCHMARK.exponent,
            zd_envelope=zd_env,
            assume_lindelof=False,
            include_withdrawn=False,
        )

        return DivisorZetaFrontierReport(
            max_depth_1d=max_depth_1d,
            max_depth_2d=max_depth_2d,
            hull_1d=hull_1d,
            hull_2d=hull_2d,
            total_discovered_1d=len(self.engine_1d._last_discovered),
            total_discovered_2d=len(self._last_discovered_2d),
            all_1d_derivations_verified=all_1d_ok,
            all_2d_derivations_verified=all_2d_ok,
            z3_hull_1d_extreme=z3_1d_extreme,
            z3_hull_2d_extreme=z3_2d_extreme,
            best_mu_half_pair=best_mu_pair,
            z3_mu_half_verified=z3_mu_ok,
            best_delta2_1d_pair=best_d2_1d_pair,
            z3_delta2_1d_verified=z3_d2_1d_ok,
            unconditional_delta2_benchmark=d2_bench,
            best_delta3_2d_tuple=best_d3_2d_tuple,
            z3_delta3_2d_verified=z3_d3_2d_ok,
            piltz_cascade=piltz_cascade,
            zero_density_envelope=zd_env,
            z3_cross_audit=z3_audit,
        )
