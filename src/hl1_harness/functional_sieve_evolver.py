"""Phase 10 Workstream 1: Functional-Space / Program-Synthesis Sieve Evolution.

Provides:
1. Generalized functional sieve programs (`SieveAtom`, `FunctionalSieveProgram`)
   representing positive, non-increasing, log-convex sums of K >= 1 basis atoms on [0, T]:
       g(t) = sum_{j=1}^K g_j(t)
   where each atom is either:
       - `exp_power`:   c_j * exp(-B_j * t) * (1 + A_j * t)^{-beta_j}   (c_j > 0, A_j > 0, B_j >= 0, beta_j > 0)
       - `shifted_exp`: c_j * exp(-B_j * t)                              (c_j > 0, B_j >= 0)
   with exact rational `Fraction` parameters and validity-preserving structural mutation
   operators: `mutate_add_atom`, `mutate_prune_atom`, `mutate_swap_family`,
   and `mutate_perturb_params`.

2. `certify_functional_program_iv` & `FunctionalCertResult`:
   100% rigorous outward-rounded `mpmath.iv` certifier using the exact layer-cake
   Chernoff summation-by-parts lower bound:
     - Exact closed-form power integrals + midpoint tangent / linear secant convexity
       bounds on diagonal `exp_power` atoms,
     - Exact closed-form exponential integrals (with convexity fallback for tiny rates)
       on diagonal `shifted_exp` atoms,
     - Provable Hermite-Hadamard midpoint (lower) and trapezoidal (upper) convexity
       bounds on all positive log-convex cross-terms 2 * g_i(t) * g_j(t) (i < j) and
       their exponential tilt exp(lambda * t) * 2 * g_i(t) * g_j(t),
     - Support for arbitrary level of distribution theta in (0, 1] (classical
       Bombieri-Vinogradov theta = 0.5, Stadlmann/Polymath8a smooth moduli theta = 0.525,
       Elliott-Halberstam theta = 1.0), where the Maynard-Tao m-prime threshold is
       2 * (m - 1) / theta.

3. `FunctionalSieveEvolver` & `FunctionalEvolutionReport`:
   AlphaEvolve-style deterministic structural + parametric evolutionary search over
   `FunctionalSieveProgram`, using a fast float64 layer-cake proxy for candidate
   screening and exact `mpmath.iv` certification for top candidates and the final winner.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import mpmath
import numpy as np
from mpmath import iv

from hl1_harness.interval_certifier import _exact_to_iv
from hl1_harness.multipole_interval_sieve import (
    _format_decimal_param,
    _iv_endpoint_str,
    _power_integral_iv,
    _t_power_integral_iv,
)
from hl1_harness.piecewise_h2_pusher import _build_hybrid_grid_fractions, _to_fraction


VALID_ATOM_FAMILIES = ("exp_power", "shifted_exp")


def _quantize_fraction(val: float, sig_figs: int = 6) -> Fraction:
    """Convert a finite float to a clean exact Fraction with `sig_figs` significant digits."""
    if not math.isfinite(val):
        raise ValueError(f"Cannot quantize non-finite value: {val}")
    if val == 0.0:
        return Fraction(0)
    return Fraction(f"{val:.{sig_figs}g}")


def effective_maynard_threshold(m: int, theta: float = 0.5) -> float:
    """Maynard-Tao sieve threshold 2*(m - 1)/theta for m primes at distribution level theta."""
    if m < 2:
        raise ValueError("m must be >= 2.")
    if theta <= 0.0 or theta > 1.0:
        raise ValueError("theta must lie in (0, 1].")
    return float(Fraction(2 * (m - 1)) / _to_fraction(theta))


# ---------------------------------------------------------------------------
# 1. Generalized Functional Sieve Programs & Structural Mutation Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SieveAtom:
    """Single positive, non-increasing, log-convex basis atom on [0, T]."""

    family: str
    c: Fraction
    B: Fraction
    A: Fraction = Fraction(0)
    beta: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "c", _to_fraction(self.c))
        object.__setattr__(self, "B", _to_fraction(self.B))
        object.__setattr__(self, "A", _to_fraction(self.A))
        object.__setattr__(self, "beta", _to_fraction(self.beta))
        self.validate()

    def validate(self) -> None:
        if self.family not in VALID_ATOM_FAMILIES:
            raise ValueError(
                f"Unknown atom family {self.family!r}; expected one of {VALID_ATOM_FAMILIES}."
            )
        if self.c <= 0:
            raise ValueError(f"Atom weight c must be > 0, got {self.c}.")
        if self.B < 0:
            raise ValueError(f"Atom exponential decay B must be >= 0, got {self.B}.")
        if self.family == "exp_power":
            if self.A <= 0:
                raise ValueError(f"exp_power atom requires A > 0, got {self.A}.")
            if self.beta <= 0:
                raise ValueError(f"exp_power atom requires beta > 0, got {self.beta}.")

    def eval_float(self, t: np.ndarray) -> np.ndarray:
        """Evaluate atom at float64 array t >= 0."""
        c_f = float(self.c)
        B_f = float(self.B)
        if self.family == "shifted_exp":
            return c_f * np.exp(-B_f * t)
        A_f = float(self.A)
        beta_f = float(self.beta)
        return c_f * np.exp(-B_f * t) * np.power(1.0 + A_f * t, -beta_f)

    def describe(self) -> str:
        if self.family == "shifted_exp":
            return f"{float(self.c):.4g}*exp(-{float(self.B):.4g}*t)"
        return (
            f"{float(self.c):.4g}*exp(-{float(self.B):.4g}*t)"
            f"*(1+{float(self.A):.4g}*t)^(-{float(self.beta):.4g})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "c": str(self.c),
            "B": str(self.B),
            "A": str(self.A),
            "beta": str(self.beta),
        }


@dataclass(frozen=True)
class FunctionalSieveProgram:
    """Positive, non-increasing, log-convex K-atom functional sieve program on [0, T]."""

    atoms: tuple[SieveAtom, ...]
    T: Fraction
    program_id: str = "prog_0"
    parent_id: str | None = None
    mutation_op: str = "init"

    def __post_init__(self) -> None:
        object.__setattr__(self, "atoms", tuple(self.atoms))
        object.__setattr__(self, "T", _to_fraction(self.T))
        self.validate()

    def validate(self) -> None:
        if len(self.atoms) < 1:
            raise ValueError("FunctionalSieveProgram requires at least K >= 1 atom.")
        if self.T <= 0 or self.T >= 1:
            raise ValueError(f"Support cutoff T must satisfy 0 < T < 1, got {self.T}.")
        for atom in self.atoms:
            atom.validate()

    @property
    def num_atoms(self) -> int:
        return len(self.atoms)

    @property
    def structure_signature(self) -> str:
        families = "+".join(a.family for a in self.atoms)
        return f"K={len(self.atoms)}[{families}]"

    def eval_float(self, t: np.ndarray) -> np.ndarray:
        """Evaluate g(t) = sum_j g_j(t) on float64 array t in [0, T]."""
        acc = np.zeros_like(t, dtype=np.float64)
        for atom in self.atoms:
            acc = acc + atom.eval_float(t)
        return acc

    def max_A_float(self) -> float:
        vals = [float(a.A) for a in self.atoms if a.family == "exp_power"]
        return max(vals) if vals else 0.0

    def describe(self) -> str:
        terms = " + ".join(a.describe() for a in self.atoms)
        return f"g(t) = {terms} on [0, {float(self.T):.6g}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "parent_id": self.parent_id,
            "mutation_op": self.mutation_op,
            "num_atoms": self.num_atoms,
            "structure_signature": self.structure_signature,
            "T": str(self.T),
            "atoms": [a.to_dict() for a in self.atoms],
        }

    @classmethod
    def from_single_pole(
        cls,
        A: Fraction | str | float,
        B: Fraction | str | float,
        beta: Fraction | str | float,
        T: Fraction | str | float,
        *,
        c: Fraction | str | float = 1,
        program_id: str = "single_pole",
    ) -> FunctionalSieveProgram:
        return cls(
            atoms=(
                SieveAtom(
                    family="exp_power",
                    c=_to_fraction(c),
                    B=_to_fraction(B),
                    A=_to_fraction(A),
                    beta=_to_fraction(beta),
                ),
            ),
            T=_to_fraction(T),
            program_id=program_id,
            mutation_op="init_single_pole",
        )

    @classmethod
    def from_two_pole(
        cls,
        A1: Fraction | str | float,
        B1: Fraction | str | float,
        beta1: Fraction | str | float,
        c2: Fraction | str | float,
        A2: Fraction | str | float,
        B2: Fraction | str | float,
        beta2: Fraction | str | float,
        T: Fraction | str | float,
        *,
        program_id: str = "two_pole",
    ) -> FunctionalSieveProgram:
        return cls(
            atoms=(
                SieveAtom(
                    family="exp_power",
                    c=Fraction(1),
                    B=_to_fraction(B1),
                    A=_to_fraction(A1),
                    beta=_to_fraction(beta1),
                ),
                SieveAtom(
                    family="exp_power",
                    c=_to_fraction(c2),
                    B=_to_fraction(B2),
                    A=_to_fraction(A2),
                    beta=_to_fraction(beta2),
                ),
            ),
            T=_to_fraction(T),
            program_id=program_id,
            mutation_op="init_two_pole",
        )


def mutate_add_atom(
    program: FunctionalSieveProgram,
    rng: random.Random,
    *,
    program_id: str | None = None,
) -> FunctionalSieveProgram:
    """Structural growth: append a new positive log-convex basis atom (pole or tail damper)."""
    T_f = float(program.T)
    base_A = program.max_A_float()
    if base_A <= 0.0:
        base_A = max(10.0, 20.0 / max(T_f, 1e-4))

    choose_exp_power = rng.random() < 0.65
    c_new = _quantize_fraction(10.0 ** rng.uniform(-2.3, -0.3), sig_figs=5)
    if choose_exp_power:
        # Either a sharper boundary-layer pole or a broader secondary pole.
        A_scale = math.exp(rng.uniform(-1.5, 1.5))
        A_new = _quantize_fraction(max(1e-2, base_A * A_scale), sig_figs=6)
        B_new = _quantize_fraction(max(0.0, rng.uniform(0.0, 2.5 / max(T_f, 1e-3))), sig_figs=5)
        beta_new = _quantize_fraction(rng.uniform(0.4, 2.0), sig_figs=5)
        new_atom = SieveAtom(family="exp_power", c=c_new, B=B_new, A=A_new, beta=beta_new)
    else:
        # Smooth tail damper c * exp(-B*t).
        B_new = _quantize_fraction(max(0.1, rng.uniform(0.2, 4.0) / max(T_f, 1e-3)), sig_figs=5)
        new_atom = SieveAtom(family="shifted_exp", c=c_new, B=B_new)

    return FunctionalSieveProgram(
        atoms=program.atoms + (new_atom,),
        T=program.T,
        program_id=program_id or f"{program.program_id}_add",
        parent_id=program.program_id,
        mutation_op="add_atom",
    )


def mutate_prune_atom(
    program: FunctionalSieveProgram,
    rng: random.Random,
    *,
    program_id: str | None = None,
) -> FunctionalSieveProgram:
    """Parsimony / simplification: remove one basis atom when K > 1."""
    if len(program.atoms) <= 1:
        return FunctionalSieveProgram(
            atoms=program.atoms,
            T=program.T,
            program_id=program_id or f"{program.program_id}_prune_noop",
            parent_id=program.program_id,
            mutation_op="prune_atom",
        )
    drop_idx = rng.randrange(len(program.atoms))
    kept = tuple(a for i, a in enumerate(program.atoms) if i != drop_idx)
    return FunctionalSieveProgram(
        atoms=kept,
        T=program.T,
        program_id=program_id or f"{program.program_id}_prune",
        parent_id=program.program_id,
        mutation_op="prune_atom",
    )


def mutate_swap_family(
    program: FunctionalSieveProgram,
    rng: random.Random,
    *,
    program_id: str | None = None,
) -> FunctionalSieveProgram:
    """Switch a randomly chosen atom between `exp_power` and `shifted_exp`."""
    idx = rng.randrange(len(program.atoms))
    target = program.atoms[idx]
    T_f = float(program.T)

    if target.family == "exp_power":
        # Match approximate mid-interval logarithmic decay rate into shifted_exp.
        approx_rate = float(target.B) + float(target.beta) * float(target.A) / (
            1.0 + 0.5 * float(target.A) * T_f
        )
        B_new = _quantize_fraction(
            min(max(0.05, approx_rate * math.exp(rng.uniform(-0.3, 0.3))), 200.0 / max(T_f, 1e-4)),
            sig_figs=5,
        )
        swapped = SieveAtom(family="shifted_exp", c=target.c, B=B_new)
    else:
        # Promote shifted_exp into exp_power with a pole near t = 0.
        base_A = max(program.max_A_float(), 10.0 / max(T_f, 1e-4))
        A_new = _quantize_fraction(base_A * math.exp(rng.uniform(-1.0, 1.0)), sig_figs=6)
        B_new = _quantize_fraction(max(0.0, float(target.B) * rng.uniform(0.3, 1.0)), sig_figs=5)
        beta_new = _quantize_fraction(rng.uniform(0.6, 1.6), sig_figs=5)
        swapped = SieveAtom(family="exp_power", c=target.c, B=B_new, A=A_new, beta=beta_new)

    new_atoms = tuple(swapped if i == idx else a for i, a in enumerate(program.atoms))
    return FunctionalSieveProgram(
        atoms=new_atoms,
        T=program.T,
        program_id=program_id or f"{program.program_id}_swap",
        parent_id=program.program_id,
        mutation_op="swap_family",
    )


def mutate_perturb_params(
    program: FunctionalSieveProgram,
    rng: random.Random,
    *,
    scale: float = 0.20,
    program_id: str | None = None,
) -> FunctionalSieveProgram:
    """Continuous log/additive parameter perturbation with exact rational quantization."""
    T_f = float(program.T)
    if rng.random() < 0.65:
        T_cand = T_f * math.exp(rng.gauss(0.0, scale * 0.5))
        T_cand = min(0.95, max(1e-4, T_cand))
        new_T = _quantize_fraction(T_cand, sig_figs=6)
    else:
        new_T = program.T

    new_atoms: list[SieveAtom] = []
    # Perturb at least one atom.
    forced_idx = rng.randrange(len(program.atoms))
    for i, atom in enumerate(program.atoms):
        if i != forced_idx and rng.random() > 0.6:
            new_atoms.append(atom)
            continue

        c_cand = max(1e-5, min(1e3, float(atom.c) * math.exp(rng.gauss(0.0, scale))))
        B_f = float(atom.B)
        if B_f == 0.0:
            if rng.random() < 0.35:
                B_cand = abs(rng.gauss(0.0, 0.5 / max(float(new_T), 1e-3)))
            else:
                B_cand = 0.0
        else:
            B_cand = max(0.0, B_f * math.exp(rng.gauss(0.0, scale)))
        B_cand = min(B_cand, 500.0 / max(float(new_T), 1e-4))

        if atom.family == "shifted_exp":
            new_atoms.append(
                SieveAtom(
                    family="shifted_exp",
                    c=_quantize_fraction(c_cand, sig_figs=6),
                    B=_quantize_fraction(B_cand, sig_figs=6),
                )
            )
        else:
            A_cand = max(1e-2, float(atom.A) * math.exp(rng.gauss(0.0, scale)))
            beta_cand = min(3.5, max(0.15, float(atom.beta) + rng.gauss(0.0, scale * 0.35)))
            new_atoms.append(
                SieveAtom(
                    family="exp_power",
                    c=_quantize_fraction(c_cand, sig_figs=6),
                    B=_quantize_fraction(B_cand, sig_figs=6),
                    A=_quantize_fraction(A_cand, sig_figs=6),
                    beta=_quantize_fraction(beta_cand, sig_figs=5),
                )
            )

    return FunctionalSieveProgram(
        atoms=tuple(new_atoms),
        T=new_T,
        program_id=program_id or f"{program.program_id}_perturb",
        parent_id=program.program_id,
        mutation_op="perturb_params",
    )


# ---------------------------------------------------------------------------
# 2. Fast Float64 Layer-Cake Proxy for Candidate Screening & Layer Generation
# ---------------------------------------------------------------------------


def compute_layers_and_thetas_program(
    program: FunctionalSieveProgram,
    k: int,
    *,
    n_layers: int = 64,
    quad_nodes: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fast float64 layer-cake Chernoff proxy for any K-atom FunctionalSieveProgram.

    Returns (M_k_est, u_grid[1:], thetas).
    """
    if k < 2:
        raise ValueError("k must be >= 2.")
    T_f = float(program.T)
    if T_f <= 1e-8 or T_f >= 0.9999:
        return 0.0, np.array([T_f]), np.array([0.0])

    A_ref = program.max_A_float()
    if A_ref > 0.0:
        alpha_ref = math.log1p(A_ref * T_f)
        half_m = max(4, n_layers // 2)
        u_log = np.expm1(np.linspace(0.0, alpha_ref, half_m + 1)) / A_ref
        u_lin = np.linspace(0.0, T_f, max(2, n_layers - half_m) + 1)
        u_grid = np.unique(np.concatenate((u_log, u_lin)))
    else:
        u_grid = np.linspace(0.0, T_f, max(4, n_layers) + 1)

    u_grid[0] = 0.0
    u_grid[-1] = T_f
    n_seg = len(u_grid) - 1

    nodes, weights = np.polynomial.legendre.leggauss(quad_nodes)
    gl_u01 = 0.5 * (nodes + 1.0)
    gl_w01 = 0.5 * weights

    G_vals = np.zeros(n_seg + 1, dtype=np.float64)
    all_ts: list[np.ndarray] = []
    all_g2: list[np.ndarray] = []

    for seg in range(n_seg):
        u0 = float(u_grid[seg])
        u1 = float(u_grid[seg + 1])
        if A_ref > 0.0:
            s0 = math.log1p(A_ref * u0)
            s1 = math.log1p(A_ref * u1)
            ds = s1 - s0
            s = s0 + ds * gl_u01
            dt_w = (ds * gl_w01) * np.exp(s) / A_ref
            t = np.expm1(s) / A_ref
        else:
            du = u1 - u0
            t = u0 + du * gl_u01
            dt_w = du * gl_w01

        g = program.eval_float(t)
        G_vals[seg + 1] = G_vals[seg] + float(np.sum(dt_w * g))
        all_ts.append(t)
        all_g2.append(dt_w * (g * g))

    gamma1 = float(G_vals[-1])
    ts = np.concatenate(all_ts)
    g2_raw = np.concatenate(all_g2)
    gamma2 = float(np.sum(g2_raw))
    if gamma1 <= 0.0 or gamma2 <= 0.0 or not math.isfinite(gamma1) or not math.isfinite(gamma2):
        return 0.0, u_grid[1:], np.zeros(n_seg, dtype=np.float64)

    g2_w = g2_raw / gamma2
    mean_X = float(np.sum(ts * g2_w))

    thetas = np.zeros(n_seg, dtype=np.float64)
    qs = np.zeros(n_seg, dtype=np.float64)

    for seg in range(1, n_seg + 1):
        thresh = 1.0 - float(u_grid[seg])
        if thresh <= (k - 1) * mean_X:
            thetas[seg - 1] = 0.0
            qs[seg - 1] = 0.0
            continue
        target_mean = thresh / (k - 1)
        th_lo, th_hi = 0.0, 1.0
        while True:
            mx = th_hi * T_f
            ez = np.exp(th_hi * ts - mx)
            w_ez = g2_w * ez
            denom = float(np.sum(w_ez))
            if denom <= 0.0 or float(np.sum(ts * w_ez) / denom) >= target_mean or th_hi > 1e5:
                break
            th_hi *= 2.0
        for _ in range(24):
            th_mid = 0.5 * (th_lo + th_hi)
            mx = th_mid * T_f
            ez = np.exp(th_mid * ts - mx)
            w_ez = g2_w * ez
            denom = float(np.sum(w_ez))
            if denom > 0.0 and float(np.sum(ts * w_ez) / denom) < target_mean:
                th_lo = th_mid
            else:
                th_hi = th_mid
        th = 0.5 * (th_lo + th_hi)
        thetas[seg - 1] = th
        mx = th * T_f
        s_val = float(np.sum(g2_w * np.exp(th * ts - mx)))
        if s_val <= 0.0 or not math.isfinite(s_val):
            qs[seg - 1] = 0.0
            continue
        log_mgf = mx + math.log(s_val)
        log_p = -th * thresh + (k - 1) * log_mgf
        p_tail = 1.0 if log_p >= 0.0 else math.exp(log_p)
        qs[seg - 1] = max(0.0, 1.0 - p_tail)

    for i in range(1, n_seg):
        if qs[i] > qs[i - 1]:
            qs[i] = qs[i - 1]

    G_pos = G_vals[1:]
    eff = float((G_pos[-1] ** 2) * qs[-1])
    if n_seg > 1:
        eff += float(np.sum((G_pos[:-1] ** 2) * (qs[:-1] - qs[1:])))
    mk_est = 0.0 if eff <= 0.0 else k * eff / gamma2
    return mk_est, u_grid[1:], thetas


# ---------------------------------------------------------------------------
# 3. 100% Rigorous Outward-Rounded mpmath.iv K-Atom Certifier
# ---------------------------------------------------------------------------


@dataclass
class FunctionalCertResult:
    """Certified outward-rounded mpmath.iv lower bound for a K-atom FunctionalSieveProgram."""

    k: int
    program_id: str
    num_atoms: int
    structure_signature: str
    T_str: str
    theta: float
    m: int | None
    effective_threshold: float
    n_layers: int
    n_subintervals: int
    dps: int
    gamma1_lo: str
    gamma2_lo: str
    gamma2_hi: str
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_above_threshold: bool
    elapsed_seconds: float
    diagnostics: list[str]
    program_dict: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_atom_iv(
    atom: SieveAtom,
    t_iv: Any,
    c_iv: Any,
    B_iv: Any,
    A_iv: Any,
    neg_beta_iv: Any,
) -> Any:
    """Evaluate a single SieveAtom at interval point t_iv."""
    if atom.family == "shifted_exp":
        return c_iv * iv.exp(-B_iv * t_iv)
    one = iv.mpf(1)
    return c_iv * iv.exp(-B_iv * t_iv + neg_beta_iv * iv.log(one + A_iv * t_iv))


def _exp_segment_bounds_iv(
    rate_frac: Fraction,
    rate_iv: Any,
    t0: Any,
    t1: Any,
    tm: Any,
    h: Any,
    h_float: float,
) -> tuple[Any, Any]:
    """Rigorous (lower, upper) interval enclosures on int_{t0}^{t1} exp(rate * t) dt.

    Uses exact closed-form integration when rate == 0 or |rate * h| >= 1e-4, and
    Hermite-Hadamard convexity bounds (midpoint <= exact <= trapezoid) otherwise.
    """
    if rate_frac == 0:
        return h, h
    if abs(float(rate_frac)) * h_float >= 1e-4:
        val = (iv.exp(rate_iv * t1) - iv.exp(rate_iv * t0)) / rate_iv
        return val, val
    half = iv.mpf(1) / iv.mpf(2)
    lo = h * iv.exp(rate_iv * tm)
    hi = half * h * (iv.exp(rate_iv * t0) + iv.exp(rate_iv * t1))
    return lo, hi


def _clean_layer_fractions(
    T_frac: Fraction,
    u_arr: np.ndarray,
    th_arr: np.ndarray,
) -> tuple[list[Fraction], list[Fraction]]:
    """Convert float64 layer arrays into strictly increasing rational Fractions ending at T_frac."""
    u_clean: list[Fraction] = []
    th_clean: list[Fraction] = []
    for idx in range(len(u_arr)):
        u_f = (
            T_frac
            if idx == len(u_arr) - 1
            else _to_fraction(_format_decimal_param(float(u_arr[idx]), 8))
        )
        if u_f <= 0 or (idx < len(u_arr) - 1 and u_f >= T_frac):
            continue
        if u_clean and u_f <= u_clean[-1]:
            continue
        th_val = float(th_arr[idx])
        th_f = Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
        u_clean.append(u_f)
        th_clean.append(th_f)

    if not u_clean or u_clean[-1] != T_frac:
        u_clean.append(T_frac)
        th_val = float(th_arr[-1]) if len(th_arr) > 0 else 0.0
        th_clean.append(
            Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
        )
    return u_clean, th_clean


def certify_functional_program_iv(
    program: FunctionalSieveProgram,
    k: int,
    threshold: float | None = None,
    theta: float = 0.5,
    n_layers: int = 64,
    n_subintervals: int = 128,
    dps: int = 35,
    *,
    m: int | None = None,
    n_log: int = 32,
    layer_u: Sequence[Fraction | str | float] | None = None,
    layer_theta: Sequence[Fraction | str | float] | None = None,
) -> FunctionalCertResult:
    """100% rigorous outward-rounded mpmath.iv certifier for any K-atom FunctionalSieveProgram.

    Threshold convention:
      - If `threshold` is provided explicitly, certifies M_k(F) > threshold.
      - If `threshold` is None, requires `m >= 2` and computes
        effective_threshold = 2 * (m - 1) / theta (e.g., 4*(m-1) at Bombieri-Vinogradov
        theta = 0.5, or 2*(m-1)/0.525 at Stadlmann smooth-moduli theta = 0.525).
    """
    t_start = time.perf_counter()
    program.validate()
    if k < 2:
        raise ValueError("k must be >= 2.")
    if n_subintervals < 8:
        raise ValueError("n_subintervals must be >= 8.")
    if dps < 25:
        raise ValueError("dps must be >= 25.")
    if theta <= 0.0 or theta > 1.0:
        raise ValueError("theta must lie in (0, 1].")

    if threshold is not None:
        thresh_frac = _to_fraction(threshold)
        eff_threshold = float(threshold)
    else:
        if m is None or m < 2:
            raise ValueError("Provide either an explicit `threshold` or `m >= 2`.")
        thresh_frac = Fraction(2 * (m - 1)) / _to_fraction(theta)
        eff_threshold = float(thresh_frac)

    T_f = program.T
    if layer_u is not None and layer_theta is not None:
        if len(layer_u) == 0 or len(layer_u) != len(layer_theta):
            raise ValueError("layer_u and layer_theta must be non-empty and have equal length.")
        u_fracs = [_to_fraction(u) for u in layer_u]
        th_fracs = [_to_fraction(th) for th in layer_theta]
    else:
        _, u_arr, th_arr = compute_layers_and_thetas_program(program, k, n_layers=n_layers)
        u_fracs, th_fracs = _clean_layer_fractions(T_f, u_arr, th_arr)

    if u_fracs[-1] != T_f:
        raise ValueError("Final layer_u[-1] must equal program.T.")
    for idx in range(len(u_fracs)):
        if u_fracs[idx] <= 0 or u_fracs[idx] > T_f:
            raise ValueError("All layer_u must lie in (0, T].")
        if idx > 0 and u_fracs[idx] <= u_fracs[idx - 1]:
            raise ValueError("layer_u must be strictly increasing.")
        if th_fracs[idx] < 0:
            raise ValueError("All layer_theta must be >= 0.")

    K = len(program.atoms)
    has_cross = K > 1
    A_ref = program.max_A_float()
    effective_n_log = n_log if (has_cross and A_ref > 0.0) else 0

    grid_fracs, layer_indices = _build_hybrid_grid_fractions(
        T_frac=T_f,
        A_ref=A_ref,
        layer_u_fracs=u_fracs,
        n_lin=n_subintervals,
        n_log=effective_n_log,
    )
    N = len(grid_fracs) - 1

    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        two = iv.mpf(2)
        half = one / two

        ts_iv = [_exact_to_iv(tf) for tf in grid_fracs]
        hs_iv = [ts_iv[j + 1] - ts_iv[j] for j in range(N)]
        hs_float = [float(grid_fracs[j + 1] - grid_fracs[j]) for j in range(N)]
        tms_iv = [ts_iv[j] + half * hs_iv[j] for j in range(N)]

        # Pre-convert per-atom constants to mpmath.iv.
        c_ivs = [_exact_to_iv(a.c) for a in program.atoms]
        c2_ivs = [cv * cv for cv in c_ivs]
        B_ivs = [_exact_to_iv(a.B) for a in program.atoms]
        A_ivs = [_exact_to_iv(a.A) if a.family == "exp_power" else iv.mpf(0) for a in program.atoms]
        beta_ivs = [
            _exact_to_iv(a.beta) if a.family == "exp_power" else iv.mpf(0) for a in program.atoms
        ]
        two_beta_fracs = [2 * a.beta for a in program.atoms]
        two_beta_ivs = [two * bv for bv in beta_ivs]
        neg_beta_ivs = [-bv for bv in beta_ivs]

        # Precompute cross-term values sum_{i < j} 2*g_i(t)*g_j(t) at grid endpoints & midpoints.
        cross_end: list[Any] = []
        cross_mid: list[Any] = []
        if has_cross:
            atom_end = [
                [
                    _eval_atom_iv(
                        program.atoms[i],
                        ts_iv[j],
                        c_ivs[i],
                        B_ivs[i],
                        A_ivs[i],
                        neg_beta_ivs[i],
                    )
                    for j in range(N + 1)
                ]
                for i in range(K)
            ]
            atom_mid = [
                [
                    _eval_atom_iv(
                        program.atoms[i],
                        tms_iv[j],
                        c_ivs[i],
                        B_ivs[i],
                        A_ivs[i],
                        neg_beta_ivs[i],
                    )
                    for j in range(N)
                ]
                for i in range(K)
            ]
            for j in range(N + 1):
                s_end = iv.mpf(0)
                for i in range(K):
                    for l_idx in range(i + 1, K):
                        s_end = s_end + two * atom_end[i][j] * atom_end[l_idx][j]
                cross_end.append(s_end)
            for j in range(N):
                s_mid = iv.mpf(0)
                for i in range(K):
                    for l_idx in range(i + 1, K):
                        s_mid = s_mid + two * atom_mid[i][j] * atom_mid[l_idx][j]
                cross_mid.append(s_mid)

        # Precompute exact power integrals for exp_power atoms (reused in MGF).
        p2b_lists: list[list[Any]] = [[] for _ in range(K)]
        r2b_lists: list[list[Any]] = [[] for _ in range(K)]

        G_lo_prefix: list[Any] = [iv.mpf(0)] * (N + 1)
        gamma2_lo_sum = iv.mpf(0)
        gamma2_hi_sum = iv.mpf(0)

        for j in range(N):
            t0 = ts_iv[j]
            t1 = ts_iv[j + 1]
            tm = tms_iv[j]
            h = hs_iv[j]
            h_f = hs_float[j]

            g1_seg_lo = iv.mpf(0)
            g2_seg_lo = iv.mpf(0)
            g2_seg_hi = iv.mpf(0)

            for i, atom in enumerate(program.atoms):
                c_iv = c_ivs[i]
                c2_iv = c2_ivs[i]
                B_iv = B_ivs[i]

                if atom.family == "shifted_exp":
                    e1_lo, _ = _exp_segment_bounds_iv(-atom.B, -B_iv, t0, t1, tm, h, h_f)
                    e2_lo, e2_hi = _exp_segment_bounds_iv(
                        -2 * atom.B, -two * B_iv, t0, t1, tm, h, h_f
                    )
                    g1_seg_lo = g1_seg_lo + c_iv * e1_lo
                    g2_seg_lo = g2_seg_lo + c2_iv * e2_lo
                    g2_seg_hi = g2_seg_hi + c2_iv * e2_hi
                else:
                    A_iv = A_ivs[i]
                    beta_iv = beta_ivs[i]
                    u0 = one + A_iv * t0
                    u1 = one + A_iv * t1
                    pb = _power_integral_iv(atom.beta, beta_iv, A_iv, u0, u1)
                    p2b = _power_integral_iv(two_beta_fracs[i], two_beta_ivs[i], A_iv, u0, u1)
                    q2b = _t_power_integral_iv(
                        two_beta_fracs[i], two_beta_ivs[i], A_iv, u0, u1, p2b
                    )
                    p2b_lists[i].append(p2b)
                    r2b_lists[i].append(q2b - t0 * p2b)

                    if atom.B == 0:
                        g1_seg_lo = g1_seg_lo + c_iv * pb
                        g2_seg_lo = g2_seg_lo + c2_iv * p2b
                        g2_seg_hi = g2_seg_hi + c2_iv * p2b
                    else:
                        qb = _t_power_integral_iv(atom.beta, beta_iv, A_iv, u0, u1, pb)
                        c_g1 = -B_iv
                        e1_m = iv.exp(c_g1 * tm)
                        g1_seg_lo = g1_seg_lo + c_iv * e1_m * (pb + c_g1 * (qb - tm * pb))

                        c_g2 = -two * B_iv
                        e2_m = iv.exp(c_g2 * tm)
                        g2_seg_lo = g2_seg_lo + c2_iv * e2_m * (p2b + c_g2 * (q2b - tm * p2b))

                        e2_0 = iv.exp(c_g2 * t0)
                        e2_1 = iv.exp(c_g2 * t1)
                        slope2 = (e2_1 - e2_0) / h
                        g2_seg_hi = g2_seg_hi + c2_iv * (e2_0 * p2b + slope2 * (q2b - t0 * p2b))

            if has_cross:
                # Positive log-convex cross-terms: Hermite-Hadamard midpoint <= exact <= trapezoid.
                g2_seg_lo = g2_seg_lo + h * cross_mid[j]
                g2_seg_hi = g2_seg_hi + half * h * (cross_end[j] + cross_end[j + 1])

            G_lo_prefix[j + 1] = G_lo_prefix[j] + iv.mpf(g1_seg_lo.a)
            gamma2_lo_sum = gamma2_lo_sum + g2_seg_lo
            gamma2_hi_sum = gamma2_hi_sum + g2_seg_hi

        gamma1_lo_mpf = G_lo_prefix[N].a
        gamma2_lo_mpf = gamma2_lo_sum.a
        gamma2_hi_mpf = gamma2_hi_sum.b

        if gamma1_lo_mpf <= 0 or gamma2_lo_mpf <= 0 or gamma2_hi_mpf <= 0:
            elapsed = time.perf_counter() - t_start
            return FunctionalCertResult(
                k=k,
                program_id=program.program_id,
                num_atoms=K,
                structure_signature=program.structure_signature,
                T_str=str(T_f),
                theta=theta,
                m=m,
                effective_threshold=eff_threshold,
                n_layers=len(u_fracs),
                n_subintervals=N,
                dps=dps,
                gamma1_lo=mpmath.nstr(gamma1_lo_mpf, 16),
                gamma2_lo=mpmath.nstr(gamma2_lo_mpf, 16),
                gamma2_hi=mpmath.nstr(gamma2_hi_mpf, 16),
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                elapsed_seconds=elapsed,
                diagnostics=["Non-positive enclosure endpoint; increase n_subintervals or dps."],
                program_dict=program.to_dict(),
            )

        gamma2_lo_iv = iv.mpf(gamma2_lo_mpf)
        gamma2_hi_iv = iv.mpf(gamma2_hi_mpf)
        km1_iv = iv.mpf(k - 1)

        mgf_hi_cache: dict[Fraction, Any] = {}
        q_lo_list: list[Any] = []
        G_layer_lo_list: list[Any] = []

        for u_f, th_f, g_idx in zip(u_fracs, th_fracs, layer_indices):
            G_layer_lo_list.append(iv.mpf(G_lo_prefix[g_idx].a))
            if th_f == 0:
                q_lo_list.append(iv.mpf(0))
                continue

            if th_f not in mgf_hi_cache:
                th_iv = _exact_to_iv(th_f)
                num_hi_sum = iv.mpf(0)

                for i, atom in enumerate(program.atoms):
                    c2_iv = c2_ivs[i]
                    rate_f = th_f - 2 * atom.B
                    rate_iv = th_iv - two * B_ivs[i]
                    if atom.family == "shifted_exp":
                        for j in range(N):
                            _, seg_hi = _exp_segment_bounds_iv(
                                rate_f,
                                rate_iv,
                                ts_iv[j],
                                ts_iv[j + 1],
                                tms_iv[j],
                                hs_iv[j],
                                hs_float[j],
                            )
                            num_hi_sum = num_hi_sum + c2_iv * seg_hi
                    else:
                        e_vals = [iv.exp(rate_iv * tj) for tj in ts_iv]
                        p2b_i = p2b_lists[i]
                        r2b_i = r2b_lists[i]
                        for j in range(N):
                            slope = (e_vals[j + 1] - e_vals[j]) / hs_iv[j]
                            num_hi_sum = num_hi_sum + c2_iv * (
                                e_vals[j] * p2b_i[j] + slope * r2b_i[j]
                            )

                if has_cross:
                    # exp(th * t) * 2 * g_i(t) * g_j(t) is log-convex -> trapezoid upper bound.
                    eth_vals = [iv.exp(th_iv * tj) for tj in ts_iv]
                    for j in range(N):
                        f0 = eth_vals[j] * cross_end[j]
                        f1 = eth_vals[j + 1] * cross_end[j + 1]
                        num_hi_sum = num_hi_sum + half * hs_iv[j] * (f0 + f1)

                mgf_iv = iv.mpf(num_hi_sum.b) / gamma2_lo_iv
                mgf_hi_cache[th_f] = iv.mpf(mgf_iv.b)

            th_iv = _exact_to_iv(th_f)
            u_iv = _exact_to_iv(u_f)
            mgf_hi_iv = mgf_hi_cache[th_f]
            log_p_iv = -th_iv * (one - u_iv) + km1_iv * iv.log(mgf_hi_iv)
            if log_p_iv.b >= 0:
                q_lo = iv.mpf(0)
            else:
                p_hi_iv = iv.exp(iv.mpf(log_p_iv.b))
                q_cand = one - iv.mpf(p_hi_iv.b)
                q_lo = iv.mpf(q_cand.a) if q_cand.a > 0 else iv.mpf(0)
            q_lo_list.append(q_lo)

        M = len(q_lo_list)
        q_mono: list[Any] = [q_lo_list[0]]
        for idx in range(1, M):
            if q_lo_list[idx].a < q_mono[-1].a:
                q_mono.append(iv.mpf(q_lo_list[idx].a))
            else:
                q_mono.append(q_mono[-1])

        eff_lo_iv = (G_layer_lo_list[-1] ** 2) * q_mono[-1]
        for idx in range(M - 1):
            dq_iv = q_mono[idx] - q_mono[idx + 1]
            if dq_iv.a > 0:
                eff_lo_iv = eff_lo_iv + (G_layer_lo_list[idx] ** 2) * iv.mpf(dq_iv.a)

        mk_lo_iv = iv.mpf(k) * iv.mpf(eff_lo_iv.a) / gamma2_hi_iv
        mk_lo_mpf = mk_lo_iv.a
        thresh_iv = _exact_to_iv(thresh_frac)
        certified = bool(mk_lo_mpf > thresh_iv.b)
        elapsed = time.perf_counter() - t_start

        diags = [
            f"Functional program iv ({program.structure_signature}, dps={dps}, N={N}, layers={M}, theta={theta}):",
            f"gamma1_lo = {_iv_endpoint_str(G_lo_prefix[N], upper=False, digits=14)}, "
            f"gamma2 in [{_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=14)}, "
            f"{_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=14)}]",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_lo_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {eff_threshold:.6g}) in {elapsed:.3f}s.",
        ]

        return FunctionalCertResult(
            k=k,
            program_id=program.program_id,
            num_atoms=K,
            structure_signature=program.structure_signature,
            T_str=str(T_f),
            theta=theta,
            m=m,
            effective_threshold=eff_threshold,
            n_layers=M,
            n_subintervals=N,
            dps=dps,
            gamma1_lo=_iv_endpoint_str(G_lo_prefix[N], upper=False, digits=16),
            gamma2_lo=_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=16),
            gamma2_hi=_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=16),
            M_k_lower_bound=float(mk_lo_mpf),
            M_k_lower_bound_str=_iv_endpoint_str(mk_lo_iv, upper=False, digits=16),
            certified_above_threshold=certified,
            elapsed_seconds=elapsed,
            diagnostics=diags,
            program_dict=program.to_dict(),
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 4. AlphaEvolve-Style Functional Sieve Evolver & Report
# ---------------------------------------------------------------------------


@dataclass
class GenerationRecord:
    generation: int
    best_proxy_mk: float
    best_program_id: str
    best_num_atoms: int
    best_structure_signature: str
    best_mutation_op: str
    mean_proxy_mk: float
    atom_count_histogram: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuralTransition:
    generation: int
    from_signature: str
    to_signature: str
    mutation_op: str
    prev_best_proxy_mk: float
    new_best_proxy_mk: float
    program_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FunctionalEvolutionReport:
    k: int
    theta: float
    m: int | None
    effective_threshold: float
    seed: int
    generations: int
    population_size: int
    initial_best_proxy_mk: float
    final_best_proxy_mk: float
    winner_program: FunctionalSieveProgram
    winner_cert: FunctionalCertResult
    certified_candidates: list[FunctionalCertResult]
    generation_history: list[GenerationRecord]
    structural_transitions: list[StructuralTransition]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "theta": self.theta,
            "m": self.m,
            "effective_threshold": self.effective_threshold,
            "seed": self.seed,
            "generations": self.generations,
            "population_size": self.population_size,
            "initial_best_proxy_mk": self.initial_best_proxy_mk,
            "final_best_proxy_mk": self.final_best_proxy_mk,
            "winner_program": self.winner_program.to_dict(),
            "winner_cert": self.winner_cert.to_dict(),
            "certified_candidates": [c.to_dict() for c in self.certified_candidates],
            "generation_history": [g.to_dict() for g in self.generation_history],
            "structural_transitions": [t.to_dict() for t in self.structural_transitions],
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        lines = [
            f"# Functional-Space Sieve Evolution Report (k = {self.k})",
            "",
            f"- **Level of distribution** `theta`: `{self.theta}`"
            + (f" (m = {self.m})" if self.m is not None else ""),
            f"- **Effective threshold**: `{self.effective_threshold:.6f}`",
            f"- **Proxy progression**: `{self.initial_best_proxy_mk:.6f}` -> `{self.final_best_proxy_mk:.6f}`",
            f"- **Certified `mpmath.iv` lower bound**: `{self.winner_cert.M_k_lower_bound_str}` "
            f"({'CERTIFIED' if self.winner_cert.certified_above_threshold else 'BELOW THRESHOLD'})",
            f"- **Winner structure**: `{self.winner_program.structure_signature}`",
            f"- **Winner formula**: `{self.winner_program.describe()}`",
            f"- **Elapsed**: `{self.elapsed_seconds:.3f}s` (seed={self.seed})",
            "",
            "## Structural Transitions",
        ]
        if not self.structural_transitions:
            lines.append("- None (single structure dominated across all generations).")
        else:
            for tr in self.structural_transitions:
                lines.append(
                    f"- Gen {tr.generation}: `{tr.from_signature}` -> `{tr.to_signature}` "
                    f"via `{tr.mutation_op}` (`{tr.prev_best_proxy_mk:.5f}` -> `{tr.new_best_proxy_mk:.5f}`)"
                )
        lines.extend(
            [
                "",
                "## Evolution History",
                "| Gen | Best Proxy M_k | Structure | Op | Mean Proxy M_k |",
                "|---:|---:|---|---|---:|",
            ]
        )
        for rec in self.generation_history:
            lines.append(
                f"| {rec.generation} | {rec.best_proxy_mk:.6f} | "
                f"`{rec.best_structure_signature}` | `{rec.best_mutation_op}` | {rec.mean_proxy_mk:.6f} |"
            )
        return "\n".join(lines)


class FunctionalSieveEvolver:
    """AlphaEvolve-style structural + parametric evolver for FunctionalSieveProgram."""

    def __init__(
        self,
        *,
        max_atoms: int = 4,
        proxy_layers: int = 32,
        proxy_quad_nodes: int = 8,
    ) -> None:
        if max_atoms < 1:
            raise ValueError("max_atoms must be >= 1.")
        self.max_atoms = max_atoms
        self.proxy_layers = proxy_layers
        self.proxy_quad_nodes = proxy_quad_nodes

    def _seed_population(
        self,
        k: int,
        population_size: int,
        rng: random.Random,
    ) -> list[FunctionalSieveProgram]:
        """Generate a diverse initial population of feasible 1-atom programs."""
        log_k = math.log(max(k, 3))
        log_log_k = math.log(max(log_k, 1.5))
        alpha_base = max(2.5, log_k + log_log_k - 1.0)
        seeds: list[FunctionalSieveProgram] = []

        # Heuristic Maynard-regime 1-atom exp_power seeds with (k-1)*E[X] < 1.
        templates = [
            (alpha_base - 0.5, 0.0, 1.0, 0.70),
            (alpha_base + 0.3, 4.0, 0.98, 0.75),
            (alpha_base + 1.0, 12.0, 0.96, 0.80),
            (alpha_base + 1.5, 20.0, 1.02, 0.85),
        ]
        for idx, (alpha_v, B_v, beta_v, t_frac_scale) in enumerate(templates):
            if len(seeds) >= population_size:
                break
            alpha_clamped = max(1.8, min(28.0, alpha_v))
            ea = math.exp(alpha_clamped)
            c_mu = (ea / ((ea - 1.0) ** 2)) * (alpha_clamped - 1.0 + 1.0 / ea)
            T_max = 1.0 / (1.0 + (k - 1) * c_mu)
            T_v = min(0.65, max(1e-3, T_max * t_frac_scale))
            A_v = math.expm1(alpha_clamped) / T_v
            seeds.append(
                FunctionalSieveProgram.from_single_pole(
                    A=_quantize_fraction(A_v, 6),
                    B=_quantize_fraction(B_v, 5),
                    beta=_quantize_fraction(beta_v, 5),
                    T=_quantize_fraction(T_v, 5),
                    program_id=f"gen0_seed_{idx}",
                )
            )

        # Add one feasible pure shifted_exp seed (E[X] ~ 1/(2B) => B ~ 0.8*k).
        if len(seeds) < population_size:
            seeds.append(
                FunctionalSieveProgram(
                    atoms=(
                        SieveAtom(
                            family="shifted_exp",
                            c=Fraction(1),
                            B=_quantize_fraction(max(2.0, 0.85 * k), 5),
                        ),
                    ),
                    T=_quantize_fraction(0.20, 5),
                    program_id="gen0_shifted_exp",
                    mutation_op="init_shifted_exp",
                )
            )

        # Fill remaining slots by perturbing base templates.
        while len(seeds) < population_size:
            parent = seeds[rng.randrange(len(seeds))]
            child = mutate_perturb_params(
                parent,
                rng,
                scale=0.30,
                program_id=f"gen0_rand_{len(seeds)}",
            )
            seeds.append(child)

        return seeds

    def _score_proxy(self, program: FunctionalSieveProgram, k: int) -> float:
        mk_est, _, _ = compute_layers_and_thetas_program(
            program,
            k,
            n_layers=self.proxy_layers,
            quad_nodes=self.proxy_quad_nodes,
        )
        return mk_est

    def _mutate_once(
        self,
        parent: FunctionalSieveProgram,
        rng: random.Random,
        program_id: str,
        scale: float,
    ) -> FunctionalSieveProgram:
        r = rng.random()
        if r < 0.48:
            return mutate_perturb_params(parent, rng, scale=scale, program_id=program_id)
        if r < 0.74 and parent.num_atoms < self.max_atoms:
            return mutate_add_atom(parent, rng, program_id=program_id)
        if r < 0.88:
            return mutate_swap_family(parent, rng, program_id=program_id)
        if parent.num_atoms > 1:
            return mutate_prune_atom(parent, rng, program_id=program_id)
        return mutate_perturb_params(parent, rng, scale=scale, program_id=program_id)

    def evolve(
        self,
        k: int,
        *,
        threshold: float | None = None,
        theta: float = 0.5,
        m: int | None = None,
        generations: int = 8,
        population_size: int = 10,
        elite_size: int = 3,
        top_k_certify: int = 2,
        cert_layers: int = 48,
        cert_subintervals: int = 128,
        cert_dps: int = 35,
        seed: int = 42,
        initial_programs: Sequence[FunctionalSieveProgram] | None = None,
    ) -> FunctionalEvolutionReport:
        """Run deterministic structural + parametric evolution and certify the top candidates."""
        t_start = time.perf_counter()
        if k < 2:
            raise ValueError("k must be >= 2.")
        if generations < 1:
            raise ValueError("generations must be >= 1.")
        if population_size < 2:
            raise ValueError("population_size must be >= 2.")
        if elite_size < 1 or elite_size >= population_size:
            raise ValueError("elite_size must satisfy 1 <= elite_size < population_size.")
        if top_k_certify < 1:
            raise ValueError("top_k_certify must be >= 1.")

        if threshold is not None:
            eff_threshold = float(threshold)
        else:
            if m is None or m < 2:
                raise ValueError("Provide either an explicit `threshold` or `m >= 2`.")
            eff_threshold = effective_maynard_threshold(m, theta)

        rng = random.Random(seed)
        if initial_programs is not None and len(initial_programs) > 0:
            population = list(initial_programs)[:population_size]
            while len(population) < population_size:
                parent = population[rng.randrange(len(population))]
                population.append(
                    mutate_perturb_params(
                        parent,
                        rng,
                        scale=0.3,
                        program_id=f"gen0_ext_{len(population)}",
                    )
                )
        else:
            population = self._seed_population(k, population_size, rng)

        score_cache: dict[str, float] = {}

        def get_score(prog: FunctionalSieveProgram) -> float:
            if prog.program_id not in score_cache:
                score_cache[prog.program_id] = self._score_proxy(prog, k)
            return score_cache[prog.program_id]

        # Track best-ever candidates across all generations for final certification.
        archive: dict[str, tuple[float, FunctionalSieveProgram]] = {}
        generation_history: list[GenerationRecord] = []
        structural_transitions: list[StructuralTransition] = []

        prev_best_sig: str | None = None
        prev_best_mk: float = -1.0
        initial_best_mk: float = 0.0

        for gen in range(generations):
            scored = [(get_score(p), -1e-6 * p.num_atoms, p) for p in population]
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

            for mk_val, _, prog in scored:
                if prog.program_id not in archive or mk_val > archive[prog.program_id][0]:
                    archive[prog.program_id] = (mk_val, prog)

            best_mk, _, best_prog = scored[0]
            if gen == 0:
                initial_best_mk = best_mk

            if prev_best_sig is None:
                prev_best_sig = best_prog.structure_signature
                prev_best_mk = best_mk
            elif best_mk > prev_best_mk + 1e-12:
                if best_prog.structure_signature != prev_best_sig:
                    structural_transitions.append(
                        StructuralTransition(
                            generation=gen,
                            from_signature=prev_best_sig,
                            to_signature=best_prog.structure_signature,
                            mutation_op=best_prog.mutation_op,
                            prev_best_proxy_mk=prev_best_mk,
                            new_best_proxy_mk=best_mk,
                            program_id=best_prog.program_id,
                        )
                    )
                    prev_best_sig = best_prog.structure_signature
                prev_best_mk = best_mk

            hist: dict[int, int] = {}
            for _, _, prog in scored:
                hist[prog.num_atoms] = hist.get(prog.num_atoms, 0) + 1
            mean_mk = float(sum(item[0] for item in scored) / len(scored))

            generation_history.append(
                GenerationRecord(
                    generation=gen,
                    best_proxy_mk=best_mk,
                    best_program_id=best_prog.program_id,
                    best_num_atoms=best_prog.num_atoms,
                    best_structure_signature=best_prog.structure_signature,
                    best_mutation_op=best_prog.mutation_op,
                    mean_proxy_mk=mean_mk,
                    atom_count_histogram=dict(sorted(hist.items())),
                )
            )

            if gen == generations - 1:
                break

            # Anneal mutation scale over generations.
            scale = max(0.06, 0.28 * (1.0 - 0.7 * (gen / max(1, generations - 1))))
            elites = [item[2] for item in scored[:elite_size]]
            next_pop: list[FunctionalSieveProgram] = list(elites)

            child_idx = 0
            while len(next_pop) < population_size:
                parent = elites[rng.randrange(len(elites))]
                child = self._mutate_once(
                    parent,
                    rng,
                    program_id=f"gen{gen + 1}_c{child_idx}",
                    scale=scale,
                )
                next_pop.append(child)
                child_idx += 1

            population = next_pop

        # Certify the top_k_certify distinct candidates in outward-rounded mpmath.iv.
        ranked_archive = sorted(archive.values(), key=lambda pair: pair[0], reverse=True)
        top_candidates = [prog for _, prog in ranked_archive[:top_k_certify]]

        cert_pairs: list[tuple[FunctionalSieveProgram, FunctionalCertResult]] = []
        for cand in top_candidates:
            cert = certify_functional_program_iv(
                cand,
                k=k,
                threshold=threshold,
                theta=theta,
                m=m,
                n_layers=cert_layers,
                n_subintervals=cert_subintervals,
                dps=cert_dps,
            )
            cert_pairs.append((cand, cert))

        cert_pairs.sort(key=lambda pair: pair[1].M_k_lower_bound, reverse=True)
        winner_prog, winner_cert = cert_pairs[0]
        final_best_mk = ranked_archive[0][0]
        elapsed = time.perf_counter() - t_start

        return FunctionalEvolutionReport(
            k=k,
            theta=theta,
            m=m,
            effective_threshold=eff_threshold,
            seed=seed,
            generations=generations,
            population_size=population_size,
            initial_best_proxy_mk=initial_best_mk,
            final_best_proxy_mk=final_best_mk,
            winner_program=winner_prog,
            winner_cert=winner_cert,
            certified_candidates=[c for _, c in cert_pairs],
            generation_history=generation_history,
            structural_transitions=structural_transitions,
            elapsed_seconds=elapsed,
        )
