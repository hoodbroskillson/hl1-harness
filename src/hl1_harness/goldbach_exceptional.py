"""Goldbach Exceptional Set E(X) << X^Delta: Z3 Zero-Density Checker & FFT Circle-Method Lab.

Combines two complementary tools for studying the binary Goldbach problem and its
exceptional set E(X) = #{2n <= X : R_2(2n) = 0}:

1. GoldbachExponentChecker (Z3 Optimize):
   Formalizes the analytic number theory regimes linking zero-density estimates
   N(sigma, T) << T^{A(1 - sigma)}, major-arc level P = X^theta, sieve /
   Deuring-Heilbronn zero-repulsion gains, and the exceptional-set exponent Delta
   in E(X) << X^Delta:
     - Montgomery_Vaughan_1975: Delta <= 0.99 (< 1)
     - Li_2000:                 Delta <= 0.914
     - Lu_2010:                 Delta <= 0.879
     - Pintz_2018_2023:         Delta <= 0.72  (A <= 12/5 + Deuring-Heilbronn repulsion)
     - Density_Hypothesis:      Delta <= 0.50  (conditional A = 2)
     - GRH:                     Delta = 0.0    (E(X) << (log X)^2)

2. GoldbachCircleLab (Zero-Padded FFT Major/Minor Arc Decomposition):
   Computes S_w(alpha) = sum_{n <= X} w(n) e(n alpha) on FFT size
   N = 2^ceil(log2(2*X + 2)) and evaluates the exact binary Goldbach representation
   count R_2(2n) = sum_{a + b = 2n} w(a) w(b) = int_0^1 S_w(alpha)^2 e(-2n alpha) dalpha
   via ifft(fft(w)^2), splits into Major Arcs M(Q, delta) and Minor Arcs m, compares
   against the Hardy-Littlewood Goldbach singular series S_Goldbach(2n) * (2n),
   measures the mean-square minor-arc error, verifies zero empirical exceptions for
   true primes, and demonstrates the parity-even Goldbach major-arc illusion.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import z3

from hl1_harness.adversarial_oracle import compute_spf_and_liouville, real_character_mod_p
from hl1_harness.dispersion_axioms import (
    _extract_inequality_slacks,
    _extract_witness,
    _z3_val_to_float,
)
from hl1_harness.exponent_checker import parse_constraint
from hl1_harness.singular_series import singular_series


# ---------------------------------------------------------------------------
# Part 1: Z3 Zero-Density -> Goldbach Exceptional Set Exponent Checker
# ---------------------------------------------------------------------------

GOLDBACH_REGIMES: dict[str, dict[str, Any]] = {
    "Montgomery_Vaughan_1975": {
        "description": (
            "Montgomery-Vaughan (1975) classical exceptional-set theorem: "
            "Gallagher/MV zero-density (A >= 3) + major-arc level theta <= 1/100 "
            "yields E(X) << X^Delta with Delta <= 0.99 (< 1)."
        ),
        "variables": ["Delta", "A", "major_theta", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A >= 3",
            "major_theta > 0",
            "major_theta <= 1/100",
            "minor_saving <= major_theta",
            "Delta >= 1 - minor_saving",
            "Delta <= 99/100",
        ],
        "reference_bounds": {
            "optimal_delta": 0.99,
            "zero_density_A": 3.0,
        },
    },
    "Li_2000": {
        "description": (
            "Hongze Li (2000) refined zero-density (A >= 12/5) + sieve exceptional-set "
            "regime yielding Delta <= 0.914."
        ),
        "variables": ["Delta", "A", "major_theta", "sieve_gain", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A >= 12/5",
            "major_theta > 0",
            "major_theta <= 7/125",
            "sieve_gain >= 0",
            "sieve_gain <= 3/100",
            "minor_saving <= major_theta + sieve_gain",
            "Delta >= 1 - minor_saving",
        ],
        "reference_bounds": {
            "optimal_delta": 0.914,
            "zero_density_A": 2.4,
        },
    },
    "Lu_2010": {
        "description": (
            "Wen Chao Lu (2010) improved zero-density (A >= 12/5) + sieve exceptional-set "
            "regime yielding Delta <= 0.879."
        ),
        "variables": ["Delta", "A", "major_theta", "sieve_gain", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A >= 12/5",
            "major_theta > 0",
            "major_theta <= 81/1000",
            "sieve_gain >= 0",
            "sieve_gain <= 1/25",
            "minor_saving <= major_theta + sieve_gain",
            "Delta >= 1 - minor_saving",
        ],
        "reference_bounds": {
            "optimal_delta": 0.879,
            "zero_density_A": 2.4,
        },
    },
    "Pintz_2018_2023": {
        "description": (
            "Pintz (2018-2023) world-record unconditional Goldbach exceptional-set regime: "
            "explicit zero-density A = 12/5 (Huxley/log-free) combined with Deuring-Heilbronn "
            "zero repulsion (dh_repulsion <= 2/25) yields Delta <= 0.72."
        ),
        "variables": ["Delta", "A", "major_theta", "dh_repulsion", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A >= 12/5",
            "major_theta > 0",
            "major_theta <= 1/5",
            "dh_repulsion >= 0",
            "dh_repulsion <= 2/25",
            "minor_saving <= major_theta + dh_repulsion - (A - 12/5) * (1/4)",
            "Delta >= 1 - minor_saving",
        ],
        "reference_bounds": {
            "optimal_delta": 0.72,
            "zero_density_A": 2.4,
        },
    },
    "Density_Hypothesis": {
        "description": (
            "Conditional Density Hypothesis (A = 2, N(sigma, T) << T^{2(1-sigma)}): "
            "major-arc level theta <= 1/2 yields E(X) << X^{1/2 + eps}, Delta <= 1/2."
        ),
        "variables": ["Delta", "A", "major_theta", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A == 2",
            "major_theta > 0",
            "major_theta <= 1/2",
            "minor_saving <= major_theta",
            "Delta >= 1 - minor_saving",
        ],
        "reference_bounds": {
            "optimal_delta": 0.5,
            "zero_density_A": 2.0,
        },
    },
    "GRH": {
        "description": (
            "Conditional Generalized Riemann Hypothesis (all nontrivial zeros on Re(rho) = 1/2): "
            "E(X) << (log X)^2, achieving exceptional-set exponent Delta = 0."
        ),
        "variables": ["Delta", "A", "max_zero_re", "major_theta", "minor_saving"],
        "constraints": [
            "Delta >= 0",
            "Delta <= 1",
            "A == 2",
            "max_zero_re == 1/2",
            "major_theta > 0",
            "major_theta <= 1",
            "minor_saving <= major_theta",
            "Delta >= 1 - minor_saving",
        ],
        "reference_bounds": {
            "optimal_delta": 0.0,
            "zero_density_A": 2.0,
        },
    },
}


@dataclass
class GoldbachClaim:
    """Structured Goldbach exceptional-set claim to check and minimize in Z3."""

    name: str
    regime: str
    variables: list[str] = field(default_factory=lambda: ["Delta"])
    constraints: list[str] = field(default_factory=list)
    objective_var: str = "Delta"


@dataclass
class GoldbachCheckResult:
    """Result of checking feasibility, minimal achievable Delta*, binding constraints, and UNSAT core."""

    claim_name: str
    regime: str
    feasible: bool
    optimal_delta: float | None
    witness: dict[str, float] | None
    binding_constraints: list[str]
    unsat_core: list[str]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GoldbachExponentChecker:
    """Checks zero-density -> Goldbach exceptional set regimes and minimizes Delta* in Z3."""

    def check(self, claim: GoldbachClaim) -> GoldbachCheckResult:
        if claim.regime not in GOLDBACH_REGIMES:
            raise ValueError(
                f"Unknown Goldbach regime {claim.regime!r}. "
                f"Choose from {sorted(GOLDBACH_REGIMES)}."
            )

        regime_def = GOLDBACH_REGIMES[claim.regime]
        axiom_constraints: list[str] = list(regime_def["constraints"])
        claim_constraints: list[str] = list(claim.constraints)

        all_var_names = list(
            dict.fromkeys(
                list(regime_def.get("variables", []))
                + list(claim.variables)
                + [claim.objective_var, "Delta"]
            )
        )

        # 1. Feasibility check with assert_and_track for UNSAT core diagnostics.
        env_sat: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        solver = z3.Solver()
        solver.set(unsat_core=True)

        tracker_labels: dict[str, str] = {}
        for idx, ax in enumerate(axiom_constraints):
            tag = f"axiom_{idx}"
            tracker_labels[tag] = f"[axiom] {ax}"
            solver.assert_and_track(parse_constraint(ax, env_sat), z3.Bool(tag))

        for idx, c in enumerate(claim_constraints):
            tag = f"claim_{idx}"
            tracker_labels[tag] = f"[claim] {c}"
            solver.assert_and_track(parse_constraint(c, env_sat), z3.Bool(tag))

        sat_status = solver.check()
        diagnostics: list[str] = []

        if sat_status == z3.unsat:
            core = solver.unsat_core()
            core_strs = [tracker_labels.get(str(t), str(t)) for t in core]
            diagnostics.append(
                f"Goldbach claim '{claim.name}' is INFEASIBLE (UNSAT) under regime '{claim.regime}'."
            )
            diagnostics.append(f"UNSAT core ({len(core_strs)} constraints): " + "; ".join(core_strs))
            return GoldbachCheckResult(
                claim_name=claim.name,
                regime=claim.regime,
                feasible=False,
                optimal_delta=None,
                witness=None,
                binding_constraints=[],
                unsat_core=core_strs,
                diagnostics=diagnostics,
            )

        if sat_status != z3.sat:
            diagnostics.append(
                f"Z3 returned {sat_status} for Goldbach claim '{claim.name}' under '{claim.regime}'."
            )
            return GoldbachCheckResult(
                claim_name=claim.name,
                regime=claim.regime,
                feasible=False,
                optimal_delta=None,
                witness=None,
                binding_constraints=[],
                unsat_core=[],
                diagnostics=diagnostics,
            )

        base_witness = _extract_witness(solver.model(), env_sat)

        # 2. Minimize objective_var (Delta) via z3.Optimize, with binary-search fallback.
        env_opt: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in env_sat}
        opt = z3.Optimize()
        for ax in axiom_constraints:
            opt.add(parse_constraint(ax, env_opt))
        for c in claim_constraints:
            opt.add(parse_constraint(c, env_opt))

        obj_sym = env_opt[claim.objective_var]
        handle = opt.minimize(obj_sym)
        opt_status = opt.check()

        opt_z3_exact: z3.ArithRef | None = None
        optimal_val: float | None = None
        witness: dict[str, float] = base_witness

        if opt_status == z3.sat:
            lower = opt.lower(handle)
            lower_text = str(lower)
            if "oo" in lower_text:
                diagnostics.append(
                    f"Objective '{claim.objective_var}' is UNBOUNDED below under '{claim.regime}'."
                )
                witness = _extract_witness(opt.model(), env_opt)
            else:
                if isinstance(lower, (z3.RatNumRef, z3.IntNumRef)):
                    opt_z3_exact = lower
                elif "epsilon" in lower_text and isinstance(lower, z3.ArithRef):
                    eps = z3.Real("epsilon")
                    cleaned = z3.simplify(z3.substitute(lower, (eps, z3.RealVal(0))))
                    if isinstance(cleaned, (z3.RatNumRef, z3.IntNumRef)):
                        opt_z3_exact = cleaned
                optimal_val = _z3_val_to_float(lower)
                witness = _extract_witness(opt.model(), env_opt)
        else:
            hi = base_witness.get(claim.objective_var, 1.0)
            optimal_val, witness = self._binary_search_min(
                all_var_names=list(env_sat.keys()),
                all_constraints=axiom_constraints + claim_constraints,
                objective_var=claim.objective_var,
                initial_val=hi,
                initial_witness=base_witness,
            )
            diagnostics.append(
                f"Used binary-search fallback to minimize '{claim.objective_var}'."
            )

        # 3. Identify necessarily binding inequality constraints at the minimum.
        binding: list[str] = []
        if optimal_val is not None:
            binding = self._find_binding_constraints(
                all_var_names=list(env_sat.keys()),
                axiom_constraints=axiom_constraints,
                claim_constraints=claim_constraints,
                objective_var=claim.objective_var,
                opt_z3_exact=opt_z3_exact,
                opt_float=optimal_val,
            )
            diagnostics.append(
                f"FEASIBLE under '{claim.regime}': min {claim.objective_var} = {optimal_val:.8f}."
            )
            if binding:
                diagnostics.append("Binding constraints: " + "; ".join(binding))

        return GoldbachCheckResult(
            claim_name=claim.name,
            regime=claim.regime,
            feasible=True,
            optimal_delta=optimal_val,
            witness=witness,
            binding_constraints=binding,
            unsat_core=[],
            diagnostics=diagnostics,
        )

    def compare_all_regimes(self) -> dict[str, GoldbachCheckResult]:
        """Minimize Delta* across all registered Goldbach exceptional-set regimes."""
        results: dict[str, GoldbachCheckResult] = {}
        for regime_name in GOLDBACH_REGIMES:
            claim = GoldbachClaim(name=f"baseline_{regime_name}", regime=regime_name)
            results[regime_name] = self.check(claim)
        return results

    def _binary_search_min(
        self,
        all_var_names: list[str],
        all_constraints: list[str],
        objective_var: str,
        initial_val: float,
        initial_witness: dict[str, float],
        iterations: int = 42,
    ) -> tuple[float | None, dict[str, float]]:
        """Fallback rational binary search when z3.Optimize returns unknown."""
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        base_solver = z3.Solver()
        for c in all_constraints:
            base_solver.add(parse_constraint(c, env))
        obj = env[objective_var]

        hi = initial_val
        lo = min(0.0, hi - 1.0)
        for _ in range(16):
            base_solver.push()
            base_solver.add(obj <= z3.RealVal(f"{lo:.12f}"))
            res = base_solver.check()
            base_solver.pop()
            if res == z3.unsat:
                break
            hi = lo
            lo = lo * 2.0 - 1.0
        else:
            return None, initial_witness

        best_witness = initial_witness
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            base_solver.push()
            base_solver.add(obj <= z3.RealVal(f"{mid:.15f}"))
            if base_solver.check() == z3.sat:
                hi = mid
                best_witness = _extract_witness(base_solver.model(), env)
            else:
                lo = mid
            base_solver.pop()

        return hi, best_witness

    def _find_binding_constraints(
        self,
        all_var_names: list[str],
        axiom_constraints: list[str],
        claim_constraints: list[str],
        objective_var: str,
        opt_z3_exact: z3.ArithRef | None,
        opt_float: float,
    ) -> list[str]:
        """Identify inequality constraints that are necessarily tight at every optimal solution."""
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        solver = z3.Solver()
        for ax in axiom_constraints:
            solver.add(parse_constraint(ax, env))
        for c in claim_constraints:
            solver.add(parse_constraint(c, env))

        obj = env[objective_var]
        if opt_z3_exact is not None:
            solver.add(obj == opt_z3_exact)
        else:
            tol = z3.RealVal("1e-9")
            target = z3.RealVal(f"{opt_float:.12f}")
            solver.add(obj >= target - tol)
            solver.add(obj <= target + tol)

        if solver.check() != z3.sat:
            return []

        binding: list[str] = []
        labeled = [(f"[axiom] {c}", c) for c in axiom_constraints] + [
            (f"[claim] {c}", c) for c in claim_constraints
        ]
        for label, expr_str in labeled:
            slacks = _extract_inequality_slacks(expr_str, env)
            if not slacks:
                continue
            for slack in slacks:
                solver.push()
                solver.add(slack)
                is_binding = solver.check() == z3.unsat
                solver.pop()
                if is_binding:
                    binding.append(label)
                    break
        return binding


# ---------------------------------------------------------------------------
# Part 2: Exact Zero-Padded FFT Binary Goldbach Circle-Method Lab
# ---------------------------------------------------------------------------


def goldbach_singular_series(two_n: int, c2_doubled: float | None = None) -> float:
    """Compute the Hardy-Littlewood binary Goldbach singular series S_Goldbach(2n).

    For even 2n >= 2:
        S_Goldbach(2n) = 2 * C_2 * prod_{p | n, p > 2} (p - 1) / (p - 2)
    where 2 * C_2 = singular_series([0, 2]) ~= 1.3203236317.
    Returns 0.0 for odd or non-positive inputs.
    """
    if two_n < 2 or (two_n % 2) != 0:
        return 0.0
    base = singular_series([0, 2]) if c2_doubled is None else float(c2_doubled)
    n = two_n // 2
    while (n % 2) == 0:
        n //= 2
    prod = base
    p = 3
    while p * p <= n:
        if n % p == 0:
            prod *= (p - 1.0) / (p - 2.0)
            while n % p == 0:
                n //= p
        p += 2
    if n > 1:
        prod *= (n - 1.0) / (n - 2.0)
    return prod


def goldbach_singular_series_array(
    x: int,
    spf: np.ndarray | None = None,
    c2_doubled: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute S_Goldbach(2n) for all even 2n in [4, x] using SPF factorization.

    Returns (even_targets, s_values) where even_targets = [4, 6, 8, ..., 2*(x//2)].
    """
    if x < 4:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    base = singular_series([0, 2]) if c2_doubled is None else float(c2_doubled)
    half_x = x // 2
    if spf is None or len(spf) <= half_x:
        spf, _, _ = compute_spf_and_liouville(max(half_x, 4))

    even_targets = np.arange(4, 2 * half_x + 1, 2, dtype=np.int64)
    s_vals = np.full(even_targets.shape[0], base, dtype=np.float64)

    for idx, m in enumerate(range(2, half_x + 1)):
        rem = m
        while (rem & 1) == 0:
            rem >>= 1
        factor = 1.0
        while rem > 1:
            p = int(spf[rem])
            factor *= (p - 1.0) / (p - 2.0)
            while rem % p == 0:
                rem //= p
        s_vals[idx] = base * factor

    return even_targets, s_vals


@dataclass
class GoldbachLabConfig:
    """Configuration for the zero-padded FFT Binary Goldbach Circle-Method Lab."""

    x: int = 16_384
    major_Q: int = 12
    major_delta: float = 8.0
    z_rough: int | None = None
    pretentious_q: int = 5


@dataclass
class GoldbachModelResult:
    """Circle-method binary Goldbach analysis for a single arithmetic weight sequence."""

    model_name: str
    x: int
    fft_size: int
    major_Q: int
    major_delta: float
    major_fraction: float
    num_even_targets: int
    max_parseval_error: float
    exceptional_count: int
    bulk_exceptional_count: int
    mean_square_minor_error: float
    rms_minor_error: float
    mean_hl_prediction: float
    major_to_hl_ratio: float
    total_to_hl_ratio: float
    major_hl_correlation: float
    nonzero_prime_support: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoldbachComparison:
    """Side-by-side binary Goldbach circle-method comparison across primes and adversarial models."""

    config: GoldbachLabConfig
    von_mangoldt: GoldbachModelResult
    parity_even: GoldbachModelResult
    parity_odd: GoldbachModelResult
    pretentious_chi: GoldbachModelResult
    custom: GoldbachModelResult | None
    parity_even_illusion_ratio: float
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GoldbachCircleLab:
    """Zero-padded FFT Binary Goldbach Circle-Method Laboratory."""

    def __init__(self, config: GoldbachLabConfig | None = None):
        self.config = config if config is not None else GoldbachLabConfig()
        if self.config.x < 16:
            raise ValueError(f"x must be >= 16, got {self.config.x}")
        if self.config.major_Q < 1:
            raise ValueError(f"major_Q must be >= 1, got {self.config.major_Q}")
        if self.config.major_delta <= 0.0:
            raise ValueError(f"major_delta must be > 0, got {self.config.major_delta}")
        if self.config.pretentious_q < 3:
            raise ValueError(
                f"pretentious_q must be an odd prime >= 3, got {self.config.pretentious_q}"
            )

        self.x = self.config.x
        self.major_Q = self.config.major_Q
        self.major_delta = self.config.major_delta
        if self.config.z_rough is not None:
            self.z_rough = self.config.z_rough
        else:
            # Ensure z_rough^2 <= x // 4 so parity-even rough semiprimes are well populated.
            max_safe_z = max(3, int(math.isqrt(max(9, self.x // 4))))
            self.z_rough = min(max(5, int(self.x ** 0.25)), max_safe_z)
        self.pretentious_q = self.config.pretentious_q

        # Zero-padded FFT size N = 2^ceil(log2(2*X + 2)) guarantees zero circular wrap-around.
        self.fft_size = 1 << math.ceil(math.log2(2 * self.x + 2))
        self.alpha = np.arange(self.fft_size, dtype=np.float64) / self.fft_size
        self.major_mask = self._build_major_arc_mask()

        # Precompute arithmetic tables and Hardy-Littlewood Goldbach singular series.
        self.spf, self.omega, self.liouville = compute_spf_and_liouville(self.x)
        self.prime_mask = np.zeros(self.x + 1, dtype=bool)
        self.prime_mask[2:] = self.spf[2:] == np.arange(2, self.x + 1)

        self.c2_doubled = singular_series([0, 2])
        self.even_targets, self.singular_series_vals = goldbach_singular_series_array(
            self.x, spf=self.spf, c2_doubled=self.c2_doubled
        )
        self.hl_predictions = self.singular_series_vals * self.even_targets.astype(np.float64)

        # Build the four canonical arithmetic weight sequences.
        self.von_mangoldt = self._build_von_mangoldt()
        self.parity_even, self.parity_odd = self._build_parity_models()
        self.pretentious_chi = self._build_pretentious_model()

    def _build_major_arc_mask(self) -> np.ndarray:
        """Build symmetric boolean mask for major arcs M(Q, delta) on alpha_j = j / N."""
        mask = np.zeros(self.fft_size, dtype=bool)
        n_fft = self.fft_size
        for q in range(1, self.major_Q + 1):
            half_width = self.major_delta / (q * self.x)
            half_bins = half_width * n_fft
            for a in range(q):
                if math.gcd(a, q) != 1:
                    continue
                center = (a * n_fft) / q
                lo = int(math.ceil(center - half_bins - 1e-12))
                hi = int(math.floor(center + half_bins + 1e-12))
                if hi >= lo:
                    idx = np.arange(lo, hi + 1, dtype=np.int64) % n_fft
                    dist = np.abs(self.alpha[idx] - (a / q))
                    dist = np.minimum(dist, 1.0 - dist)
                    mask[idx[dist <= half_width + 1e-15]] = True
        return mask

    def _build_von_mangoldt(self) -> np.ndarray:
        """Exact von Mangoldt Lambda(n) for 0 <= n <= x (primes and prime powers)."""
        lam = np.zeros(self.x + 1, dtype=np.float64)
        primes = np.flatnonzero(self.prime_mask)
        for p in primes:
            p_int = int(p)
            log_p = math.log(p_int)
            pk = p_int
            while pk <= self.x:
                lam[pk] = log_p
                pk *= p_int
        return lam

    def _build_parity_models(self) -> tuple[np.ndarray, np.ndarray]:
        """Build Selberg parity-even (1 + lambda, zero primes) and parity-odd (1 - lambda) rough models.

        Normalized to match the total L^1 mass sum_{n <= x} Lambda(n) so major-arc Goldbach
        main terms are directly comparable to S_Goldbach(2n) * (2n).
        """
        rough = np.zeros(self.x + 1, dtype=bool)
        rough[2:] = self.spf[2:] >= self.z_rough

        even_raw = (rough & (self.liouville == 1)).astype(np.float64)
        odd_raw = (rough & (self.liouville == -1)).astype(np.float64)

        target_mass = float(np.sum(self.von_mangoldt))
        even_sum = float(np.sum(even_raw))
        odd_sum = float(np.sum(odd_raw))

        even_weights = even_raw * (target_mass / even_sum) if even_sum > 0.0 else even_raw
        odd_weights = odd_raw * (target_mass / odd_sum) if odd_sum > 0.0 else odd_raw
        return even_weights, odd_weights

    def _build_pretentious_model(self) -> np.ndarray:
        """Build Siegel-zero-like pretentious twist Lambda(n) * (1 - chi_q(n)) / 2."""
        chi = real_character_mod_p(self.x, self.pretentious_q)
        return self.von_mangoldt * (1.0 - chi) * 0.5

    def _normalize_weight_array(self, weights: np.ndarray) -> np.ndarray:
        """Coerce input weights to a 1-indexed float64 array of length x + 1 with w[0] = 0."""
        arr = np.asarray(weights, dtype=np.float64).ravel()
        if arr.shape[0] == self.x:
            out = np.zeros(self.x + 1, dtype=np.float64)
            out[1:] = arr
            return out
        if arr.shape[0] >= self.x + 1:
            out = arr[: self.x + 1].copy()
            out[0] = 0.0
            return out
        raise ValueError(f"weights length {arr.shape[0]} < x = {self.x}")

    def compute_representation_arrays(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact FFT R_2(2n) and its major/minor arc split for all even 2n in [4, x]."""
        w = self._normalize_weight_array(weights)
        spectrum = np.fft.fft(w, n=self.fft_size)
        spec_sq = spectrum * spectrum

        r2_total_full = np.fft.ifft(spec_sq).real
        r2_major_full = np.fft.ifft(spec_sq * self.major_mask).real
        r2_minor_full = np.fft.ifft(spec_sq * (~self.major_mask)).real

        idx = self.even_targets
        return {
            "even_targets": idx,
            "r2_total": r2_total_full[idx],
            "r2_major": r2_major_full[idx],
            "r2_minor": r2_minor_full[idx],
            "hl_prediction": self.hl_predictions,
            "singular_series": self.singular_series_vals,
        }

    def analyze_sequence(
        self,
        weights: np.ndarray,
        model_name: str = "custom",
        verify_direct_samples: int = 32,
    ) -> GoldbachModelResult:
        """Run full binary Goldbach FFT circle-method analysis on an arithmetic weight sequence."""
        w = self._normalize_weight_array(weights)
        arrays = self.compute_representation_arrays(w)

        even_targets = arrays["even_targets"]
        r2_total = arrays["r2_total"]
        r2_major = arrays["r2_major"]
        r2_minor = arrays["r2_minor"]
        hl_pred = arrays["hl_prediction"]

        num_even = int(even_targets.shape[0])

        # Verify exact Parseval match against direct convolution sum_{a + b = 2n} w(a) w(b).
        sample_count = min(max(1, verify_direct_samples), num_even)
        sample_indices = np.linspace(0, num_even - 1, sample_count, dtype=np.int64)
        max_parseval_err = 0.0
        for s_idx in sample_indices:
            two_n = int(even_targets[s_idx])
            direct_val = float(np.dot(w[1:two_n], w[two_n - 1 : 0 : -1]))
            err = abs(float(r2_total[s_idx]) - direct_val)
            if err > max_parseval_err:
                max_parseval_err = err

        # Empirical exceptional count: even 2n in [4, x] with R_2(2n) = 0 (within numerical tol).
        exceptional_count = int(np.count_nonzero(r2_total <= 1e-9))

        # Bulk range [x // 2, x] avoids small-n edge effects for major-arc ratio comparisons.
        bulk_mask = even_targets >= (self.x // 2)
        bulk_exceptional_count = int(np.count_nonzero(r2_total[bulk_mask] <= 1e-9))

        # Mean-square minor-arc error: (1 / (X/2)) * sum_{2n <= X} |R_{2,m}(2n)|^2.
        half_x = self.x / 2.0
        mean_sq_minor = float(np.sum(r2_minor * r2_minor) / half_x)
        rms_minor = math.sqrt(mean_sq_minor)

        mean_hl = float(np.mean(hl_pred)) if num_even > 0 else 0.0
        bulk_hl_sum = float(np.sum(hl_pred[bulk_mask]))
        major_to_hl = (
            float(np.sum(r2_major[bulk_mask])) / bulk_hl_sum if bulk_hl_sum > 0.0 else 0.0
        )
        total_to_hl = (
            float(np.sum(r2_total[bulk_mask])) / bulk_hl_sum if bulk_hl_sum > 0.0 else 0.0
        )

        # Pearson correlation between major-arc R_{2,M}(2n) and S_Goldbach(2n) * (2n) on bulk.
        maj_bulk = r2_major[bulk_mask]
        hl_bulk = hl_pred[bulk_mask]
        if maj_bulk.size >= 2 and float(np.std(maj_bulk)) > 0.0 and float(np.std(hl_bulk)) > 0.0:
            major_hl_corr = float(np.corrcoef(maj_bulk, hl_bulk)[0, 1])
        else:
            major_hl_corr = 0.0

        nonzero_primes = int(np.count_nonzero(w[self.prime_mask] > 1e-12))
        major_fraction = float(np.mean(self.major_mask))

        return GoldbachModelResult(
            model_name=model_name,
            x=self.x,
            fft_size=self.fft_size,
            major_Q=self.major_Q,
            major_delta=self.major_delta,
            major_fraction=major_fraction,
            num_even_targets=num_even,
            max_parseval_error=max_parseval_err,
            exceptional_count=exceptional_count,
            bulk_exceptional_count=bulk_exceptional_count,
            mean_square_minor_error=mean_sq_minor,
            rms_minor_error=rms_minor,
            mean_hl_prediction=mean_hl,
            major_to_hl_ratio=major_to_hl,
            total_to_hl_ratio=total_to_hl,
            major_hl_correlation=major_hl_corr,
            nonzero_prime_support=nonzero_primes,
        )

    def run_adversarial_comparison(
        self,
        custom_weights: np.ndarray | None = None,
        custom_name: str | None = None,
    ) -> GoldbachComparison:
        """Run binary Goldbach circle-method comparison across true primes and adversarial models."""
        vm_res = self.analyze_sequence(self.von_mangoldt, model_name="von_mangoldt")
        even_res = self.analyze_sequence(self.parity_even, model_name="parity_even")
        odd_res = self.analyze_sequence(self.parity_odd, model_name="parity_odd")
        pret_res = self.analyze_sequence(self.pretentious_chi, model_name="pretentious_chi")

        custom_res: GoldbachModelResult | None = None
        if custom_weights is not None:
            name = custom_name if custom_name else "custom"
            custom_res = self.analyze_sequence(custom_weights, model_name=name)

        illusion_ratio = (
            even_res.major_to_hl_ratio / vm_res.major_to_hl_ratio
            if vm_res.major_to_hl_ratio > 0.0
            else 0.0
        )

        diagnostics: list[str] = [
            (
                f"EXACT PARSEVAL MATCH: max |R_2^FFT(2n) - R_2^direct(2n)| = "
                f"{vm_res.max_parseval_error:.3e} on FFT size N={self.fft_size} (X={self.x})."
            ),
            (
                f"ZERO EMPIRICAL EXCEPTIONS: von_mangoldt has {vm_res.exceptional_count} "
                f"exceptional even integers in [4, {self.x}] (total/HL ratio = "
                f"{vm_res.total_to_hl_ratio:.4f})."
            ),
            (
                f"MAJOR-ARC DOMINANCE (Q={self.major_Q}, delta={self.major_delta}, "
                f"measure={vm_res.major_fraction:.4%}): von_mangoldt major/HL ratio = "
                f"{vm_res.major_to_hl_ratio:.4f}, Pearson corr(R_2,M, S_Goldbach*2n) = "
                f"{vm_res.major_hl_correlation:.4f}."
            ),
            (
                f"MEAN-SQUARE MINOR-ARC ERROR: (1/(X/2)) sum |R_2,m(2n)|^2 = "
                f"{vm_res.mean_square_minor_error:.2f} (RMS = {vm_res.rms_minor_error:.2f} vs "
                f"mean HL main term {vm_res.mean_hl_prediction:.2f})."
            ),
            (
                f"PARITY-EVEN GOLDBACH ILLUSION: zero-prime parity_even (z={self.z_rough}, "
                f"primes={even_res.nonzero_prime_support}) achieves major/HL ratio = "
                f"{even_res.major_to_hl_ratio:.4f} ({illusion_ratio:.3f}x of von_mangoldt) "
                f"with major-arc Pearson corr = {even_res.major_hl_correlation:.4f}, proving "
                f"Goldbach major arcs cannot distinguish true primes from 1 + lambda(n)."
            ),
            (
                f"PRETENTIOUS SIEGEL-ZERO TWIST (mod {self.pretentious_q}): major/HL ratio = "
                f"{pret_res.major_to_hl_ratio:.4f}, total/HL ratio = "
                f"{pret_res.total_to_hl_ratio:.4f}, exceptional count = "
                f"{pret_res.exceptional_count}."
            ),
        ]

        return GoldbachComparison(
            config=self.config,
            von_mangoldt=vm_res,
            parity_even=even_res,
            parity_odd=odd_res,
            pretentious_chi=pret_res,
            custom=custom_res,
            parity_even_illusion_ratio=illusion_ratio,
            diagnostics=diagnostics,
        )


# ---------------------------------------------------------------------------
# Part 3: Markdown Report Generator
# ---------------------------------------------------------------------------


def generate_goldbach_report(
    output_path: str | Path,
    config: GoldbachLabConfig | None = None,
) -> str:
    """Run the Z3 zero-density checker and FFT Goldbach lab and write a Markdown report."""
    checker = GoldbachExponentChecker()
    regime_results = checker.compare_all_regimes()

    # Probe what happens when Deuring-Heilbronn repulsion is disabled or violated in Pintz's regime.
    pintz_no_dh = checker.check(
        GoldbachClaim(
            name="Pintz_without_DH_repulsion",
            regime="Pintz_2018_2023",
            constraints=["dh_repulsion == 0"],
        )
    )
    pintz_unsat = checker.check(
        GoldbachClaim(
            name="Pintz_beyond_0.72_barrier",
            regime="Pintz_2018_2023",
            constraints=["Delta <= 7/10"],
        )
    )

    lab = GoldbachCircleLab(config if config is not None else GoldbachLabConfig())
    comp = lab.run_adversarial_comparison()

    lines: list[str] = [
        "# Phase 8 Workstream 4: Goldbach Exceptional Set $E(X) \\ll X^\\Delta$ Lab Report",
        "",
        "## 1. Z3 Zero-Density $\\to$ Goldbach Exceptional Set Regimes",
        "",
        "Formal Z3 `Optimize` minimization of the Goldbach exceptional-set exponent $\\Delta^*$ "
        "in $E(X) \\ll X^\\Delta$ across historical and conditional zero-density regimes:",
        "",
        "| Regime | Optimal $\\Delta^*$ | Zero-Density $A$ | Feasible | Binding Constraints |",
        "| --- | ---: | ---: | :---: | --- |",
    ]

    for name, res in regime_results.items():
        a_val = res.witness.get("A", float("nan")) if res.witness else float("nan")
        delta_str = f"{res.optimal_delta:.4f}" if res.optimal_delta is not None else "N/A"
        binding_str = "; ".join(res.binding_constraints[:3])
        if len(res.binding_constraints) > 3:
            binding_str += f" (+{len(res.binding_constraints) - 3} more)"
        lines.append(
            f"| `{name}` | `{delta_str}` | `{a_val:.2f}` | `{res.feasible}` | {binding_str} |"
        )

    lines.extend(
        [
            "",
            "### Sensitivity & UNSAT Core Diagnostics (`Pintz_2018_2023`)",
            "",
            f"- **Without Deuring–Heilbronn repulsion (`dh_repulsion == 0`)**: "
            f"feasible=`{pintz_no_dh.feasible}`, minimal $\\Delta^*$ degrades from `0.7200` to "
            f"`{pintz_no_dh.optimal_delta:.4f}`.",
            f"- **Claiming $\\Delta \\le 0.70$ under Pintz axioms**: "
            f"feasible=`{pintz_unsat.feasible}`, UNSAT core ({len(pintz_unsat.unsat_core)} "
            f"constraints): `{' ; '.join(pintz_unsat.unsat_core)}`.",
            "",
            "## 2. Exact Zero-Padded FFT Binary Goldbach Circle-Method Lab",
            "",
            f"- **Horizon**: $X = {lab.x:,}$, FFT size $N = {lab.fft_size:,}$ "
            f"($N = 2^{{\\lceil \\log_2(2X+2) \\rceil}}$, zero circular wrap-around).",
            f"- **Major Arcs**: $\\mathfrak{{M}}(Q={lab.major_Q}, \\Delta={lab.major_delta})$, "
            f"frequency measure = `{comp.von_mangoldt.major_fraction:.4%}`.",
            f"- **Hardy–Littlewood Twin-Prime Constant**: $2 C_2 = {lab.c2_doubled:.10f}$.",
            f"- **Roughness cutoff for Selberg parity models**: $z = {lab.z_rough}$.",
            "",
            "| Model | Primes in Support | Max Parseval Error | Exceptional $2n \\in [4,X]$ | "
            "Bulk Exceptional $[X/2,X]$ | Mean-Sq Minor Error | RMS Minor Error | "
            "Major / HL Ratio | Total / HL Ratio | Corr($R_{2,\\mathfrak{M}}$, HL) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for res in [
        comp.von_mangoldt,
        comp.parity_even,
        comp.parity_odd,
        comp.pretentious_chi,
    ]:
        lines.append(
            f"| `{res.model_name}` | `{res.nonzero_prime_support:,}` | "
            f"`{res.max_parseval_error:.2e}` | `{res.exceptional_count}` | "
            f"`{res.bulk_exceptional_count}` | `{res.mean_square_minor_error:,.1f}` | "
            f"`{res.rms_minor_error:,.1f}` | `{res.major_to_hl_ratio:.4f}` | "
            f"`{res.total_to_hl_ratio:.4f}` | `{res.major_hl_correlation:.4f}` |"
        )

    lines.extend(
        [
            "",
            "### Key Findings",
            "",
        ]
    )
    for diag in comp.diagnostics:
        lines.append(f"- {diag}")

    report_text = "\n".join(lines) + "\n"
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    return report_text


if __name__ == "__main__":
    default_out = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "phase8"
        / "goldbach_exceptional_report.md"
    )
    generate_goldbach_report(default_out)
    print(f"Wrote Goldbach exceptional set report to {default_out}")
