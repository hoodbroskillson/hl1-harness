"""Symbolic evolutionary search over Harman sieve trees, Circle Method mollifiers, and Z3 bilinear identities.

Implements Phase 5 Workstream 2:
1. HarmanTreeEvolver:
   - Evolves symbolic multi-region Harman/Chen Buchstab decomposition trees (`HarmanDecompositionSpec`)
     for `target="chen_P2"` or `target="twin_primes"`.
   - Every candidate is strictly audited by `HarmanSieveEvaluator.evaluate(...)`; illegal or
     parity-cheating trees are rejected.
2. MollifierEvolver:
   - Evolves Selberg-type Dirichlet-polynomial mollifiers
       m(n) = sum_{d | n, d <= D} mu(d) * P(1 - log(d) / log(D))
     applied as w(n) = Lambda(n) * m(n) (normalized to preserve total prime mass).
   - Evaluates each candidate on `CircleMethodLab` against both true primes and `parity_even`
     multiplied by the same mollifier, minimizing the Parseval barrier ratio while penalizing
     major-arc collapse.
3. BilinearIdentitySearcher:
   - Searches generalized Vaughan / Heath-Brown bilinear/trilinear identity splits
     (K, U_exp, V_exp, regime) mapped to formal `DispersionClaim` systems and optimized via Z3
     `DispersionChecker` across all four dispersion regimes.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from hl1_harness.circle_method import (
    ArcDecompositionResult,
    CircleMethodConfig,
    CircleMethodLab,
)
from hl1_harness.dispersion_axioms import (
    DISPERSION_REGIMES,
    DispersionChecker,
    DispersionCheckResult,
    DispersionClaim,
)
from hl1_harness.harman_sieve import (
    VALID_TARGETS,
    DecompositionRegion,
    HarmanDecompositionSpec,
    HarmanEvaluationResult,
    HarmanSieveEvaluator,
)


# ---------------------------------------------------------------------------
# 1. Symbolic Harman Tree Evolver
# ---------------------------------------------------------------------------


@dataclass
class HarmanEvolutionResult:
    """Result of evolutionary search over symbolic Harman/Chen Buchstab trees."""

    target: str
    generations: int
    best_net_lower_bound: float
    best_deficit: float
    best_spec: HarmanDecompositionSpec
    best_evaluation: HarmanEvaluationResult
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _HarmanTreeGenome:
    """Internal symbolic tree genome mapped deterministically to a HarmanDecompositionSpec."""

    sieve_alpha: float
    split_beta: float  # Used for chen_P2 1D/2D split point (<= 1/3)
    mid_split: float  # Sub-partition point inside 1D region
    use_role_reversal: bool  # Whether to include a legal 2D role_reversal_gain on twin_primes
    rr_a1_hi_frac: float  # Fraction of left semiprime flank used for 2D role reversal
    rr_a2_lo_frac: float  # Position inside Type II range for 2D role reversal a2_min
    rr_a2_hi_frac: float  # Position inside Type II range for 2D role reversal a2_max
    rr_weight: float  # Weight factor in [0.0, 1.0] for 2D role_reversal_gain


class HarmanTreeEvolver:
    """Evolves legal symbolic Harman-sieve Buchstab decomposition trees."""

    def __init__(
        self,
        evaluator: HarmanSieveEvaluator | None = None,
        *,
        seed: int = 42,
    ) -> None:
        self.evaluator = evaluator if evaluator is not None else HarmanSieveEvaluator()
        self.seed = seed

    def _clamp(self, val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def _build_spec_from_genome(
        self,
        genome: _HarmanTreeGenome,
        *,
        target: str,
        theta: float,
        type_ii_min: float,
        type_ii_max: float,
        name: str,
    ) -> HarmanDecompositionSpec:
        alpha = genome.sieve_alpha

        if target == "chen_P2":
            beta = self._clamp(genome.split_beta, alpha + 0.02, 1.0 / 3.0)
            mid = self._clamp(genome.mid_split, alpha + 0.01, beta - 0.01) if beta - alpha > 0.03 else 0.5 * (alpha + beta)

            regions: list[DecompositionRegion] = []
            if mid > alpha + 1e-6 and beta > mid + 1e-6:
                regions.append(
                    DecompositionRegion(
                        name="chen_1d_weighted_left",
                        kind="discarded_loss",
                        dim=1,
                        bounds={"a1_min": alpha, "a1_max": mid},
                        sign=-1,
                        weight_factor=0.5,
                    )
                )
                regions.append(
                    DecompositionRegion(
                        name="chen_1d_weighted_right",
                        kind="discarded_loss",
                        dim=1,
                        bounds={"a1_min": mid, "a1_max": beta},
                        sign=-1,
                        weight_factor=0.5,
                    )
                )
            else:
                regions.append(
                    DecompositionRegion(
                        name="chen_1d_weighted_sift",
                        kind="discarded_loss",
                        dim=1,
                        bounds={"a1_min": alpha, "a1_max": beta},
                        sign=-1,
                        weight_factor=0.5,
                    )
                )

            # Mandatory Chen 3-prime switching loss covering a1 in [alpha, 1/3], a2 in [beta, 0.5].
            regions.append(
                DecompositionRegion(
                    name="chen_3prime_switching_primary",
                    kind="discarded_loss",
                    dim=2,
                    bounds={
                        "a1_min": alpha,
                        "a1_max": beta,
                        "a2_min": beta,
                        "a2_max": 0.5,
                        "sum_max": 1.0,
                    },
                    sign=-1,
                    weight_factor=2.0,
                )
            )
            if beta < (1.0 / 3.0) - 1e-6:
                regions.append(
                    DecompositionRegion(
                        name="chen_3prime_switching_tail",
                        kind="discarded_loss",
                        dim=2,
                        bounds={
                            "a1_min": beta,
                            "a1_max": 1.0 / 3.0,
                            "a2_min": beta,
                            "a2_max": 0.5,
                            "sum_max": 1.0,
                        },
                        sign=-1,
                        weight_factor=2.0,
                    )
                )

            eff_t2_min = type_ii_min if type_ii_max > type_ii_min else alpha
            eff_t2_max = type_ii_max if type_ii_max > type_ii_min else 1.0 / 3.0
            return HarmanDecompositionSpec(
                name=name,
                target="chen_P2",
                theta=theta,
                sieve_alpha=alpha,
                type_ii_min=eff_t2_min,
                type_ii_max=eff_t2_max,
                regions=regions,
            )

        # target == "twin_primes"
        regions = []
        has_type_ii = type_ii_max > type_ii_min + 1e-9
        ov_lo = max(alpha, type_ii_min)
        ov_hi = min(0.5, type_ii_max)

        if has_type_ii and ov_hi > ov_lo + 1e-6:
            if ov_lo > alpha + 1e-6:
                regions.append(
                    DecompositionRegion(
                        name="left_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": alpha, "a1_max": ov_lo},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )
            regions.append(
                DecompositionRegion(
                    name="type_ii_asymptotic_subtraction",
                    kind="type_ii",
                    dim=1,
                    bounds={"a1_min": ov_lo, "a1_max": ov_hi},
                    sign=-1,
                    weight_factor=1.0,
                )
            )
            if ov_hi < 0.5 - 1e-6:
                regions.append(
                    DecompositionRegion(
                        name="right_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": ov_hi, "a1_max": 0.5},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )

            # Optional legal 2D Harman role_reversal_gain on the over-subtracted left flank,
            # where a2 lies inside the legal Type II range [ov_lo, ov_hi].
            if genome.use_role_reversal and ov_lo > alpha + 1e-4 and ov_hi > ov_lo + 1e-4:
                a1_hi = alpha + genome.rr_a1_hi_frac * (ov_lo - alpha)
                a1_hi = self._clamp(a1_hi, alpha + 1e-4, min(ov_lo, 1.0 / 3.0))
                a2_span = ov_hi - ov_lo
                f_lo = min(genome.rr_a2_lo_frac, genome.rr_a2_hi_frac)
                f_hi = max(genome.rr_a2_lo_frac, genome.rr_a2_hi_frac)
                a2_lo = ov_lo + f_lo * a2_span
                a2_hi = ov_lo + f_hi * a2_span
                if a2_hi > a2_lo + 1e-4 and a1_hi > alpha + 1e-4:
                    regions.append(
                        DecompositionRegion(
                            name="harman_2d_role_reversal_gain",
                            kind="role_reversal_gain",
                            dim=2,
                            bounds={
                                "a1_min": alpha,
                                "a1_max": a1_hi,
                                "a2_min": a2_lo,
                                "a2_max": a2_hi,
                                "sum_max": 1.0,
                            },
                            sign=1,
                            weight_factor=self._clamp(genome.rr_weight, 0.0, 1.0),
                        )
                    )
        else:
            # No legal Type II overlap: must cover [alpha, 0.5] with semiprime_loss (weight 2.0).
            mid = self._clamp(genome.mid_split, alpha + 0.02, 0.48)
            if mid > alpha + 0.01 and 0.5 - mid > 0.01:
                regions.append(
                    DecompositionRegion(
                        name="left_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": alpha, "a1_max": mid},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )
                regions.append(
                    DecompositionRegion(
                        name="right_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": mid, "a1_max": 0.5},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )
            else:
                regions.append(
                    DecompositionRegion(
                        name="full_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": alpha, "a1_max": 0.5},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )

        return HarmanDecompositionSpec(
            name=name,
            target="twin_primes",
            theta=theta,
            sieve_alpha=alpha,
            type_ii_min=type_ii_min,
            type_ii_max=type_ii_max,
            regions=regions,
        )

    def _mutate_genome(
        self,
        parent: _HarmanTreeGenome,
        rng: random.Random,
        *,
        alpha_lo: float,
        alpha_hi: float,
        scale: float,
    ) -> _HarmanTreeGenome:
        sieve_alpha = self._clamp(parent.sieve_alpha + rng.gauss(0.0, 0.025 * scale), alpha_lo, alpha_hi)
        split_beta = self._clamp(parent.split_beta + rng.gauss(0.0, 0.02 * scale), sieve_alpha + 0.02, 1.0 / 3.0)
        mid_split = self._clamp(parent.mid_split + rng.gauss(0.0, 0.03 * scale), sieve_alpha + 0.01, 0.48)
        use_rr = parent.use_role_reversal if rng.random() > 0.15 else (not parent.use_role_reversal)
        rr_a1_hi_frac = self._clamp(parent.rr_a1_hi_frac + rng.gauss(0.0, 0.15 * scale), 0.1, 1.0)
        rr_a2_lo_frac = self._clamp(parent.rr_a2_lo_frac + rng.gauss(0.0, 0.15 * scale), 0.0, 0.9)
        rr_a2_hi_frac = self._clamp(parent.rr_a2_hi_frac + rng.gauss(0.0, 0.15 * scale), 0.1, 1.0)
        rr_weight = self._clamp(parent.rr_weight + rng.gauss(0.0, 0.15 * scale), 0.0, 1.0)
        return _HarmanTreeGenome(
            sieve_alpha=sieve_alpha,
            split_beta=split_beta,
            mid_split=mid_split,
            use_role_reversal=use_rr,
            rr_a1_hi_frac=rr_a1_hi_frac,
            rr_a2_lo_frac=rr_a2_lo_frac,
            rr_a2_hi_frac=rr_a2_hi_frac,
            rr_weight=rr_weight,
        )

    def _fitness_key(self, res: HarmanEvaluationResult, target: str) -> tuple[float, float]:
        if target == "chen_P2":
            return (res.net_lower_bound, -res.deficit_to_zero)
        return (-res.deficit_to_zero, res.net_lower_bound)

    def evolve(
        self,
        target: str = "twin_primes",
        *,
        theta: float = 0.5,
        type_ii_min: float = 0.0,
        type_ii_max: float = 0.0,
        generations: int = 12,
        population_size: int = 8,
    ) -> HarmanEvolutionResult:
        """Evolve legal Harman/Chen Buchstab decomposition trees."""
        if target not in VALID_TARGETS:
            raise ValueError(f"Invalid target {target!r}; expected one of {VALID_TARGETS}.")
        if generations < 1:
            raise ValueError(f"generations must be >= 1, got {generations}")
        if population_size < 2:
            raise ValueError(f"population_size must be >= 2, got {population_size}")

        rng = random.Random(self.seed)
        alpha_lo = 0.05
        # Linear sieve f(theta / alpha) > 0 requires theta / alpha > 2 => alpha < theta / 2.
        alpha_hi = min(0.45, max(0.08, 0.5 * theta - 0.015))
        has_type_ii = type_ii_max > type_ii_min + 1e-9

        # Seed population with canonical baseline + diverse legal starting genomes.
        seed_genomes: list[_HarmanTreeGenome] = [
            _HarmanTreeGenome(
                sieve_alpha=self._clamp(0.10, alpha_lo, alpha_hi),
                split_beta=1.0 / 3.0,
                mid_split=0.22,
                use_role_reversal=False,
                rr_a1_hi_frac=1.0,
                rr_a2_lo_frac=0.0,
                rr_a2_hi_frac=1.0,
                rr_weight=0.5,
            ),
            _HarmanTreeGenome(
                sieve_alpha=self._clamp(0.125, alpha_lo, alpha_hi),
                split_beta=1.0 / 3.0,
                mid_split=0.25,
                use_role_reversal=has_type_ii,
                rr_a1_hi_frac=1.0,
                rr_a2_lo_frac=0.0,
                rr_a2_hi_frac=1.0,
                rr_weight=0.8,
            ),
            _HarmanTreeGenome(
                sieve_alpha=self._clamp(0.16, alpha_lo, alpha_hi),
                split_beta=1.0 / 3.0,
                mid_split=0.30,
                use_role_reversal=has_type_ii,
                rr_a1_hi_frac=0.8,
                rr_a2_lo_frac=0.0,
                rr_a2_hi_frac=1.0,
                rr_weight=1.0,
            ),
        ]
        while len(seed_genomes) < population_size:
            a = rng.uniform(alpha_lo, alpha_hi)
            seed_genomes.append(
                _HarmanTreeGenome(
                    sieve_alpha=a,
                    split_beta=rng.uniform(min(1.0 / 3.0, a + 0.05), 1.0 / 3.0),
                    mid_split=rng.uniform(a + 0.02, 0.45),
                    use_role_reversal=has_type_ii and (rng.random() < 0.6),
                    rr_a1_hi_frac=rng.uniform(0.3, 1.0),
                    rr_a2_lo_frac=rng.uniform(0.0, 0.4),
                    rr_a2_hi_frac=rng.uniform(0.6, 1.0),
                    rr_weight=rng.uniform(0.2, 1.0),
                )
            )

        evaluated: list[tuple[_HarmanTreeGenome, HarmanDecompositionSpec, HarmanEvaluationResult]] = []
        for idx, g in enumerate(seed_genomes):
            spec = self._build_spec_from_genome(
                g,
                target=target,
                theta=theta,
                type_ii_min=type_ii_min,
                type_ii_max=type_ii_max,
                name=f"{target}_gen0_cand{idx}",
            )
            res = self.evaluator.evaluate(spec)
            if res.legal:
                evaluated.append((g, spec, res))

        if not evaluated:
            raise RuntimeError(f"Failed to construct any legal seed Harman tree for target={target!r}.")

        evaluated.sort(key=lambda item: self._fitness_key(item[2], target), reverse=True)
        best_genome, best_spec, best_eval = evaluated[0]

        history: list[dict[str, Any]] = []
        elite_count = max(2, population_size // 3)

        for gen in range(1, generations + 1):
            scale = max(0.2, 1.0 - (gen - 1) / max(1, generations))
            elites = evaluated[:elite_count]
            next_gen: list[tuple[_HarmanTreeGenome, HarmanDecompositionSpec, HarmanEvaluationResult]] = list(elites)
            rejected_illegal = 0

            cand_idx = 0
            while len(next_gen) < population_size and cand_idx < population_size * 4:
                parent_g = elites[cand_idx % len(elites)][0]
                child_g = self._mutate_genome(
                    parent_g,
                    rng,
                    alpha_lo=alpha_lo,
                    alpha_hi=alpha_hi,
                    scale=scale,
                )
                spec = self._build_spec_from_genome(
                    child_g,
                    target=target,
                    theta=theta,
                    type_ii_min=type_ii_min,
                    type_ii_max=type_ii_max,
                    name=f"{target}_gen{gen}_cand{cand_idx}",
                )
                res = self.evaluator.evaluate(spec)
                cand_idx += 1
                if not res.legal:
                    rejected_illegal += 1
                    continue
                next_gen.append((child_g, spec, res))

            next_gen.sort(key=lambda item: self._fitness_key(item[2], target), reverse=True)
            evaluated = next_gen[:population_size]
            if self._fitness_key(evaluated[0][2], target) > self._fitness_key(best_eval, target):
                best_genome, best_spec, best_eval = evaluated[0]

            history.append(
                {
                    "generation": gen,
                    "best_net_lower_bound": best_eval.net_lower_bound,
                    "best_deficit": best_eval.deficit_to_zero,
                    "best_sieve_alpha": best_spec.sieve_alpha,
                    "best_num_regions": len(best_spec.regions),
                    "rejected_illegal": rejected_illegal,
                }
            )

        return HarmanEvolutionResult(
            target=target,
            generations=generations,
            best_net_lower_bound=best_eval.net_lower_bound,
            best_deficit=best_eval.deficit_to_zero,
            best_spec=best_spec,
            best_evaluation=best_eval,
            history=history,
        )


# ---------------------------------------------------------------------------
# 2. Symbolic Circle Method Mollifier Evolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MollifierGenome:
    """Symbolic Selberg-type Dirichlet-polynomial mollifier genome."""

    cutoff_D: int
    coeffs: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MollifierEvolutionResult:
    """Result of evolutionary search over Circle Method Dirichlet mollifiers."""

    x: int
    shift_h: int
    generations: int
    baseline_parseval_ratio: float
    best_parseval_ratio: float
    best_genome: MollifierGenome
    best_arc_result: ArcDecompositionResult
    parity_even_major_ratio: float
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_mobius(limit: int, spf: np.ndarray) -> np.ndarray:
    """Compute exact Mobius function mu(d) for 0 <= d <= limit using smallest prime factors."""
    mu = np.zeros(limit + 1, dtype=np.int8)
    if limit >= 1:
        mu[1] = 1
    for n in range(2, limit + 1):
        p = int(spf[n])
        prev = n // p
        if prev % p == 0:
            mu[n] = 0
        else:
            mu[n] = -mu[prev]
    return mu


class MollifierEvolver:
    """Evolves Selberg-type Dirichlet-polynomial mollifiers on the FFT Circle Method lab."""

    def __init__(
        self,
        config: CircleMethodConfig | None = None,
        *,
        seed: int = 42,
        poly_degree: int = 2,
        max_cutoff_D: int | None = None,
        major_penalty_weight: float = 5.0,
    ) -> None:
        self.lab = CircleMethodLab(config)
        self.seed = seed
        self.poly_degree = max(1, poly_degree)
        self.max_cutoff_D = (
            max_cutoff_D
            if max_cutoff_D is not None
            else max(8, min(128, int(math.isqrt(self.lab.x))))
        )
        self.major_penalty_weight = major_penalty_weight
        self.mu = _compute_mobius(self.max_cutoff_D, self.lab.spf)
        self.target_mass = float(np.sum(self.lab.von_mangoldt))

    def compute_mollifier(self, genome: MollifierGenome) -> np.ndarray:
        """Compute m(n) = sum_{d | n, d <= D} mu(d) * P(1 - log(d) / log(D)) for 0 <= n <= x."""
        D = max(2, min(int(genome.cutoff_D), self.max_cutoff_D))
        log_D = math.log(D)
        coeffs = genome.coeffs

        d_vals = np.arange(1, D + 1, dtype=np.float64)
        u_vals = 1.0 - np.log(d_vals) / log_D

        poly_vals = np.zeros_like(u_vals)
        u_pow = np.ones_like(u_vals)
        for c in coeffs:
            poly_vals += c * u_pow
            u_pow *= u_vals

        mu_slice = self.mu[1 : D + 1]
        weights_d = mu_slice.astype(np.float64) * poly_vals

        m = np.zeros(self.lab.x + 1, dtype=np.float64)
        for d in range(1, D + 1):
            wd = float(weights_d[d - 1])
            if wd != 0.0:
                m[d::d] += wd
        m[0] = 0.0
        return m

    def apply_mollifier(
        self, base_weights: np.ndarray, genome: MollifierGenome
    ) -> tuple[np.ndarray, float]:
        """Apply m(n) to base_weights and normalize so sum w(n) == sum Lambda(n)."""
        m = self.compute_mollifier(genome)
        raw = base_weights * m
        raw_mass = float(np.sum(raw))
        if abs(raw_mass) < 1e-9:
            return raw, 0.0
        scale = self.target_mass / raw_mass
        return raw * scale, scale

    def _evaluate_genome(
        self, genome: MollifierGenome, name: str
    ) -> tuple[float, float, ArcDecompositionResult, ArcDecompositionResult] | None:
        m = self.compute_mollifier(genome)
        w_prime_raw = self.lab.von_mangoldt * m
        raw_mass = float(np.sum(w_prime_raw))
        if abs(raw_mass) < 1e-9:
            return None

        scale = self.target_mass / raw_mass
        w_prime = w_prime_raw * scale
        prime_arc = self.lab.analyze_sequence(w_prime, model_name=name)

        # Reject candidates that collapse or invert the major-arc main term.
        if prime_arc.major_to_hl1_ratio < 0.25 or prime_arc.hl1_prediction <= 0.0:
            return None

        w_even = self.lab.parity_even * (m * scale)
        even_arc = self.lab.analyze_sequence(w_even, model_name=f"{name}_parity_even")

        parseval_ratio = prime_arc.minor_arc_l2_wall / prime_arc.hl1_prediction
        major_dev = prime_arc.major_to_hl1_ratio - 1.0
        objective = parseval_ratio + self.major_penalty_weight * (major_dev * major_dev)
        return objective, parseval_ratio, prime_arc, even_arc

    def _mutate_genome(
        self, parent: MollifierGenome, rng: random.Random, scale: float
    ) -> MollifierGenome:
        step_D = max(1, int(round(self.max_cutoff_D * 0.2 * scale)))
        new_D = max(2, min(self.max_cutoff_D, parent.cutoff_D + rng.randint(-step_D, step_D)))
        new_coeffs = tuple(
            max(-3.0, min(3.0, c + rng.gauss(0.0, 0.4 * scale)))
            for c in parent.coeffs
        )
        # Keep polynomial non-degenerate at u=1 so P(1) does not vanish identically.
        if abs(sum(new_coeffs)) < 1e-3:
            c_list = list(new_coeffs)
            c_list[0] += 0.5
            new_coeffs = tuple(c_list)
        return MollifierGenome(cutoff_D=new_D, coeffs=new_coeffs)

    def evolve(
        self,
        *,
        generations: int = 10,
        population_size: int = 8,
    ) -> MollifierEvolutionResult:
        """Evolve Selberg-type Dirichlet mollifiers on the Circle Method lab."""
        if generations < 1:
            raise ValueError(f"generations must be >= 1, got {generations}")
        if population_size < 2:
            raise ValueError(f"population_size must be >= 2, got {population_size}")

        rng = random.Random(self.seed)
        baseline_arc = self.lab.analyze_sequence(self.lab.von_mangoldt, model_name="von_mangoldt")
        baseline_parseval_ratio = (
            baseline_arc.minor_arc_l2_wall / baseline_arc.hl1_prediction
            if baseline_arc.hl1_prediction > 0.0
            else 0.0
        )

        # Build initial seed population: constant P(u)=1, linear P(u)=u, quadratic P(u)=u^2, plus random.
        dim = self.poly_degree + 1
        seeds: list[MollifierGenome] = [
            MollifierGenome(cutoff_D=2, coeffs=tuple([1.0] + [0.0] * (dim - 1))),
            MollifierGenome(cutoff_D=min(self.max_cutoff_D, 12), coeffs=tuple([0.0, 1.0] + [0.0] * max(0, dim - 2))),
            MollifierGenome(cutoff_D=min(self.max_cutoff_D, 24), coeffs=tuple([1.0, -0.5] + [0.2] * max(0, dim - 2))),
        ]
        while len(seeds) < population_size:
            d_cand = rng.randint(2, self.max_cutoff_D)
            coeffs = tuple(rng.uniform(-1.0, 1.5) for _ in range(dim))
            if abs(sum(coeffs)) < 0.05:
                coeffs = (1.0,) + coeffs[1:]
            seeds.append(MollifierGenome(cutoff_D=d_cand, coeffs=coeffs))

        evaluated: list[tuple[float, float, MollifierGenome, ArcDecompositionResult, ArcDecompositionResult]] = []
        for idx, g in enumerate(seeds):
            out = self._evaluate_genome(g, name=f"mollifier_gen0_cand{idx}")
            if out is not None:
                obj, p_ratio, p_arc, e_arc = out
                evaluated.append((obj, p_ratio, g, p_arc, e_arc))

        if not evaluated:
            raise RuntimeError("Failed to evaluate any valid seed mollifier genome.")

        evaluated.sort(key=lambda item: item[0])
        best_obj, best_parseval, best_genome, best_arc, best_even_arc = evaluated[0]

        history: list[dict[str, Any]] = []
        elite_count = max(2, population_size // 3)

        for gen in range(1, generations + 1):
            scale = max(0.15, 1.0 - (gen - 1) / max(1, generations))
            elites = evaluated[:elite_count]
            next_gen = list(elites)
            rejected = 0

            attempts = 0
            while len(next_gen) < population_size and attempts < population_size * 4:
                parent_g = elites[attempts % len(elites)][2]
                child_g = self._mutate_genome(parent_g, rng, scale=scale)
                out = self._evaluate_genome(child_g, name=f"mollifier_gen{gen}_cand{attempts}")
                attempts += 1
                if out is None:
                    rejected += 1
                    continue
                obj, p_ratio, p_arc, e_arc = out
                next_gen.append((obj, p_ratio, child_g, p_arc, e_arc))

            next_gen.sort(key=lambda item: item[0])
            evaluated = next_gen[:population_size]
            if evaluated[0][0] < best_obj:
                best_obj, best_parseval, best_genome, best_arc, best_even_arc = evaluated[0]

            parity_blind = abs(best_even_arc.major_to_hl1_ratio - best_arc.major_to_hl1_ratio) < 0.35
            history.append(
                {
                    "generation": gen,
                    "best_objective": best_obj,
                    "best_parseval_ratio": best_parseval,
                    "best_major_to_hl1_ratio": best_arc.major_to_hl1_ratio,
                    "parity_even_major_ratio": best_even_arc.major_to_hl1_ratio,
                    "parity_blind": parity_blind,
                    "best_cutoff_D": best_genome.cutoff_D,
                    "rejected_collapsed": rejected,
                }
            )

        return MollifierEvolutionResult(
            x=self.lab.x,
            shift_h=self.lab.shift_h,
            generations=generations,
            baseline_parseval_ratio=baseline_parseval_ratio,
            best_parseval_ratio=best_parseval,
            best_genome=best_genome,
            best_arc_result=best_arc,
            parity_even_major_ratio=best_even_arc.major_to_hl1_ratio,
            history=history,
        )


# ---------------------------------------------------------------------------
# 3. Z3 Bilinear / Trilinear Identity Searcher
# ---------------------------------------------------------------------------


@dataclass
class IdentitySearchResult:
    """Result of Z3-backed search over Vaughan / Heath-Brown bilinear identity splits."""

    regime: str
    candidates_tested: int
    feasible_count: int
    best_theta: float | None
    best_type_ii_width: float
    best_claim: DispersionClaim | None
    best_result: DispersionCheckResult | None
    all_feasible_frontier: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _float_to_rational_str(val: float, max_denom: int = 10_000) -> str:
    """Format a float as an exact rational string 'p/q' for Z3 constraint parsing."""
    frac = Fraction(val).limit_denominator(max_denom)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


class BilinearIdentitySearcher:
    """Searches Vaughan / Heath-Brown identity splits (K, U_exp, V_exp) via Z3 DispersionChecker."""

    def __init__(self, checker: DispersionChecker | None = None) -> None:
        self.checker = checker if checker is not None else DispersionChecker()

    def build_claim(
        self,
        K: int,
        U_exp: float,
        V_exp: float,
        regime: str,
        *,
        extra_constraints: list[str] | None = None,
    ) -> DispersionClaim:
        """Map a generalized Vaughan / Heath-Brown split (K, U_exp, V_exp) to a DispersionClaim."""
        if regime not in DISPERSION_REGIMES:
            raise ValueError(
                f"Unknown dispersion regime {regime!r}. Choose from {sorted(DISPERSION_REGIMES)}."
            )
        if K < 2:
            raise ValueError(f"Heath-Brown order K must be >= 2, got {K}")

        u_str = _float_to_rational_str(U_exp)
        v_str = _float_to_rational_str(V_exp)
        type_i_cap = _float_to_rational_str(max(0.0, 1.0 - U_exp))
        hb_cap = _float_to_rational_str(1.0 - 1.0 / (2.0 * K))

        variables: list[str] = ["theta", "alpha", "beta"]
        constraints: list[str] = [
            f"alpha >= {u_str}",
            f"beta >= {v_str}",
            f"theta <= {type_i_cap}",
            f"theta <= {hb_cap}",
        ]

        if regime == "Maynard_trilinear_AP":
            # Trilinear regime already enforces alpha + beta + gamma == 1 with gamma > 0.
            gamma_floor = _float_to_rational_str(max(0.01, min(U_exp, V_exp) * 0.5))
            variables.append("gamma")
            constraints.append(f"gamma >= {gamma_floor}")
        else:
            constraints.insert(0, "alpha + beta == 1")
            if regime == "BFI_bilinear":
                # Universal Type II coverage on [U_exp, 1 - V_exp]: BFI's two competing linear
                # inequalities (3*theta + alpha <= 2 and 4*theta - alpha <= 2) must hold at BOTH
                # endpoints alpha = U_exp and alpha = 1 - V_exp!
                hi_str = _float_to_rational_str(max(0.0, 1.0 - V_exp))
                constraints.extend(
                    [
                        f"3*theta + {u_str} <= 2",
                        f"4*theta - {u_str} <= 2",
                        f"3*theta + {hi_str} <= 2",
                        f"4*theta - {hi_str} <= 2",
                    ]
                )
            elif regime == "Polymath8a_TypeI_II_III":
                # Link bilinear Type II exponent alpha to Polymath8a's sigma variable.
                variables.append("sigma")
                constraints.append("alpha == sigma")

        if extra_constraints:
            constraints.extend(extra_constraints)

        name = f"{regime}_HB_K{K}_U{U_exp:.3f}_V{V_exp:.3f}"
        return DispersionClaim(
            name=name,
            regime=regime,
            variables=variables,
            constraints=constraints,
            objective_var="theta",
        )

    @staticmethod
    def _type_ii_width(U_exp: float, V_exp: float, regime: str) -> float:
        if regime == "Maynard_trilinear_AP":
            return max(0.0, min(0.5, 1.0 - V_exp) - U_exp)
        return max(0.0, (1.0 - V_exp) - U_exp)

    @staticmethod
    def _extract_pareto_frontier(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return Pareto-optimal feasible entries in (optimal_theta, type_ii_width)."""
        if not entries:
            return []
        ordered = sorted(
            entries,
            key=lambda e: (e["optimal_theta"], e["type_ii_width"]),
            reverse=True,
        )
        frontier: list[dict[str, Any]] = []
        best_width_seen = -1.0
        for entry in ordered:
            width = entry["type_ii_width"]
            if width > best_width_seen + 1e-12:
                frontier.append(entry)
                best_width_seen = width
        return frontier

    def search(
        self,
        regime: str = "BFI_bilinear",
        *,
        K_values: tuple[int, ...] = (2, 3, 4),
        U_values: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45),
        V_values: tuple[float, ...] = (0.20, 0.35, 0.50),
        extra_constraints: list[str] | None = None,
    ) -> IdentitySearchResult:
        """Search over (K, U_exp, V_exp) splits in a dispersion regime using Z3."""
        if regime not in DISPERSION_REGIMES:
            raise ValueError(
                f"Unknown dispersion regime {regime!r}. Choose from {sorted(DISPERSION_REGIMES)}."
            )

        candidates_tested = 0
        feasible_entries: list[dict[str, Any]] = []
        best_theta: float | None = None
        best_width = 0.0
        best_claim: DispersionClaim | None = None
        best_result: DispersionCheckResult | None = None

        for K in K_values:
            for U_exp in U_values:
                for V_exp in V_values:
                    claim = self.build_claim(
                        K,
                        U_exp,
                        V_exp,
                        regime,
                        extra_constraints=extra_constraints,
                    )
                    res = self.checker.check(claim)
                    candidates_tested += 1

                    if not res.feasible or res.optimal_theta is None:
                        continue

                    width = self._type_ii_width(U_exp, V_exp, regime)
                    entry = {
                        "K": K,
                        "U_exp": U_exp,
                        "V_exp": V_exp,
                        "claim_name": claim.name,
                        "optimal_theta": res.optimal_theta,
                        "type_ii_width": width,
                        "witness": res.witness,
                        "binding_constraints": res.binding_constraints,
                    }
                    feasible_entries.append(entry)

                    if (
                        best_theta is None
                        or res.optimal_theta > best_theta + 1e-12
                        or (abs(res.optimal_theta - best_theta) <= 1e-12 and width > best_width)
                    ):
                        best_theta = res.optimal_theta
                        best_width = width
                        best_claim = claim
                        best_result = res

        frontier = self._extract_pareto_frontier(feasible_entries)

        return IdentitySearchResult(
            regime=regime,
            candidates_tested=candidates_tested,
            feasible_count=len(feasible_entries),
            best_theta=best_theta,
            best_type_ii_width=best_width,
            best_claim=best_claim,
            best_result=best_result,
            all_feasible_frontier=frontier,
        )

    def search_all_regimes(
        self,
        *,
        K_values: tuple[int, ...] = (2, 3, 4),
        U_values: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45),
        V_values: tuple[float, ...] = (0.20, 0.35, 0.50),
    ) -> dict[str, IdentitySearchResult]:
        """Run bilinear/trilinear identity search across all registered dispersion regimes."""
        return {
            regime: self.search(
                regime,
                K_values=K_values,
                U_values=U_values,
                V_values=V_values,
            )
            for regime in DISPERSION_REGIMES
        }
