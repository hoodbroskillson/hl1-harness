"""Track A: Evolutionary Loop for Polymath8b/piecewise sieve ansätze and narrow admissible k-tuples."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.harness import HL1Harness
from hl1_harness.polymath8b_sieve import (
    PiecewiseRadialEvaluation,
    PiecewiseRadialSieve,
    Polymath8bEvaluation,
    Polymath8bSieve,
)
from hl1_harness.singular_series import is_admissible, primes_up_to, singular_series


# ---------------------------------------------------------------------------
# 1. Narrow Admissible k-Tuple Evolver
# ---------------------------------------------------------------------------


def _greedy_admissible_seed(k: int, start_offset: int = 0) -> list[int]:
    """Construct a valid admissible k-tuple greedily starting from primes > k or offset."""
    if k <= 0:
        return []
    if k == 1:
        return [0]
    # Use a window of primes > k (always admissible since no residue 0 mod p for p <= k).
    bound = max(50, int(k * 12 + start_offset * 4 + 30))
    ps = [int(p) for p in primes_up_to(bound) if int(p) > k]
    while len(ps) < k + start_offset:
        bound *= 2
        ps = [int(p) for p in primes_up_to(bound) if int(p) > k]
    window = ps[start_offset : start_offset + k]
    base = window[0]
    return [p - base for p in window]


def _normalize_tuple(h: Sequence[int]) -> list[int]:
    vals = sorted(set(int(x) for x in h))
    if not vals:
        return []
    base = vals[0]
    return [x - base for x in vals]


def _is_admissible_fast(h_sorted: Sequence[int], check_primes: Sequence[int]) -> bool:
    for p in check_primes:
        if len({x % p for x in h_sorted}) == p:
            return False
    return True


def _repair_to_admissible(
    candidate: Sequence[int], k: int, check_primes: Sequence[int], rng: random.Random
) -> list[int] | None:
    """Greedily repair or extend a candidate set to an admissible k-tuple."""
    cur = _normalize_tuple(candidate)
    # Trim if too large.
    while len(cur) > k:
        # Prefer dropping endpoints to shrink diameter.
        if rng.random() < 0.7:
            cur.pop(-1 if rng.random() < 0.5 else 0)
        else:
            cur.pop(rng.randrange(len(cur)))
        cur = _normalize_tuple(cur)

    # Remove elements that cause blocking primes.
    for p in check_primes:
        residues: dict[int, list[int]] = {}
        for x in cur:
            residues.setdefault(x % p, []).append(x)
        if len(residues) == p:
            # Drop the residue class with the fewest elements (preferring outer elements).
            worst_res = min(residues.keys(), key=lambda r: (len(residues[r]), -max(residues[r])))
            drop_set = set(residues[worst_res])
            cur = [x for x in cur if x not in drop_set]

    # Greedily add smallest non-blocking integers inside/near the current span until len == k.
    cur_set = set(cur)
    max_val = max(cur) if cur else 0
    # Scan from 0 upward, with slight randomness in order near the interior.
    probe_limit = max_val + 6 * k + 20
    candidates = [x for x in range(0, probe_limit) if x not in cur_set]
    for x in candidates:
        if len(cur_set) >= k:
            break
        trial = sorted(cur_set | {x})
        if _is_admissible_fast(trial, check_primes):
            cur_set.add(x)

    if len(cur_set) != k:
        return None
    res = _normalize_tuple(sorted(cur_set))
    return res if _is_admissible_fast(res, check_primes) else None


@dataclass
class TupleEvolutionResult:
    k: int
    best_tuple: list[int]
    diameter: int
    singular_series: float
    admissible: bool
    generations: int
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TupleEvolver:
    """Evolutionary + local-search optimizer for narrow admissible k-tuples."""

    def __init__(self, k: int, seed: int = 42):
        if k < 2:
            raise ValueError("TupleEvolver requires k >= 2.")
        self.k = k
        self.rng = random.Random(seed)
        self.check_primes = [int(p) for p in primes_up_to(k)]

    def _mutate(self, h: list[int]) -> list[int] | None:
        op = self.rng.choice(["compress_right", "compress_left", "perturb", "greedy_sieve"])
        if op == "compress_right":
            # Drop the largest element and try to insert a smaller interior point.
            trimmed = h[:-1]
            span = trimmed[-1] if trimmed else 2 * self.k
            interior = [x for x in range(0, span + 4) if x not in trimmed]
            self.rng.shuffle(interior)
            for x in interior:
                trial = _normalize_tuple(trimmed + [x])
                if len(trial) == self.k and _is_admissible_fast(trial, self.check_primes):
                    return trial
            return _repair_to_admissible(trimmed, self.k, self.check_primes, self.rng)

        if op == "compress_left":
            trimmed = h[1:]
            base = trimmed[0]
            shifted = [x - base for x in trimmed]
            span = shifted[-1] if shifted else 2 * self.k
            interior = [x for x in range(0, span + 4) if x not in shifted]
            self.rng.shuffle(interior)
            for x in interior:
                trial = _normalize_tuple(shifted + [x])
                if len(trial) == self.k and _is_admissible_fast(trial, self.check_primes):
                    return trial
            return _repair_to_admissible(shifted, self.k, self.check_primes, self.rng)

        if op == "perturb":
            mutated = list(h)
            n_changes = self.rng.randint(1, max(1, self.k // 4))
            span = max(h[-1], 2 * self.k)
            for _ in range(n_changes):
                idx = self.rng.randrange(self.k)
                mutated[idx] = max(0, mutated[idx] + self.rng.choice([-4, -2, -1, 1, 2, 4]))
            return _repair_to_admissible(mutated, self.k, self.check_primes, self.rng)

        # greedy_sieve: pick a random subset of residues to forbid mod small primes and greedily pack.
        forbidden: dict[int, int] = {p: self.rng.randrange(p) for p in self.check_primes}
        packed: list[int] = []
        x = 0
        while len(packed) < self.k:
            if all(x % p != r for p, r in forbidden.items()):
                packed.append(x)
            x += 1
        return _normalize_tuple(packed)

    def _crossover(self, a: list[int], b: list[int]) -> list[int] | None:
        combined = sorted(set(a) | set(b))
        # Take a window of length k + 2 from combined and repair.
        if len(combined) > self.k:
            start = self.rng.randint(0, len(combined) - self.k)
            subset = combined[start : start + self.k]
        else:
            subset = combined
        return _repair_to_admissible(subset, self.k, self.check_primes, self.rng)

    def evolve(
        self,
        generations: int = 40,
        population_size: int = 16,
        prime_bound: int = 10_000,
    ) -> TupleEvolutionResult:
        # Seed population with shifted prime windows + greedy residue-avoidance packings.
        pop: list[list[int]] = []
        for s in range(population_size // 2):
            pop.append(_greedy_admissible_seed(self.k, start_offset=s))
        while len(pop) < population_size:
            cand = self._mutate(pop[0])
            if cand is not None:
                pop.append(cand)

        def score(h: list[int]) -> tuple[int, float]:
            # Minimize diameter, break ties by maximizing singular series.
            return (h[-1] - h[0], -singular_series(h, prime_bound=min(prime_bound, 5_000)))

        # Deduplicate and rank.
        seen: dict[tuple[int, ...], tuple[int, float]] = {}
        for h in pop:
            key = tuple(h)
            if key not in seen:
                seen[key] = score(h)

        history: list[dict[str, Any]] = []
        elite_count = max(4, population_size // 3)

        for gen in range(generations):
            ranked = sorted(seen.items(), key=lambda kv: kv[1])[:population_size]
            elites = [list(kv[0]) for kv in ranked[:elite_count]]
            best_h = elites[0]
            best_diam = best_h[-1] - best_h[0]
            history.append({"generation": gen, "best_diameter": best_diam, "best_tuple": best_h})

            # Generate offspring.
            children: list[list[int]] = []
            for _ in range(population_size):
                if self.rng.random() < 0.75:
                    child = self._mutate(self.rng.choice(elites))
                else:
                    p1, p2 = self.rng.sample(elites, 2) if len(elites) >= 2 else (elites[0], elites[0])
                    child = self._crossover(p1, p2)
                if child is not None:
                    children.append(child)

            for c in children:
                key = tuple(c)
                if key not in seen:
                    seen[key] = score(c)

        best_key = min(seen.keys(), key=lambda key: seen[key])
        best_tuple = list(best_key)
        admissible, _ = is_admissible(best_tuple)
        s_val = singular_series(best_tuple, prime_bound=prime_bound)
        return TupleEvolutionResult(
            k=self.k,
            best_tuple=best_tuple,
            diameter=best_tuple[-1] - best_tuple[0],
            singular_series=s_val,
            admissible=admissible,
            generations=generations,
            history=history,
        )


# ---------------------------------------------------------------------------
# 2. Evolutionary Sieve Optimizer (Polymath8b R_k & Piecewise Radial Shells)
# ---------------------------------------------------------------------------


@dataclass
class SieveEvolutionResult:
    k: int
    mode: str
    generations: int
    best_M_k: float
    best_M_k_exact: str
    beats_bv_threshold: bool
    beats_eh_threshold: bool
    best_genome: dict[str, Any]
    best_evaluation: dict[str, Any]
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SieveEvolver:
    """Evolutionary optimizer for non-polynomial / piecewise / Polymath8b R_k sieve ansätze.

    Every candidate genome is evaluated and certified in exact rational arithmetic (Fraction)
    via Polymath8bSieve or PiecewiseRadialSieve.
    """

    def __init__(self, k: int, mode: str = "auto", seed: int = 42):
        if k < 2:
            raise ValueError("SieveEvolver requires k >= 2.")
        if mode == "auto":
            mode = "polymath8b" if k <= 4 else "piecewise_radial"
        if mode not in ("polymath8b", "piecewise_radial"):
            raise ValueError(f"Unknown mode {mode!r}. Choose 'auto', 'polymath8b', or 'piecewise_radial'.")
        if mode == "polymath8b" and k > 5:
            raise ValueError("mode='polymath8b' exact Weyl-chamber certifier supports 2 <= k <= 5.")

        self.k = k
        self.mode = mode
        self.rng = random.Random(seed)

    def _evolve_polymath8b(
        self,
        generations: int,
        population_size: int,
        max_degree: int,
        max_denominator: int,
    ) -> SieveEvolutionResult:
        max_eps = Fraction(1, self.k - 1)
        # Genome: (eps: Fraction, degree: int, piecewise_cap: bool)
        cache: dict[tuple[Fraction, int, bool], Polymath8bEvaluation] = {}

        def evaluate(genome: tuple[Fraction, int, bool]) -> Polymath8bEvaluation:
            if genome not in cache:
                eps, deg, pw = genome
                sieve = Polymath8bSieve(k=self.k, degree=deg, eps=eps, piecewise_cap=pw)
                cache[genome] = sieve.optimize_certified(max_denominator=max_denominator)
            return cache[genome]

        # Seed diverse eps values in [0, 1/(k-1)] plus full Polymath8b R_k (eps=1), both smooth/piecewise_cap.
        seed_fracs = [
            Fraction(0),
            max_eps / 2,
            max_eps,
            Fraction(1),
        ]
        population: list[tuple[Fraction, int, bool]] = []
        for ef in seed_fracs:
            for pw in (False, True):
                deg = min(max_degree, max(1, self.rng.randint(1, max_degree)))
                population.append((ef, deg, pw))
        population = list(dict.fromkeys(population))[: max(population_size, len(population))]

        history: list[dict[str, Any]] = []
        best_genome = population[0]
        best_eval = evaluate(best_genome)

        for gen in range(generations):
            scored = [(g, evaluate(g)) for g in population]
            scored.sort(key=lambda item: item[1].M_k_float, reverse=True)
            if scored[0][1].M_k_float > best_eval.M_k_float:
                best_genome, best_eval = scored[0]

            history.append(
                {
                    "generation": gen,
                    "best_M_k": best_eval.M_k_float,
                    "best_eps": str(best_genome[0]),
                    "best_degree": best_genome[1],
                    "piecewise_cap": best_genome[2],
                }
            )

            elites = [g for g, _ in scored[: max(3, population_size // 3)]]
            next_pop = list(elites)
            while len(next_pop) < population_size:
                parent = self.rng.choice(elites)
                eps, deg, pw = parent
                # Mutate eps, degree, or piecewise_cap.
                if self.rng.random() < 0.65:
                    if self.rng.random() < 0.35:
                        eps = Fraction(1)
                    else:
                        delta = Fraction(self.rng.randint(-4, 4), 24 * (self.k - 1))
                        eps = max(Fraction(0), min(max_eps, min(eps, max_eps) + delta))
                if self.rng.random() < 0.45:
                    deg = max(1, min(max_degree, deg + self.rng.choice([-1, 1])))
                if self.rng.random() < 0.35:
                    pw = not pw
                child = (eps, deg, pw)
                if child not in next_pop:
                    next_pop.append(child)
            population = next_pop

        return SieveEvolutionResult(
            k=self.k,
            mode=self.mode,
            generations=generations,
            best_M_k=best_eval.M_k_float,
            best_M_k_exact=best_eval.M_k_exact,
            beats_bv_threshold=best_eval.beats_bv_threshold,
            beats_eh_threshold=best_eval.beats_eh_threshold,
            best_genome={
                "eps": str(best_genome[0]),
                "degree": best_genome[1],
                "piecewise_cap": best_genome[2],
            },
            best_evaluation=best_eval.to_dict(),
            history=history,
        )

    def _evolve_piecewise_radial(
        self,
        generations: int,
        population_size: int,
        max_degree: int,
        max_shells: int,
        max_denominator: int,
    ) -> SieveEvolutionResult:
        # Genome: (interior_knots: tuple[Fraction, ...], degree: int)
        cache: dict[tuple[tuple[Fraction, ...], int], PiecewiseRadialEvaluation] = {}

        def evaluate(genome: tuple[tuple[Fraction, ...], int]) -> PiecewiseRadialEvaluation:
            if genome not in cache:
                interior, deg = genome
                knots = (Fraction(0),) + interior + (Fraction(1),)
                sieve = PiecewiseRadialSieve(k=self.k, degree=deg, knots=knots)
                cache[genome] = sieve.optimize_certified(max_denominator=max_denominator)
            return cache[genome]

        def random_interior(n_knots: int) -> tuple[Fraction, ...]:
            pts = sorted(
                {Fraction(self.rng.randint(1, 19), 20) for _ in range(max(1, n_knots))}
            )
            return tuple(pts[: max_shells - 1])

        population: list[tuple[tuple[Fraction, ...], int]] = [
            ((), max_degree),
            ((Fraction(1, 2),), max_degree),
            ((Fraction(1, 3), Fraction(2, 3)), min(max_degree, 2)),
            ((Fraction(1, 4), Fraction(3, 4)), min(max_degree, 2)),
        ]
        while len(population) < population_size:
            n_k = self.rng.randint(1, max(1, max_shells - 1))
            deg = self.rng.randint(1, max_degree)
            cand = (random_interior(n_k), deg)
            if cand not in population:
                population.append(cand)

        history: list[dict[str, Any]] = []
        best_genome = population[0]
        best_eval = evaluate(best_genome)

        for gen in range(generations):
            scored = [(g, evaluate(g)) for g in population]
            scored.sort(key=lambda item: item[1].M_k_float, reverse=True)
            if scored[0][1].M_k_float > best_eval.M_k_float:
                best_genome, best_eval = scored[0]

            history.append(
                {
                    "generation": gen,
                    "best_M_k": best_eval.M_k_float,
                    "best_knots": [str(r) for r in (Fraction(0),) + best_genome[0] + (Fraction(1),)],
                    "best_degree": best_genome[1],
                }
            )

            elites = [g for g, _ in scored[: max(3, population_size // 3)]]
            next_pop = list(elites)
            attempts = 0
            while len(next_pop) < population_size and attempts < population_size * 5:
                attempts += 1
                interior, deg = self.rng.choice(elites)
                pts = list(interior)
                op = self.rng.choice(["jitter", "insert", "delete", "degree"])
                if op == "jitter" and pts:
                    idx = self.rng.randrange(len(pts))
                    step = Fraction(self.rng.choice([-2, -1, 1, 2]), 20)
                    new_val = pts[idx] + step
                    if Fraction(0) < new_val < Fraction(1):
                        pts[idx] = new_val
                elif op == "insert" and len(pts) < max_shells - 1:
                    pts.append(Fraction(self.rng.randint(1, 19), 20))
                elif op == "delete" and len(pts) > 1:
                    pts.pop(self.rng.randrange(len(pts)))
                elif op == "degree":
                    deg = max(1, min(max_degree, deg + self.rng.choice([-1, 1])))
                pts_clean = tuple(sorted(set(p for p in pts if Fraction(0) < p < Fraction(1))))
                child = (pts_clean, deg)
                if child not in next_pop:
                    next_pop.append(child)
            population = next_pop

        return SieveEvolutionResult(
            k=self.k,
            mode=self.mode,
            generations=generations,
            best_M_k=best_eval.M_k_float,
            best_M_k_exact=best_eval.M_k_exact,
            beats_bv_threshold=best_eval.beats_bv_threshold,
            beats_eh_threshold=best_eval.beats_eh_threshold,
            best_genome={
                "knots": [str(r) for r in (Fraction(0),) + best_genome[0] + (Fraction(1),)],
                "degree": best_genome[1],
            },
            best_evaluation=best_eval.to_dict(),
            history=history,
        )

    def evolve(
        self,
        generations: int = 8,
        population_size: int = 8,
        max_degree: int = 2,
        max_shells: int = 3,
        max_denominator: int = 10_000,
    ) -> SieveEvolutionResult:
        if self.mode == "polymath8b":
            return self._evolve_polymath8b(
                generations=generations,
                population_size=population_size,
                max_degree=max_degree,
                max_denominator=max_denominator,
            )
        return self._evolve_piecewise_radial(
            generations=generations,
            population_size=population_size,
            max_degree=max_degree,
            max_shells=max_shells,
            max_denominator=max_denominator,
        )


# ---------------------------------------------------------------------------
# 3. Unified Track A Evolutionary Loop Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class TrackARunResult:
    k: int
    sieve_mode: str
    sieve_result: dict[str, Any]
    tuple_result: dict[str, Any]
    implied_bv_gap_bound: int | None
    implied_eh_gap_bound: int | None
    z3_bv_check: dict[str, Any]
    z3_eh_check: dict[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrackAEvolutionLoop:
    """Joint Track A evolutionary loop: evolves sieve ansätze + narrow admissible k-tuples
    against the exact certifier and cross-checks implied prime-gap claims with Z3."""

    def __init__(self, harness: HL1Harness | None = None, seed: int = 42):
        self.harness = harness or HL1Harness()
        self.seed = seed

    def run(
        self,
        k: int,
        mode: str = "auto",
        sieve_generations: int = 6,
        tuple_generations: int = 30,
        max_degree: int = 2,
        max_shells: int = 3,
        output_path: str | Path | None = None,
    ) -> TrackARunResult:
        sieve_evolver = SieveEvolver(k=k, mode=mode, seed=self.seed)
        sieve_res = sieve_evolver.evolve(
            generations=sieve_generations,
            max_degree=max_degree,
            max_shells=max_shells,
        )

        tuple_evolver = TupleEvolver(k=k, seed=self.seed)
        tuple_res = tuple_evolver.evolve(generations=tuple_generations)

        # Cross-check the certified M_k against Z3 under unconditional_BV and Elliott_Halberstam.
        bv_claim = ProofStepClaim(
            name=f"track_a_k{k}_{sieve_res.mode}_bv",
            regime="unconditional_BV",
            sieve_k=k,
            target_primes_m=2,
            claimed_M_k=sieve_res.best_M_k,
            notes=f"Certified {sieve_res.mode} ansatz with H({k})={tuple_res.diameter}.",
        )
        eh_regime = "Generalized_EH" if sieve_res.mode == "polymath8b" else "Elliott_Halberstam"
        eh_claim = ProofStepClaim(
            name=f"track_a_k{k}_{sieve_res.mode}_eh",
            regime=eh_regime,
            sieve_k=k,
            target_primes_m=2,
            claimed_M_k=sieve_res.best_M_k,
            notes=f"Certified {sieve_res.mode} ansatz with H({k})={tuple_res.diameter}.",
        )

        z3_bv = self.harness.verify_proof_step(bv_claim)
        z3_eh = self.harness.verify_proof_step(eh_claim)

        bv_gap = tuple_res.diameter if (sieve_res.beats_bv_threshold and z3_bv.feasible) else None
        eh_gap = tuple_res.diameter if (sieve_res.beats_eh_threshold and z3_eh.feasible) else None

        parts = [
            f"k={k} ({sieve_res.mode}): certified M_{k} = {sieve_res.best_M_k:.6f} ({sieve_res.best_M_k_exact}),",
            f"best admissible tuple diameter H({k}) = {tuple_res.diameter} (S(H)={tuple_res.singular_series:.4f}).",
        ]
        if bv_gap is not None:
            parts.append(f"Unconditional BV bound: liminf (p_{{n+1}} - p_n) <= {bv_gap}.")
        elif eh_gap is not None:
            parts.append(f"Conditional ({eh_regime}) bound: liminf (p_{{n+1}} - p_n) <= {eh_gap}.")
        else:
            parts.append("Did not yet cross EH (M_k > 2) or BV (M_k > 4) threshold; obstruction logged.")

        result = TrackARunResult(
            k=k,
            sieve_mode=sieve_res.mode,
            sieve_result=sieve_res.to_dict(),
            tuple_result=tuple_res.to_dict(),
            implied_bv_gap_bound=bv_gap,
            implied_eh_gap_bound=eh_gap,
            z3_bv_check=z3_bv.to_dict(),
            z3_eh_check=z3_eh.to_dict(),
            summary=" ".join(parts),
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

        return result
