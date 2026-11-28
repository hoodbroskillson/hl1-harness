"""Unified First Hardy-Littlewood verification harness and Obstruction Ledger."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from fractions import Fraction
from hl1_harness.adversarial_oracle import AdversarialOracle, ParityCheckResult
from hl1_harness.bilinear_oracle import BilinearOracleEvaluator, BilinearOracleResult, WeightSpec
from hl1_harness.chowla_lab import ChowlaLab
from hl1_harness.circle_method import CircleMethodComparison, CircleMethodConfig, CircleMethodLab
from hl1_harness.dichotomy_checker import DichotomyCheckResult, DichotomyChecker, DichotomyClaim
from hl1_harness.dispersion_axioms import DispersionCheckResult, DispersionChecker, DispersionClaim
from hl1_harness.exponent_checker import (
    ExponentCheckResult,
    ExponentFeasibilityChecker,
    ProofStepClaim,
)
from hl1_harness.harman_sieve import (
    HarmanDecompositionSpec,
    HarmanEvaluationResult,
    HarmanSieveEvaluator,
)
from hl1_harness.high_precision_sieve import (
    EngelsmaSearchResult,
    EngelsmaTupleSearcher,
    HighPrecisionMaynardSieve,
    HighPrecisionSieveResult,
    SeparableProductSieve,
    SeparableSieveResult,
)
from hl1_harness.multi_prime_gaps import (
    MultiPrimeGapCertificate,
    MultiPrimeGapCertifier,
    run_multi_prime_campaign,
)
from hl1_harness.polymath8b_sieve import (
    PiecewiseRadialEvaluation,
    PiecewiseRadialSieve,
    Polymath8bEvaluation,
    Polymath8bSieve,
)
from hl1_harness.sieve_optimizer import MaynardTaoSieve, SieveOptimizationResult
from hl1_harness.singular_series import TupleAnalysis, analyze_tuple
from hl1_harness.tuple_records import NarrowTupleOptimizer, NarrowTupleResult
from hl1_harness.witness_registry import WitnessRegistry, build_frontier_summary


class ObstructionLedger:
    """Append-only JSONL ledger recording failed proof attempts and extracted minimal obstructions."""

    def __init__(self, path: str | Path = "obstructions.jsonl"):
        self.path = Path(path)

    def record(
        self,
        claim_name: str,
        category: str,
        obstruction: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "claim_name": claim_name,
            "category": category,
            "obstruction": obstruction,
            "details": details or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def load_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries


class HL1Harness:
    """Unified verification harness for Neon agents working on First Hardy-Littlewood."""

    def __init__(
        self,
        ledger_path: str | Path = "obstructions.jsonl",
        witnesses_path: str | Path = "witnesses.jsonl",
    ):
        self.exponent_checker = ExponentFeasibilityChecker()
        self.dispersion_checker = DispersionChecker()
        self.harman_evaluator = HarmanSieveEvaluator()
        self.dichotomy_checker = DichotomyChecker()
        self.ledger = ObstructionLedger(ledger_path)
        self.witnesses = WitnessRegistry(witnesses_path)

    def verify_tuple(self, h_tuple: Sequence[int], x: int = 1_000_000) -> TupleAnalysis:
        res = analyze_tuple(h_tuple, x=x)
        if not res.admissible:
            self.ledger.record(
                claim_name=f"tuple_{res.h_tuple}",
                category="inadmissible_tuple",
                obstruction=f"Tuple {res.h_tuple} covers all residues mod {res.blocking_primes}.",
                details=res.to_dict(),
            )
        return res

    def verify_proof_step(self, claim: ProofStepClaim) -> ExponentCheckResult:
        res = self.exponent_checker.check(claim)
        if not res.feasible or res.parity_barrier_flag:
            category = "parity_barrier" if res.parity_barrier_flag else "exponent_infeasible"
            obstruction = " | ".join(res.diagnostics)
            self.ledger.record(
                claim_name=claim.name,
                category=category,
                obstruction=obstruction,
                details=res.to_dict(),
            )
        return res

    def verify_sieve_weight_parity(
        self, h_tuple: Sequence[int], x: int = 50_000, weight_name: str = "selberg_linear_sieve"
    ) -> ParityCheckResult:
        max_h = max(h_tuple)
        oracle = AdversarialOracle(max_n=x + max_h + 10)
        res = oracle.evaluate_weight(h_tuple=h_tuple, x=x, weight_name=weight_name)
        if res.parity_blind:
            self.ledger.record(
                claim_name=f"parity_{weight_name}_{list(h_tuple)}",
                category="parity_blind_weight",
                obstruction=res.diagnostics[0],
                details=res.to_dict(),
            )
        return res

    def optimize_maynard_tao(
        self, k: int, degree: int = 3, max_denominator: int = 10_000
    ) -> SieveOptimizationResult:
        sieve = MaynardTaoSieve(k=k, degree=degree)
        return sieve.optimize_certified(max_denominator=max_denominator)

    def optimize_polymath8b(
        self,
        k: int,
        degree: int = 2,
        eps: Fraction | float | str | None = None,
        piecewise_cap: bool = True,
        max_denominator: int = 10_000,
    ) -> Polymath8bEvaluation:
        sieve = Polymath8bSieve(k=k, degree=degree, eps=eps, piecewise_cap=piecewise_cap)
        return sieve.optimize_certified(max_denominator=max_denominator)

    def optimize_piecewise_radial(
        self,
        k: int,
        degree: int = 2,
        knots: Sequence[Fraction | float | str] = (Fraction(0), Fraction(1, 2), Fraction(1)),
        max_denominator: int = 10_000,
    ) -> PiecewiseRadialEvaluation:
        sieve = PiecewiseRadialSieve(k=k, degree=degree, knots=knots)
        return sieve.optimize_certified(max_denominator=max_denominator)

    def optimize_high_precision(
        self, k: int, degree: int = 3, dps: int = 80, max_denominator: int = 10**6
    ) -> HighPrecisionSieveResult:
        sieve = HighPrecisionMaynardSieve(k=k, degree=degree, dps=dps)
        return sieve.optimize_certified(max_denominator=max_denominator)

    def optimize_separable(
        self, k: int, objective: str = "rigorous", dps: int = 80
    ) -> SeparableSieveResult:
        sieve = SeparableProductSieve(k=k, dps=dps)
        return sieve.optimize_separable(k=k, objective=objective)

    def search_engelsma_tuple(self, k: int, seed: int = 42) -> EngelsmaSearchResult:
        return EngelsmaTupleSearcher(k=k, seed=seed).search()

    def optimize_narrow_tuple(
        self,
        k: int,
        seed: int = 42,
        prime_windows: int = 2_000,
        ils_kicks: int = 12,
    ) -> NarrowTupleResult:
        return NarrowTupleOptimizer(k=k, seed=seed).optimize(
            prime_windows=prime_windows, ils_kicks=ils_kicks
        )

    def certify_multi_prime_gap(
        self,
        m: int,
        regime: str = "BV",
        method: str = "auto",
        k: int | None = None,
        degree: int = 4,
        dps: int = 80,
        record_witness: bool = True,
        export_lean_dir: str | Path | None = None,
        seed: int = 42,
    ) -> MultiPrimeGapCertificate:
        certifier = MultiPrimeGapCertifier(witnesses=self.witnesses)
        return certifier.certify(
            m=m,
            regime=regime,
            method=method,
            k=k,
            degree=degree,
            dps=dps,
            record_witness=record_witness,
            export_lean_dir=export_lean_dir,
            seed=seed,
        )

    def run_multi_prime_campaign(
        self,
        m_values: Sequence[int] = (2, 3, 4, 5),
        regimes: Sequence[str] = ("BV", "EH"),
        export_lean_dir: str | Path | None = None,
        dps: int = 80,
        seed: int = 42,
    ) -> dict[str, Any]:
        return run_multi_prime_campaign(
            m_values=m_values,
            regimes=regimes,
            witnesses=self.witnesses,
            export_lean_dir=export_lean_dir,
            dps=dps,
            seed=seed,
        )

    def verify_dispersion(self, claim: DispersionClaim) -> DispersionCheckResult:
        res = self.dispersion_checker.check(claim)
        if not res.feasible:
            self.ledger.record(
                claim_name=claim.name,
                category="dispersion_infeasible",
                obstruction=" | ".join(res.diagnostics),
                details=res.to_dict(),
            )
        return res

    def evaluate_bilinear_weight(
        self, h_tuple: Sequence[int], spec: WeightSpec, x: int = 30_000
    ) -> BilinearOracleResult:
        evaluator = BilinearOracleEvaluator(max_n=x + max(h_tuple) + 10)
        return evaluator.evaluate_spec(h_tuple=h_tuple, spec=spec, x=x)

    def frontier_summary(self) -> dict[str, Any]:
        return build_frontier_summary(self.witnesses, self.ledger)

    def evaluate_harman(self, spec: HarmanDecompositionSpec) -> HarmanEvaluationResult:
        res = self.harman_evaluator.evaluate(spec)
        if not res.legal or res.deficit_to_zero > 0:
            self.ledger.record(
                claim_name=spec.name,
                category="harman_illegal_spec" if not res.legal else "harman_buchstab_deficit",
                obstruction=" | ".join(res.violations or res.diagnostics),
                details=res.to_dict(),
            )
        return res

    def run_circle_method(
        self, config: CircleMethodConfig | None = None
    ) -> CircleMethodComparison:
        lab = CircleMethodLab(config or CircleMethodConfig())
        return lab.run_adversarial_comparison()

    def run_chowla_suite(
        self, max_n: int = 50_000, shift_h: int = 2, H: int = 500
    ) -> dict[str, Any]:
        lab = ChowlaLab(max_n=max_n)
        corr = lab.evaluate_chowla(shifts=(0, shift_h))
        mr = lab.evaluate_mr_short_intervals(X=max_n // 3, H=H)
        pret = lab.scan_pretentious_distance(x=min(max_n, 20_000))
        ent = lab.evaluate_entropy_decrement(shift_h=shift_h)
        return {
            "chowla_2pt": corr.to_dict(),
            "matomaki_radziwill": mr.to_dict(),
            "pretentious_scan": pret.to_dict(),
            "entropy_decrement": ent.to_dict(),
        }

    def verify_dichotomy(self, claim: DichotomyClaim) -> DichotomyCheckResult:
        res = self.dichotomy_checker.check(claim)
        if not res.dichotomy_valid:
            cat = "dichotomy_gap" if not res.exhaustive else "dichotomy_unsound"
            self.ledger.record(
                claim_name=claim.name,
                category=cat,
                obstruction=" | ".join(res.diagnostics),
                details=res.to_dict(),
            )
        return res
