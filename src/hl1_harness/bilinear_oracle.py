"""Parameterized custom sieve and bilinear Type II weights for AdversarialOracle."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from hl1_harness.adversarial_oracle import AdversarialOracle, ParityCheckResult


WeightKind = Literal["selberg", "vaughan_type_ii", "chen_switching"]


@dataclass
class WeightSpec:
    """Structured specification for a parameterized sieve or bilinear weight."""

    kind: WeightKind
    params: dict[str, Any] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        valid_kinds = {"selberg", "vaughan_type_ii", "chen_switching"}
        if self.kind not in valid_kinds:
            raise ValueError(
                f"Unknown weight kind {self.kind!r}. Choose from {sorted(valid_kinds)}."
            )
        if not self.name:
            self.name = f"{self.kind}_weight"


@dataclass
class BilinearOracleResult:
    """Evaluation of a parameterized weight against AdversarialOracle."""

    weight_name: str
    weight_kind: WeightKind
    params: dict[str, Any]
    h_tuple: list[int]
    x: int
    uses_prime_oracle: bool
    uses_omega_on_shift: bool
    switched_shift: int | None
    parity_blind: bool
    even_to_odd_ratio: float
    parity_result: ParityCheckResult
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_mobius(spf: np.ndarray, limit: int) -> np.ndarray:
    """Compute Mobius function mu(d) for 0..limit using precomputed spf."""
    mu = np.ones(limit + 1, dtype=np.int8)
    mu[0] = 0
    for d in range(2, limit + 1):
        p = int(spf[d])
        prev = d // p
        if prev % p == 0:
            mu[d] = 0
        else:
            mu[d] = -mu[prev]
    return mu


def make_selberg_weight(
    oracle: AdversarialOracle,
    h_tuple: Sequence[int],
    x: int,
    level_R: int | None = None,
    power: float = 1.0,
) -> np.ndarray:
    """Generalized Selberg sieve weight:

        w(n) = (sum_{h in H} sum_{d | (n+h), d <= R} mu(d) * (1 - log(d) / log(R))^power)^2

    Uses only small divisors d <= R (Type I information) and is expected to be parity-blind.
    """
    if power <= 0.0:
        raise ValueError(f"power must be positive, got {power}")
    R = int(level_R) if level_R is not None else max(3, int(x ** 0.2))
    if R < 2:
        raise ValueError(f"level_R must be >= 2, got {R}")
    if R > oracle.max_n:
        raise ValueError(f"level_R = {R} exceeds oracle.max_n = {oracle.max_n}")

    log_R = math.log(R)
    mu = _compute_mobius(oracle.spf, R)

    weights = np.zeros(x + 1, dtype=np.float64)
    for d in range(1, R + 1):
        if mu[d] == 0:
            continue
        t = max(0.0, 1.0 - math.log(d) / log_R)
        lam_d = float(mu[d]) * (t ** power)
        for h in h_tuple:
            start = (-int(h)) % d
            if start == 0:
                start = d
            weights[start : x + 1 : d] += lam_d
    weights[0] = 0.0
    return weights * weights


def make_vaughan_type_ii_weight(
    oracle: AdversarialOracle,
    h_tuple: Sequence[int],
    x: int,
    U: int | None = None,
    V: int | None = None,
) -> np.ndarray:
    """Bilinear Type II convolution weight built purely from divisor factorizations (NO prime oracle):

        w(n) = (sum_{a * b = n + h_0, a > U, b > V} mu(a) * log(b))^2

    Tests how genuine Type II bilinear divisor structure interacts with (1 + lambda) vs (1 - lambda).
    """
    unique_h = sorted(set(int(h) for h in h_tuple))
    h0 = unique_h[0]
    max_val = x + h0
    if max_val > oracle.max_n:
        raise ValueError(f"x + h_0 = {max_val} exceeds oracle.max_n = {oracle.max_n}")

    u_val = int(U) if U is not None else max(2, int(x ** 0.15))
    v_val = int(V) if V is not None else max(2, int(x ** 0.15))
    if u_val < 1 or v_val < 1:
        raise ValueError(f"U and V must be >= 1, got U={u_val}, V={v_val}")

    max_a = max_val // (v_val + 1)
    if max_a <= u_val:
        raise ValueError(
            f"Empty Type II range: (U+1)*(V+1) = {(u_val + 1) * (v_val + 1)} > x + h_0 = {max_val}"
        )

    mu = _compute_mobius(oracle.spf, max_a)
    max_b = max_val // (u_val + 1)
    log_table = np.zeros(max_b + 1, dtype=np.float64)
    log_table[1:] = np.log(np.arange(1, max_b + 1, dtype=np.float64))

    conv = np.zeros(max_val + 1, dtype=np.float64)
    for a in range(u_val + 1, max_a + 1):
        mu_a = int(mu[a])
        if mu_a == 0:
            continue
        b_hi = max_val // a
        b_vals = np.arange(v_val + 1, b_hi + 1, dtype=np.int64)
        m_vals = a * b_vals
        conv[m_vals] += float(mu_a) * log_table[b_vals]

    weights = np.zeros(x + 1, dtype=np.float64)
    vals = conv[1 + h0 : x + 1 + h0]
    weights[1 : x + 1] = vals * vals
    return weights


def make_chen_switching_weight(
    oracle: AdversarialOracle,
    h_tuple: Sequence[int],
    x: int,
    z_small: int | None = None,
    p2_weight: float = 0.25,
) -> np.ndarray:
    """Chen-style switching sieve weight on the switched shift h_1 (or h_0 if singleton).

    Combines a Selberg sieve weight with a switching indicator on n + h_1 detecting
    primes (Omega = 1, weight 1.0) or P_2 semiprimes (Omega = 2, weight p2_weight)
    with smallest prime factor >= z_small.

    Note: Uses oracle.spf and oracle.omega ONLY on the switched shift n + h_1;
    BilinearOracleEvaluator records `uses_omega_on_shift = True` so callers can
    distinguish legitimate bilinear switching from prime-oracle leakage.
    """
    if p2_weight < 0.0:
        raise ValueError(f"p2_weight must be >= 0, got {p2_weight}")
    unique_h = sorted(set(int(h) for h in h_tuple))
    h_switch = unique_h[1] if len(unique_h) >= 2 else unique_h[0]
    if x + unique_h[-1] > oracle.max_n:
        raise ValueError(
            f"x + max(H) = {x + unique_h[-1]} exceeds oracle.max_n = {oracle.max_n}"
        )

    z = int(z_small) if z_small is not None else max(3, int(x ** 0.15))
    base_w = make_selberg_weight(oracle, unique_h, x, level_R=max(3, z), power=1.0)

    spf_slice = oracle.spf[1 + h_switch : x + 1 + h_switch]
    omega_slice = oracle.omega[1 + h_switch : x + 1 + h_switch]

    rough_mask = spf_slice >= z
    switch_factor = np.zeros(x, dtype=np.float64)
    switch_factor[rough_mask & (omega_slice == 1)] = 1.0
    switch_factor[rough_mask & (omega_slice == 2)] = float(p2_weight)

    weights = np.zeros(x + 1, dtype=np.float64)
    weights[1 : x + 1] = base_w[1 : x + 1] * switch_factor
    return weights


class BilinearOracleEvaluator:
    """Evaluates parameterized WeightSpecs against AdversarialOracle."""

    def __init__(
        self,
        max_n: int = 50_000,
        z_rough: int | None = None,
        pretentious_q: int = 5,
    ) -> None:
        self.oracle = AdversarialOracle(
            max_n=max_n, z_rough=z_rough, pretentious_q=pretentious_q
        )

    def build_weight(
        self, spec: WeightSpec, h_tuple: Sequence[int], x: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Build the weight array and leakage/provenance metadata for a WeightSpec."""
        unique_h = sorted(set(int(h) for h in h_tuple))
        params = dict(spec.params)

        if spec.kind == "selberg":
            w = make_selberg_weight(
                self.oracle,
                unique_h,
                x,
                level_R=params.get("level_R"),
                power=float(params.get("power", 1.0)),
            )
            meta = {
                "uses_prime_oracle": False,
                "uses_omega_on_shift": False,
                "switched_shift": None,
            }
            return w, meta

        if spec.kind == "vaughan_type_ii":
            w = make_vaughan_type_ii_weight(
                self.oracle,
                unique_h,
                x,
                U=params.get("U"),
                V=params.get("V"),
            )
            meta = {
                "uses_prime_oracle": False,
                "uses_omega_on_shift": False,
                "switched_shift": None,
            }
            return w, meta

        if spec.kind == "chen_switching":
            h_switch = unique_h[1] if len(unique_h) >= 2 else unique_h[0]
            w = make_chen_switching_weight(
                self.oracle,
                unique_h,
                x,
                z_small=params.get("z_small"),
                p2_weight=float(params.get("p2_weight", 0.25)),
            )
            meta = {
                "uses_prime_oracle": False,
                "uses_omega_on_shift": True,
                "switched_shift": h_switch,
            }
            return w, meta

        raise ValueError(f"Unsupported weight kind: {spec.kind!r}")

    def evaluate(
        self,
        spec: WeightSpec,
        h_tuple: Sequence[int],
        x: int | None = None,
        parity_threshold: float = 0.25,
    ) -> BilinearOracleResult:
        """Evaluate a WeightSpec against the adversarial parity and pretentious models."""
        unique_h = sorted(set(int(h) for h in h_tuple))
        max_h = unique_h[-1]
        x_eff = (self.oracle.max_n - max_h) if x is None else int(x)

        weights, meta = self.build_weight(spec, unique_h, x_eff)
        parity_res = self.oracle.evaluate_weight(
            h_tuple=unique_h,
            x=x_eff,
            weight_fn=lambda _h, _x: weights,
            weight_name=spec.name,
            parity_threshold=parity_threshold,
        )

        diagnostics = list(parity_res.diagnostics)
        if spec.kind == "selberg":
            diagnostics.append(
                "Weight provenance: pure Type I Selberg divisor weight (no prime/Omega oracle)."
            )
        elif spec.kind == "vaughan_type_ii":
            diagnostics.append(
                "Weight provenance: pure Type II bilinear divisor convolution (no prime/Omega oracle)."
            )
        elif spec.kind == "chen_switching":
            diagnostics.append(
                f"OMEGA-ON-SHIFT METADATA: chen_switching uses Omega(n + {meta['switched_shift']}) <= 2 "
                f"on shifted entry h={meta['switched_shift']}; verify parity sensitivity is backed by "
                f"a legitimate switching identity rather than prime-oracle leakage."
            )

        return BilinearOracleResult(
            weight_name=spec.name,
            weight_kind=spec.kind,
            params=dict(spec.params),
            h_tuple=unique_h,
            x=x_eff,
            uses_prime_oracle=bool(meta["uses_prime_oracle"]),
            uses_omega_on_shift=bool(meta["uses_omega_on_shift"]),
            switched_shift=meta["switched_shift"],
            parity_blind=parity_res.parity_blind,
            even_to_odd_ratio=parity_res.even_to_odd_ratio,
            parity_result=parity_res,
            diagnostics=diagnostics,
        )
