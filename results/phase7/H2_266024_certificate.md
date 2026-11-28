# Computer-Verified Unconditional Bound: $H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 266{,}024$

## Theorem Statement
Using **classical Bombieri–Vinogradov** ($\theta = 1/2$) and **Maynard (2015) Theorem 4.1**, together with:
1. An **outward-rounded interval-arithmetic (`mpmath.iv`) Chernoff lower bound** for the generalized exponential-tilted separable product ansatz $F(t_1, \dots, t_k) = \prod_{i=1}^k g(t_i)$ on $\Delta_k$ with $g(t) = e^{-B t}(1 + A t)^{-\beta}\mathbf{1}_{[0, T]}(t)$:
   $$M_{23{,}787}(F) \ge 8.000012078804417\ldots > 8,$$
2. A **deterministically verified admissible $23{,}787$-tuple** constructed via Sutherland's greedy residue-avoidance sieve (`W = 267,470`, `cutoff = 354`):
   $$H(23{,}787) \le 266{,}024,$$

we obtain the unconditional bound:

$$H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le \mathbf{266{,}024}.$$

## Progression & Comparison to Literature Benchmarks
| Source | Method / Level of Distribution | $k$ | Bound on $H_2 = \liminf (p_{n+2} - p_n)$ |
| --- | --- | ---: | ---: |
| Polymath8b (2014), Thm 1.4 | Maynard–Tao sieve (Chebyshev/asymptotic) | 35,410 | $\le 398{,}130$ |
| Stadlmann (2023), `arXiv:2309.00425` | Smooth moduli ($\theta = 0.525$) | — | $\le 396{,}506$ |
| `hl1-harness` Phase 6 | Single-pole $(1+At)^{-1}$ + shifted prime window | 29,158 | $\le 343{,}360$ |
| **`hl1-harness` Phase 7** | **Exponential-tilted $e^{-Bt}(1+At)^{-\beta}$ (`mpmath.iv`) + Sutherland sieve** | **23,787** | **$\le 266{,}024$** |

## Exact Outward-Rounded Certificate Parameters
- **Sieve (`multipole_interval_sieve.py`):**
  - $k = 23{,}787$
  - $A = 1971173137/10000 = 197117.3137$
  - $B = 1354772973/50000000 = 27.09545946$
  - $\beta = 9964776079/10000000000 = 0.9964776079$
  - $T = 402799419/10000000000 = 0.0402799419$
  - $\theta = 2388333883/50000000 = 47.76667766$
  - Outward-rounded `mpmath.iv` lower bound: $M_{23787}(F) \ge 8.000012078804417 > 8$.
- **Admissible Tuple (`large_k_tuples.py`):**
  - `LargeKTupleCompressor().compress(23787)` $\to$ `diameter = 266,024`, `admissible = True`, `blocking_primes = []` (verified against every prime $p \le 23{,}787$).

## Additional Outward-Rounded `mpmath.iv` BV Milestones (Cubic-Taylor $O(1/N^4)$, ~0.042s each)
| $m$ | Threshold | $k$ | Provable `mpmath.iv` Lower Bound |
| ---: | ---: | ---: | ---: |
| 2 | $> 4$ | 385 | `4.00142935338876` |
| 3 | $> 8$ | 23,787 | `8.000012078804417` |
| 4 | $> 12$ | 1,772,604 | `12.00094002839462` |
| 5 | $> 16$ | 109,257,179 | `16.05861008847448` |

## Reproducibility
```bash
uv run pytest tests/test_phase7_multipole_iv.py tests/test_phase7_large_k_tuples.py -v
```
