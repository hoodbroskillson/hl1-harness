# Computer-Verified Unconditional Bound: $H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 168{,}828$

## Theorem Statement
Using **classical Bombieri–Vinogradov** ($\theta = 1/2$) and **Maynard (2015) Theorem 4.1**, together with:
1. A **100% outward-rounded interval-arithmetic (`mpmath.iv`) 192-layer layer-cake Chernoff lower bound** for the exponential-tilted separable product ansatz $F(t_1, \dots, t_k) = \left(\prod_{i=1}^k g(t_i)\right)\mathbf{1}_{\sum t_i \le 1}$ with $g(t) = e^{-B_1 t}(1 + A_1 t)^{-\beta_1}\mathbf{1}_{[0, T]}(t)$:
   $$M_{15{,}707}(F) \ge 8.000021028468199\ldots > 8,$$
2. A **deterministically verified admissible $15{,}707$-tuple** constructed via our upgraded multi-offset Sutherland / Schinzel–Sierpinski greedy residue-avoidance sieve (`W = 169,500`, `x_min = -82,250`, `cutoff = 250`):
   $$H(15{,}707) \le 168{,}828,$$

we obtain the unconditional bound:

$$H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le \mathbf{168{,}828}.$$

## Progression & Comparison to Literature Benchmarks
| Source | Method / Level of Distribution | $k$ | Bound on $H_2 = \liminf (p_{n+2} - p_n)$ | Reduction vs. Polymath8b |
| --- | --- | ---: | ---: | ---: |
| Polymath8b (2014), Thm 1.4 | Maynard–Tao sieve (Chebyshev/asymptotic), $\theta = 1/2$ | 35,410 | $\le 398{,}130$ | — |
| Stadlmann (2023), `arXiv:2309.00425` | Smooth moduli ($\theta = 0.525$) | — | $\le 396{,}506$ | −0.4% |
| `hl1-harness` Phase 6 | Single-pole $(1+At)^{-1}$ + shifted prime window, $\theta = 1/2$ | 29,158 | $\le 343{,}360$ | −13.8% |
| `hl1-harness` Phase 7 | Exponential-tilted $e^{-Bt}(1+At)^{-\beta}$ (`mpmath.iv`) + Sutherland sieve, $\theta = 1/2$ | 23,787 | $\le 266{,}024$ | −33.2% |
| **`hl1-harness` Phase 8** | **192-layer layer-cake Chernoff (`mpmath.iv`) + multi-offset/polished Sutherland sieve, $\theta = 1/2$** | **15,707** | **$\le 168{,}828$** | **−57.6%** |

Relative to Phase 7 (`266,024` at `k = 23,787`), Phase 8 reduces $k$ by **8,080 (−34.0%)** and reduces the certified bound on $H_2$ by **97,196 (−36.5%)**.

## Mathematical Key: Exact Multi-Layer Layer-Cake Chernoff Bound
Let $X_1, \dots, X_k$ be i.i.d. on $[0, T]$ with density $g(t)^2 / \gamma_2$ ($\gamma_2 = \int_0^T g(t)^2\,dt$), $S_{k-1} = \sum_{i=1}^{k-1} X_i$, and $G(u) = \int_0^{\min(u, T)} g(t)\,dt$. Then $I_k(F) \le \gamma_2^k$ and
$$J_k(F) = \gamma_2^{k-1}\,\mathbb{E}\!\left[G(1 - S_{k-1})^2\,\mathbf{1}_{S_{k-1} \le 1}\right].$$
Previous single-step Chernoff bounds discarded the entire region $1 - T < S_{k-1} \le 1$ by replacing $G(1 - S_{k-1})^2 \ge \gamma_1^2 \mathbf{1}_{S_{k-1} \le 1 - T}$, forcing $T \approx 0.04$. Instead, for any partition $0 = u_0 < u_1 < \dots < u_M = T$, monotonicity of $G(u)^2$ gives the pointwise identity
$$G(1 - s)^2\,\mathbf{1}_{s \le 1} \ge \sum_{m=1}^{M} \bigl(G(u_m)^2 - G(u_{m-1})^2\bigr)\,\mathbf{1}_{s \le 1 - u_m}.$$
Taking expectations, bounding each tail $\mathbb{P}(S_{k-1} > 1 - u_m) \le p_m$ with its own optimal Chernoff exponent $\theta_m > 0$, setting $q_m = \max(0, 1 - p_m)$ (made monotonically non-increasing via running minimum), and applying summation by parts yields the manifestly non-negative, cancellation-free bound:
$$M_k(F) \ge \frac{k}{\gamma_2}\left(G(u_M)^2 q_M + \sum_{m=1}^{M-1} G(u_m)^2 (q_m - q_{m+1})\right).$$
This allows $T$ to triple from $0.0403$ to $0.1207$ while retaining $>99\%$ of the $J_k(F)$ mass, dropping the certified $k$ from $23{,}787$ to $15{,}707$.

## Exact Outward-Rounded Certificate Parameters
- **Sieve (`src/hl1_harness/piecewise_h2_pusher.py`):**
  - $k = 15{,}707$
  - $A_1 = 85513491 / 625 = 136821.5856$
  - $B_1 = 461026999 / 20000000 = 23.05134995$
  - $\beta_1 = 4929875029 / 5000000000 = 0.9859750058$
  - $c = 0$ (1-pole specialization of `certify_two_pole_separable_iv`; 2-pole $c > 0$ also verified in unit tests)
  - $T = 603394487 / 5000000000 = 0.1206788974$
  - Discretization: `n_layers = 192` hybrid log+linear layers, `n_lin = 512` subintervals, `dps = 45`
  - Outward-rounded `mpmath.iv` lower bound:
    $$M_{15{,}707}(F) \ge \mathbf{8.000021028468199} > 8 \quad (\text{certified in } \approx 4.3\text{s}).$$
- **Admissible Tuple (`src/hl1_harness/piecewise_h2_pusher.py` + `large_k_tuples.py`):**
  - Baseline `LargeKTupleCompressor().compress(15707)` $\to$ `diameter = 169,000`
  - Upgraded `polish_large_k_tuple(15707)` $\to$ `diameter = 168,878` (`-122` gain)
  - Targeted multi-offset Sutherland sweep (`W = 169,500`, `x_min = -82,250`, `cutoff = 250`) $\to$ **`diameter = 168,828`** (`-172` gain over baseline Sutherland)
  - Deterministic admissibility verification: `verify_admissible_large_k` $\to$ `admissible = True`, `blocking_primes = []` (checked against every prime $p \le 15{,}707$).

## Reproducibility
```bash
uv run pytest tests/test_phase8_h2_push.py -v
```
