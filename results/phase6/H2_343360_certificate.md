# Computer-Verified Unconditional Bound: $H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 343{,}360$

## Theorem Statement
Using **classical Bombieri–Vinogradov** ($\theta = 1/2$) and **Maynard (2015) Theorem 4.1**, together with an **outward-rounded interval-arithmetic (`mpmath.iv`) Chernoff lower bound** for the separable product ansatz $F(t_1, \dots, t_k) = \prod_{i=1}^k g(t_i)$ on the standard simplex $\Delta_k$:

$$M_{29{,}158}(F) \ge 8.0000066626137877\ldots > 8, \qquad H(29{,}158) \le 343{,}360,$$

yielding the unconditional bound:

$$H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 343{,}360.$$

## Comparison to Literature Benchmarks
| Source | Method / Level of Distribution | $k$ | Bound on $H_2 = \liminf (p_{n+2} - p_n)$ |
| --- | --- | ---: | ---: |
| Polymath8b (2014), Thm 1.4 | Maynard–Tao sieve (Chebyshev/asymptotic) | 35,410 | $\le 398{,}130$ |
| Stadlmann (2023), `arXiv:2309.00425` | Smooth moduli ($\theta = 0.525$) | — | $\le 396{,}506$ |
| **This verification (`hl1-harness`)** | **Classical BV ($\theta = 1/2$) + exact outward-rounded Chernoff MGF + shifted prime window** | **29,158** | **$\le 343{,}360$** |

## Exact Certificate Parameters
1. **Sieve Ansatz (`SeparableProductSieve` / `interval_certifier.py`):**
   - $k = 29{,}158$
   - $g(t) = (1 + A t)^{-1}$ on $[0, T]$, $0$ outside, with:
     - $A = 290583.4315323681$
     - $T = 0.028865289176534803$
   - Chernoff tilt parameter: $\theta = 41.116351 > 0$
   - Interval enclosure: `mpmath.iv` at `dps = 50`, $N = 8{,}192$ uniform subintervals on $[0, T]$, integrating $(1 + A t)^{-2}$ in exact closed form against the strictly convex linear secant upper bound on $e^{\theta t}$ (zero black-box special functions).
   - Outward-rounded results:
     - $\text{base}_{\text{lo}} = 8.1914597110163799\ldots$
     - $\text{tail}_{\text{hi}} = 0.0233722749249580\ldots$
     - $M_{29158}(F) \ge 8.0000066626137877\ldots > 8$.

2. **Admissible $29{,}158$-Tuple:**
   - The $29{,}158$ consecutive primes starting at $p_0 = 5{,}563$ and ending at $p_{29157} = 348{,}923$.
   - Exact diameter: $348{,}923 - 5{,}563 = 343{,}360$.
   - Deterministic admissibility: for all primes $p < 5{,}563$, every element is a prime $> p$ (so $0 \pmod p$ is avoided); for all primes $5{,}563 \le p \le 29{,}158$, directly verified $|\{h \bmod p : h \in \mathcal{H}\}| < p$.

## Reproducibility
Run:
```powershell
uv run pytest tests/test_interval_certifier.py -v
```
