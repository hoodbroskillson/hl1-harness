# Phase 9 Workstream 3: Conditional Elliott–Halberstam Multi-Prime Frontier ($H_2, H_3, H_4, H_5$)

Outward-rounded interval-arithmetic (`mpmath.iv`) multi-layer **Layer-Cake Chernoff**
certification of $M_k(F) > 2(m - 1)$ under the **Elliott–Halberstam conjecture**
($\vartheta = 1$, Maynard 2015 Theorem 4.1), paired with upgraded multi-offset
Sutherland / Schinzel–Sierpinski admissible $k$-tuple compression and deterministic
admissibility verification.

## Phase 6 vs. Phase 9 Certified Elliott–Halberstam ($\vartheta = 1$) Frontier

| Bound | $m$ | Threshold $2(m-1)$ | Phase 6 $k$ | Phase 9 $k$ | $k$ Saved | Phase 6 $H_{m-1}$ | Phase 9 $H_{m-1}$ | Diameter Saved | `mpmath.iv` Lower Bound | Certified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| $H_2$ | 3 | 4.0 | 385 | **223** | **162** (−42.1%) | 2,820 | **1,452** | **1,368** (−48.5%) | `4.001068769714015` | **YES** |
| $H_3$ | 4 | 6.0 | 3,560 | **1,980** | **1,580** (−44.4%) | 34,930 | **17,146** | **17,784** (−50.9%) | `6.000276123153907` | **YES** |
| $H_4$ | 5 | 8.0 | 29,158 | **15,707** | **13,451** (−46.1%) | 351,166 | **168,828** | **182,338** (−51.9%) | `8.000021028468199` | **YES** |
| $H_5$ | 6 | 10.0 | — | **121,341** | *NEW* | — | **1,645,652** | *NEW* | `10.00078593282355` | **YES** |

## Mathematical Mechanism

For the positive decreasing exponential-tilted separable ansatz on $[0, T]$,
$$g(t) = e^{-B_1 t}(1 + A_1 t)^{-\beta_1}, \qquad F(t_1, \dots, t_k) = \left(\prod_{i=1}^k g(t_i)\right) \mathbf{1}_{\sum t_i \le 1},$$
the multi-layer Layer-Cake Chernoff decomposition partitions $[0, T]$ into
$0 = u_0 < u_1 < \dots < u_M = T$ with per-layer optimal Chernoff exponents $\theta_m > 0$:
$$M_k(F) \ge \frac{k}{\gamma_2}\left(G(u_M)^2 q_M + \sum_{m=1}^{M-1} G(u_m)^2 (q_m - q_{m+1})\right),$$
where every integral $\gamma_1, \gamma_2, G(u_m)$ and moment generating function
$\mathbb{E}[e^{\theta_m X}]$ is rigorously enclosed via exact closed-form power integrals
and exponential convexity bounds in outward-rounded `mpmath.iv`.
Under Elliott–Halberstam ($\vartheta = 1$), $M_k(F) > 2(m-1)$ implies
$H_{m-1} = \liminf_{n \to \infty}(p_{n+m-1} - p_n) \le H(k)$.

## Exact Certified Rational Parameters & Admissible Tuple Proofs

### $H_2$ ($m = 3$ primes in bounded intervals, $M_k(F) > 4.0$ under EH)

- **Certified tuple size:** $k = 223$ (Phase 6: $k = 385$; saved **162**)
- **Certified gap upper bound:** $H_2 \le \mathbf{1,452}$ (Phase 6: 2,820; saved **1,368**)
- **Exact rational parameters (`Fraction` inputs to `mpmath.iv`):**
  - $A_1 = \texttt{1126359143/1000000}$
  - $B_1 = \texttt{175186741/12500000}$
  - $\beta_1 = \texttt{8928560073/10000000000}$
  - $T = \texttt{456774891/2000000000}$
- **Layer-Cake `mpmath.iv` settings:** `n_layers = 95`, `n_lin = 256`, `dps = 40`
- **Provable lower bound:** $M_{223}(F) \ge \texttt{4.001068769714015} > 4.0$
- **Tuple construction:** `sutherland_multi_offset(W=1,462, x_min=-726, cutoff=3)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 223; blocking=[])` (`admissible = True`)
- **Verification time:** `0.64s`

### $H_3$ ($m = 4$ primes in bounded intervals, $M_k(F) > 6.0$ under EH)

- **Certified tuple size:** $k = 1,980$ (Phase 6: $k = 3,560$; saved **1,580**)
- **Certified gap upper bound:** $H_3 \le \mathbf{17,146}$ (Phase 6: 34,930; saved **17,784**)
- **Exact rational parameters (`Fraction` inputs to `mpmath.iv`):**
  - $A_1 = \texttt{664612409/50000}$
  - $B_1 = \texttt{887858861/50000000}$
  - $\beta_1 = \texttt{1941811167/2000000000}$
  - $T = \texttt{1559840883/10000000000}$
- **Layer-Cake `mpmath.iv` settings:** `n_layers = 95`, `n_lin = 256`, `dps = 40`
- **Provable lower bound:** $M_{1,980}(F) \ge \texttt{6.000276123153907} > 6.0$
- **Tuple construction:** `sutherland_multi_offset(W=17,400, x_min=-9,100, cutoff=65)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 1,980; blocking=[])` (`admissible = True`)
- **Verification time:** `0.64s`

### $H_4$ ($m = 5$ primes in bounded intervals, $M_k(F) > 8.0$ under EH)

- **Certified tuple size:** $k = 15,707$ (Phase 6: $k = 29,158$; saved **13,451**)
- **Certified gap upper bound:** $H_4 \le \mathbf{168,828}$ (Phase 6: 351,166; saved **182,338**)
- **Exact rational parameters (`Fraction` inputs to `mpmath.iv`):**
  - $A_1 = \texttt{85513491/625}$
  - $B_1 = \texttt{461026999/20000000}$
  - $\beta_1 = \texttt{4929875029/5000000000}$
  - $T = \texttt{603394487/5000000000}$
- **Layer-Cake `mpmath.iv` settings:** `n_layers = 191`, `n_lin = 512`, `dps = 40`
- **Provable lower bound:** $M_{15,707}(F) \ge \texttt{8.000021028468199} > 8.0$
- **Tuple construction:** `sutherland_multi_offset(W=169,500, x_min=-82,250, cutoff=250)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 15,707; blocking=[])` (`admissible = True`)
- **Verification time:** `2.53s`

### $H_5$ ($m = 6$ primes in bounded intervals, $M_k(F) > 10.0$ under EH)

- **Certified tuple size:** $k = 121,341$ (new certified frontier)
- **Certified gap upper bound:** $H_5 \le \mathbf{1,645,652}$
- **Exact rational parameters (`Fraction` inputs to `mpmath.iv`):**
  - $A_1 = \texttt{1290707767/1000}$
  - $B_1 = \texttt{289852671/10000000}$
  - $\beta_1 = \texttt{1984804923/2000000000}$
  - $T = \texttt{2360204359/25000000000}$
- **Layer-Cake `mpmath.iv` settings:** `n_layers = 96`, `n_lin = 256`, `dps = 40`
- **Provable lower bound:** $M_{121,341}(F) \ge \texttt{10.00078593282355} > 10.0$
- **Tuple construction:** `prime_window[121,439..1,767,091]`
- **Admissibility verification:** `prime_window_theorem (all 121,341 elements are primes > 121,341, avoiding 0 mod p for every p <= 121,341)` (`admissible = True`)
- **Verification time:** `0.64s`

## Reproducibility

Re-verify all four outward-rounded `mpmath.iv` certificates and admissible tuples:

```bash
uv run pytest tests/test_phase9_eh_geh.py -v
```

Regenerate this report directly from `verify_eh_frontier()`:

```bash
uv run python -m hl1_harness.eh_geh_frontier
```
