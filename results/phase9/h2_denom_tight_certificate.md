# Computer-Verified Unconditional Bound: $H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le 142{,}464$

## Theorem Statement
Using **classical Bombieri–Vinogradov** ($\theta = 1/2$) and **Maynard (2015) Theorem 4.1**, together with:
1. A **100% outward-rounded interval-arithmetic (`mpmath.iv`) denominator-tightened & tilted Berry–Esseen layer-cake lower bound** for the exponential-tilted separable product ansatz $F(t_1, \dots, t_k) = \left(\prod_{i=1}^k g(t_i)\right)\mathbf{1}_{\sum t_i \le 1}$ with $g(t) = e^{-B_1 t}(1 + A_1 t)^{-\beta_1}\mathbf{1}_{[0, T]}(t)$:
   $$M_{13{,}451}(F) \ge 8.00001278530095\ldots > 8,$$
2. A **deterministically verified admissible $13{,}451$-tuple** constructed via our multi-offset Sutherland / Schinzel–Sierpinski greedy residue-avoidance sieve (`W = 143,140`, `x_min = -74,570`, `cutoff = 200`):
   $$H(13{,}451) \le 142{,}464,$$

we obtain the unconditional bound:

$$H_2 = \liminf_{n \to \infty} (p_{n+2} - p_n) \le \mathbf{142{,}464}.$$

## Progression & Comparison to Literature Benchmarks
| Source | Method / Level of Distribution | $k$ | Bound on $H_2 = \liminf (p_{n+2} - p_n)$ | Reduction vs. Polymath8b |
| --- | --- | ---: | ---: | ---: |
| Polymath8b (2014), Thm 1.4 | Maynard–Tao sieve (Chebyshev/asymptotic), $\theta = 1/2$ | 35,410 | $\le 398{,}130$ | — |
| Stadlmann (2023), `arXiv:2309.00425` | Smooth moduli ($\theta = 0.525$) | — | $\le 396{,}506$ | −0.4% |
| `hl1-harness` Phase 6 | Single-pole $(1+At)^{-1}$ + shifted prime window, $\theta = 1/2$ | 29,158 | $\le 343{,}360$ | −13.8% |
| `hl1-harness` Phase 7 | Exponential-tilted $e^{-Bt}(1+At)^{-\beta}$ (`mpmath.iv`) + Sutherland sieve, $\theta = 1/2$ | 23,787 | $\le 266{,}024$ | −33.2% |
| `hl1-harness` Phase 8 | 192-layer layer-cake Chernoff (`mpmath.iv`) + multi-offset/polished Sutherland sieve, $\theta = 1/2$ | 15,707 | $\le 168{,}828$ | −57.6% |
| **`hl1-harness` Phase 9** | **Denominator-tightened + exact non-asymptotic tilted Berry–Esseen layer-cake (`mpmath.iv`) + multi-offset Sutherland sieve, $\theta = 1/2$** | **13,451** | **$\le 142{,}464$** | **−64.2%** |

Relative to Phase 8 (`168,828` at `k = 15,707`), Phase 9 reduces $k$ by **2,256 (−14.4%)** and reduces the certified bound on $H_2$ by **26,364 (−15.6%)**.

## Mathematical Key: Denominator Tightening + Exact Non-Asymptotic Tilted Berry–Esseen (Bahadur–Rao)
Let $X_1, \dots, X_k$ be i.i.d. on $[0, T]$ with density $p(t) = g(t)^2 / \gamma_2$ ($\gamma_2 = \int_0^T g(t)^2\,dt$), $S_n = \sum_{i=1}^n X_i$, and $G(u) = \int_0^{\min(u, T)} g(t)\,dt$. Then
$$M_k(F) = \frac{k J_k(F)}{I_k(F)} = \frac{k}{\gamma_2 \, \mathbb{P}(S_k \le 1)} \, \mathbb{E}\!\left[G(1 - S_{k-1})^2\,\mathbf{1}_{S_{k-1} \le 1}\right].$$

1. **Outward-Rounded Denominator Upper Bound ($P_{\text{denom,hi}}$):**
   We rigorously certify in outward-rounded `mpmath.iv`:
   $$\mathbb{P}(S_k \le 1) \le P_{\text{denom,hi}} = \min\!\left(1,\ \Phi\!\left(\frac{1 - k\mu}{\sigma\sqrt{k}}\right) + \frac{C_{\text{BE}}\,\rho_3}{\sigma^3\sqrt{k}},\ \inf_{\eta > 0} e^{\eta} M_X(-\eta)^k \, R_{\text{left}}(\eta)\right),$$
   using Shevtsova's (2011) exact proven Berry–Esseen constant $C_{\text{BE}} = 0.4748$ for i.i.d. random variables and exact convexity-bounded left-tail MGFs $M_X(-\eta)$.

2. **Exact Non-Asymptotic Tilted Berry–Esseen (Bahadur–Rao) Right-Tail Bound:**
   For each layer $u_m \in (0, T]$ and exponent $\theta > 0$, define the exponentially tilted i.i.d. law $\tilde{p}_\theta(t) = e^{\theta t} p(t) / M_X(\theta)$ with mean $\tilde{\mu}_\theta$, variance $\tilde{\sigma}_\theta^2$, and third absolute central moment $\tilde{\rho}_{3,\theta}$. Let $n = k - 1$, $a = \theta \tilde{\sigma}_\theta \sqrt{n}$, $z_0 = \frac{(1 - u_m) - n\tilde{\mu}_\theta}{\tilde{\sigma}_\theta \sqrt{n}}$, and $\tilde{\epsilon}_\theta = \frac{0.4748\,\tilde{\rho}_{3,\theta}}{\tilde{\sigma}_\theta^3\sqrt{n}}$. By exact change of measure, integration by parts, and Shevtsova's Berry–Esseen bound applied to the tilted sum $\tilde{S}_n$, for **any** truncation point $z_1 \ge z_0$:
   $$\mathbb{P}(S_n > 1 - u_m) = e^{-\theta(1 - u_m)} M_X(\theta)^n \, \mathbb{E}\!\left[e^{-a(\tilde{Z}_n - z_0)}\mathbf{1}_{\tilde{Z}_n > z_0}\right] \le e^{-\theta(1 - u_m)} M_X(\theta)^n \cdot R_{\text{trunc}}(\theta, z_0, z_1),$$
   where
   $$R_{\text{trunc}}(\theta, z_0, z_1) = e^{a z_0 + a^2/2}\bigl(\Phi(-(z_0 + a)) - \Phi(-(z_1 + a))\bigr) + e^{-a(z_1 - z_0)}\bigl(1 - \Phi(z_1)\bigr) + \tilde{\epsilon}_\theta\bigl(2 - e^{-a(z_1 - z_0)}\bigr).$$
   Combining this with the un-tilted Berry–Esseen floor $q_m^{\text{BE}} = \max(0, \Phi(((1-u_m) - n\mu)/(\sigma\sqrt{n})) - \epsilon_{\text{BE}}(0))$ and summing by parts yields a 2×–4× tighter tail bound at every layer, dropping the certified $k$ from $15{,}707$ down to $13{,}451$.

3. **Zero-Cancellation Outward-Rounded Normal CDF (`norm_cdf_iv`):**
   Every evaluation of $\Phi(z)$ is enclosed in outward-rounded `mpmath.iv` via the strictly positive-term Kummer series $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} e^{-x^2}\sum_{n=0}^{\infty}\frac{2^n x^{2n+1}}{(2n+1)!!}$ with geometric tail remainder (and exact elementary Mills ratio $\Phi(-x) \le e^{-x^2/2}/(\sqrt{2\pi}\,x)$ for $x > 6$).

## Exact Outward-Rounded Certificate Parameters
- **Sieve (`src/hl1_harness/denom_tight_h2.py`):**
  - $k = 13{,}451$
  - $A_1 = 125956.1651$
  - $B_1 = 21.53631676$
  - $\beta_1 = 0.972824811$
  - $T = 0.1017380149$
  - Discretization: `n_layers = 224` hybrid log+linear layers, `n_lin = 512`, `n_log = 64` ($N = 798$ subintervals), `22` unique tilted exponents, `dps = 45`
  - Outward-rounded `mpmath.iv` lower bound:
    $$M_{13{,}451}(F) \ge \mathbf{8.00001278530095} > 8 \quad (\text{certified in } \approx 6.4\text{s}).$$
- **Admissible Tuple (`src/hl1_harness/piecewise_h2_pusher.py` + `large_k_tuples.py`):**
  - Baseline `LargeKTupleCompressor().compress(13451)` $\to$ `diameter = 142,706`
  - `polish_large_k_tuple(13451)` $\to$ `diameter = 142,540` (`-166` gain)
  - Targeted multi-offset Sutherland sweep (`W = 143,140`, `x_min = -74,570`, `cutoff = 200`) $\to$ **`diameter = 142,464`** (`-242` gain over baseline Sutherland)
  - Deterministic admissibility verification: `verify_admissible_large_k` $\to$ `admissible = True`, `blocking_primes = []` (checked against every prime $p \le 13{,}451$).

## Reproducibility
```bash
uv run pytest tests/test_phase9_denom_h2.py -v
```
