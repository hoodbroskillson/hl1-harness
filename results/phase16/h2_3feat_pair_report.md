# Phase 16 Track 2: 3-Feature $(M_1, M_2, S)$ + Exact Periodized-DFT Pair-Penalty Report

## 1. Executive Summary

We fused Phase 15's 3-feature $(M_1, M_2, S)$ order-statistic enlarged-simplex sieve (`src/hl1_harness/h2_3407_pusher.py`, `k = 3,406`, $H_2 \le 30{,}606$) with our exact periodized-DFT two-variable pair-penalty engine (`src/hl1_harness/dft_pair_penalty.py`) into a unified 100% outward-rounded `mpmath.iv` certifier (`src/hl1_harness/h2_3feat_dft_pair.py`).

Under **100% unconditional classical Bombieri–Vinogradov ($\theta < 1/2$)** with explicit rational sieve level $\alpha = 999{,}999 / 2{,}000{,}000 = 0.4999995 < 1/2$ and enlargement $\varepsilon = 9/2048$ ($\alpha(1 + \varepsilon) < 1$):

- **New Unconditional Classical-BV Record — Breaks the `30,600` Barrier!**
  - At **`k = 3,407`** (narrowest contiguous 3,407-subtuple of `results/classical-bv-30634/tuple-3409.txt`, diameter `30,612`, deterministically verified admissible with 0 blocking primes $\le 3,407$):
    - `psi_grid_target = 1024`: $M_{3407, 9/2048} \ge 8.00051413612087536 > 8$, $K_{3407}/I_{3407} \le 5.88329 \times 10^{-6}$, $N_{\max} = 10$ $\implies$
      - **W-tricked classical-BV bound: $H_2 \le 30{,}596$** (**$-10$** vs `30,606`, **$-32$** vs `30,628`, **$-38$** vs `30,634`),
      - **Conservative un-W-tricked singular-series bound: $H_2 \le 30{,}600$** (**$-6$** vs `30,606`, **$-28$** vs `30,628`, **$-34$** vs `30,634`).
    - `psi_grid_target = 512` (fast live test, ~8.1s): $K_{3407}/I_{3407} \le 6.47336 \times 10^{-6}$, $N_{\max} = 9$ $\implies$ **W-tricked $H_2 \le 30{,}598$** (`-8` vs `30,606`), **singular-series $H_2 \le 30{,}600$** (`-6` vs `30,606`).
  - Directly on **`results/classical-bv-30634/tuple-3409.txt`** (`k = 3,409`, diameter `30,634`):
    - `psi_grid_target = 1024`: $M_{3409, 9/2048} \ge 8.00108746385017433 > 8$, $K_{3409}/I_{3409} \le 5.87723 \times 10^{-6}$, $N_{\max} = 22$ $\implies$ **W-tricked $H_2 \le 30{,}596$** (**$-10$** vs `30,606`, **$-38$** vs `30,634`), **singular-series $H_2 \le 30{,}606$** (`0` vs `30,606`).
  - Directly on **`k = 3,406`** (narrowest 3,406-subtuple, diameter `30,606`):
    - `psi_grid_target = 512`: $M_{3406, 9/2048} \ge 8.0002273370238548 > 8$, $K_{3406}/I_{3406} \le 6.47672 \times 10^{-6}$, $N_{\max} = 4$ $\implies$ **W-tricked $H_2 \le 30{,}600$** (`-6` vs `30,606`), **singular-series $H_2 \le 30{,}602$** (`-4` vs `30,606`).

---

## 2. Exact Mathematical Formulation & Soundness Guarantees

### 2.1 Exact 2-Step Markov Closure of $(M_1, M_2)$

For the 3-feature trial function $F(t_1, \dots, t_k) = (\prod_{i=1}^k g(t_i))\,H(M_1, M_2, S)$ partitioned into $P = M(M+1)/2$ disjoint categories $C(m_1, m_2)$ ($0 \le m_2 \le m_1 < M$):
- Fixing the $(k - 2)$ outer coordinates in category $p = (m_1, m_2)$ with sum $s = \sum_{l=1}^{k-2} t_l$, adjoining $(u, v) \in I_{b_u} \times I_{b_v}$ lands deterministically in output category
  $$p^* = (m_1^*, m_2^*) = \mathrm{top2}(m_1, m_2, b_u, b_v).$$
- Thus $\iint_{[0,\infty)^2} F(t_1, \dots, t_{k-2}, u, v)\,du\,dv = (\prod_{l=1}^{k-2} g(t_l))\,W_p(s) / A^2$, where
  $$W_p(s) = \sum_{b_u=0}^{M-1}\sum_{b_v=0}^{M-1} \iint_{I_{b_u} \times I_{b_v}} U'(u) U'(v)\,H\!\big(\mathrm{top2}(m_1, m_2, b_u, b_v),\; s + u + v\big)\,du\,dv.$$

### 2.2 Zero-Cancellation Nonnegative 2D Convolution Upper Bound

On a uniform super-cell grid $\delta = S h$:
1. Every box $I_m = (B_{m-1} h, B_m h]$ is enclosed in $[L_m \delta, R_m \delta]$ ($L_m = \lfloor B_{m-1}/S\rfloor$, $R_m = \lceil B_m / S\rceil$), with cancellation-free outward-rounded `mpmath.iv` increments $\Delta U_q = \log(1 + A\delta / (1 + A q\delta)) + d\delta$.
2. For every $(s, u, v) \in J_q \times [q_u\delta, (q_u+1)\delta] \times [q_v\delta, (q_v+1)\delta]$ with $q_u + q_v = t$, we have $s + u + v \in [(q+t)\delta, (q+t+3)\delta]$, so $H(p^*, s + u + v) \le H_{\mathrm{env}}[p^*, q + t] := \max\{H[p^*, a] : (R_{a-1}, R_a] \cap ((q+t)\delta, (q+t+3)\delta) \ne \emptyset\}$.
3. Forming the nonnegative discrete convolution $c_{\mathrm{hi}}^{(b_u, b_v)}[t] = \sum_{q_u + q_v = t} \Delta U_{q_u}^{\mathrm{hi}} \Delta U_{q_v}^{\mathrm{hi}}$ (with Higham nonnegative inner-product rounding factors) yields a **100% nonnegative, zero-cancellation** upper bound
   $$\sup_{s \in J_q} W_p(s) \le \sum_{b_u, b_v} \sum_t c_{\mathrm{hi}}^{(b_u, b_v)}[t]\,H_{\mathrm{env}}\!\big[\mathrm{top2}(m_1, m_2, b_u, b_v),\; q + t\big],$$
   accumulated against periodized cell-mass upper bounds $\nu_{k-2}^{\mathrm{per}}(p)(J_q)$ in exact arbitrary-precision Python integers ($\mathrm{UNIT\_M} = 2^{54}$, $\mathrm{W\_UNIT} = 2^{20}$).
4. **3-Way Batched Libm-Free Periodized DFT** (`k >= 6` enforced so order $k - 3 \ge 3$ tail bounds are valid) computes all three orders $j \in \{k-2, k-1, k\}$ simultaneously, explicitly subtracting the Markov periodic wraparound bound $\sum_{m_1} (\max_{m_2 \le m_1, a} H[(m_1, m_2), a])^2\,\mathrm{wrap}_{k, m_1}$ from the unperiodized denominator lower bound `I_k_norm_lower`.

---

## 3. Complete Classical-BV Certification Table (`k = 3,406..3,412`)

### 3.1 Sharpest `psi_grid_target = 1024` Record Certificates (`dps = 40`, `inv_h = 16,384`, `modes = 768`, `M = 18`, `P = 171`)

| $k$ | Tuple Diam | $M_{k, 9/2048}$ Lower Bound | $K_k / I_k$ Upper Bound | $N_{\max}$ | Certified $H_2$ (W-trick) | vs `30,606` | vs `30,628` | vs `30,634` | Certified $H_2$ (Sing. Series) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3,407** | **30,612** | **`8.00051413612087536`** | **`5.88329e-06`** | **10** | **30,596** | **`-10`** | **`-32`** | **`-38`** | **30,600** (`-6` vs `30,606`) |
| **3,409** | **30,634** | **`8.00108746385017433`** | **`5.87723e-06`** | **22** | **30,596** | **`-10`** | **`-32`** | **`-38`** | 30,606 (`0` vs `30,606`) |

### 3.2 Full `k = 3,406..3,412` Sweep (`psi_grid_target = 512`, `dps = 40`, `inv_h = 16,384`, `modes = 768`)

| $k$ | Tuple Diam | $M_{k, 9/2048}$ Lower Bound | $K_k / I_k$ Upper Bound | Penalty / Pair | $N_{\max}$ | Certified $H_2$ (W-trick) | vs `30,606` | Certified $H_2$ (Sing. Series) | vs `30,606` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,406 | 30,606 | `8.0002273370238548` | `6.47672e-06` | `1.30680e-05` | 4 | **30,600** | **`-6`** | **30,602** | **`-4`** |
| **3,407** | **30,612** | **`8.00051413612087536`** | **`6.47336e-06`** | **`1.30612e-05`** | **9** | **30,598** | **`-8`** | **30,600** | **`-6`** |
| 3,408 | 30,628 | `8.00080084461595753` | `6.46999e-06` | `1.30544e-05` | 15 | **30,598** | **`-8`** | 30,606 | `0` |
| 3,409 | 30,634 | `8.00108746385017433` | `6.46663e-06` | `1.30476e-05` | 20 | **30,598** | **`-8`** | 30,610 | `+4` |
| 3,410 | 30,642 | `8.00137450788189497` | `6.46327e-06` | `1.30409e-05` | 26 | **30,598** | **`-8`** | 30,614 | `+8` |
| 3,411 | 30,646 | `8.00166095344769523` | `6.45992e-06` | `1.30341e-05` | 31 | **30,598** | **`-8`** | 30,618 | `+12` |
| 3,412 | 30,652 | `8.0019473101615457` | `6.45657e-06` | `1.30273e-05` | 37 | **30,600** | **`-6`** | 30,620 | `+14` |

---

## 4. Verification & Reproducibility

- Module: `src/hl1_harness/h2_3feat_dft_pair.py`
- Test suite: `tests/test_phase16_h2_3feat_pair.py`
- Command: `uv run pytest tests/test_phase16_h2_3feat_pair.py -v`
