# Phase 15 Track A3: Exact Periodized-DFT Outward-Rounded Pair-Penalty Report

## 1. Executive Summary

We upgraded the Phase 13 separable-product pair-penalty engine (`src/hl1_harness/pair_penalty_sieve.py`) to the full 2D $(\max t_i, \sum t_i)$ $\varepsilon$-enlarged simplex ansatz (`src/hl1_harness/arb_enlarged_simplex.py`) via a 100% outward-rounded `mpmath.iv` + Rump/Higham libm-free periodized-DFT certifier (`src/hl1_harness/dft_pair_penalty.py`).

Under **100% unconditional classical Bombieri–Vinogradov ($\theta < 1/2$)** with explicit rational sieve level $\alpha = 999{,}999 / 2{,}000{,}000 = 0.4999995 < 1/2$ and enlargement $\varepsilon = 9/2048$ ($\alpha(1 + \varepsilon) < 1$):

- **Directly on `results/classical-bv-30634/tuple-3409.txt` (`k = 3,409`, full-tuple diameter `30,634`)**:
  - $M_{3409, 9/2048} \ge 8.0003000878128816 > 8$,
  - $K_{3409}(F) / I_{3409}(F) \le 6.024642806775165 \times 10^{-6}$,
  - Single-pair penalty $C_{\mathrm{pair}}(\alpha, \varepsilon) \cdot (K_{3409}/I_{3409}) \le 1.215584089670433 \times 10^{-5}$,
  - Certified absorbable long pairs: **$N_{\max} = 6$**,
  - **W-tricked classical-BV bound: $H_2 \le 30{,}620$** (**$-14$** below `30,634`, **$-8$** below Phase 13's `30,628`),
  - **Conservative un-W-tricked singular-series bound: $H_2 \le 30{,}624$** (**$-10$** below `30,634`, **$-4$** below `30,628`).
- **On deterministically verified admissible extensions `k = 3,411` (diameter `30,646`) and `k = 3,412` (diameter `30,652`)**:
  - `k = 3,411`: $M_{3411, 9/2048} \ge 8.0008739128595856$, $K/I \le 6.018427035889059 \times 10^{-6}$, $N_{\max} = 17$ $\implies$ **$H_2 \le 30{,}618$** (**$-16$** below `30,634`, **$-10$** below `30,628`).
  - `k = 3,412`: $M_{3412, 9/2048} \ge 8.00116069749812375$, $K/I \le 6.015343976886253 \times 10^{-6}$, $N_{\max} = 23$ $\implies$ **$H_2 \le 30{,}618$** (**$-16$** below `30,634`, **$-10$** below `30,628`).

---

## 2. Exact Mathematical Formulation & Soundness Guarantees

### 2.1 Two-Variable Pair-Penalty Integral for the 2D Enlarged-Simplex Ansatz

For $g(t) = (1 + A t)^{-1} + d/A$ on $[0, B_*]$ and $U(t) = \log(1 + A t) + d t$ (so $U'(t) = A g(t)$), the 2D enlarged-simplex trial function is
$$F(t_1, \dots, t_k) = \left(\prod_{i=1}^k g(t_i)\right) \sum_{m=0}^{M-1} \sum_{a=0}^{P-1} c_{m, a}\,\mathbf{1}_{\max_i t_i \le B_m}\,\mathbf{1}_{\sum_i t_i \le R_a},$$
where $c_{m, a}$ are the exact integer backward-from-the-upper-edge differences of the nonnegative integer height table $H_{m, a}$.

Fixing the $(k-2)$ outer coordinates in maximum-category $m$ with sum $s = \sum_{l=1}^{k-2} t_l$, the inner two-variable integral is
$$\iint_{[0,\infty)^2} F(t_1, \dots, t_{k-2}, u, v)\,du\,dv = \left(\prod_{l=1}^{k-2} g(t_l)\right) \frac{W_m(s)}{A^2}, \qquad W_m(s) = \sum_{m'=m}^{M-1} \sum_{a=0}^{P-1} c_{m', a}\,\Psi\!\big(B_{m'}, (R_a - s)_+\big),$$
where the 2D triangular-box primitive $\Psi(b, x) = \iint_{0 \le u, v \le b,\; u + v \le x} U'(u) U'(v)\,du\,dv$ satisfies the exact symmetry identity for all $0 \le x \le 2b$ (with $u_{\mathrm{lo}} = \max(0, x - b)$):
$$\Psi(b, x) = 2\,U(u_{\mathrm{lo}})\,U(b) + 2\int_{u_{\mathrm{lo}}}^{x/2} U'(u)\,U(x - u)\,du - U(x/2)^2, \qquad \Psi(b, x) = U(b)^2 \text{ for } x \ge 2b.$$
Normalizing by $C = \int_0^{B_*} g(t)^2\,dt$ gives the exact quotient
$$\frac{K_k(F)}{I_k(F)} = \frac{1}{A^4 C^2}\,\frac{\sum_{m=0}^{M-1} \int_0^{R_{P-1}} W_m(s)^2\,d\nu_{k-2, m}(s)}{\sum_{m=0}^{M-1} \int_0^{R_{P-1}} H(B_m, s)^2\,d\nu_{k, m}(s)}.$$

### 2.2 Outward-Rounded `mpmath.iv` Soundness Invariants

1. **3-Way Batched Libm-Free Periodized DFT**: `_iv_dft_cells_batched_3way` computes outward-rounded integer cell-mass enclosures (scaled by $\mathrm{UNIT} = 2^{68}$) for all three convolution orders $j \in \{k-2, k-1, k\}$ simultaneously, using `_compute_all_box_transforms_iv` (self-certified Gauss–Legendre with Cauchy-stadium remainders), `_iv_tails` (requiring $k \ge 5$ so $k - 2 \ge 3$), and libm-free Taylor sin/cos + Rump/Higham matrix-matrix balls.
2. **Rigorous Lower Bound on $I_k(F)/C^k$**: To upper-bound $K_k/I_k$, `certify_dft_pair_penalty_iv` computes an explicit lower bound `I_k_norm_lower` on the *unperiodized* denominator by subtracting the exact Markov periodic wraparound bound $\sum_m (\max_a H_{m, a})^2\,\mathrm{wrap}_{k, m}$ (with $\mathrm{wrap}_{k, m} = (C_{B_m}/C)^k \mathbb{E}[e^{\tau X}]^k e^{-\tau L}$).
3. **Exact Integer Accumulation of $W_m^{\mathrm{hi}}(J_q)$**: `precompute_psi_tables_iv` evaluates $U(r\delta)$ and cancellation-free $\Delta U_q = \log(1 + A\delta/(1 + A q\delta)) + d\delta$ in outward-rounded `mpmath.iv` (zero libm calls), encloses $\Psi(b, r\delta)$ via monotone Riemann–Stieltjes sums with Higham nonnegative dot-product bounds, and scales endpoints outward into exact Python integers ($\mathrm{PSI\_UNIT} = 2^{40}$). Sign-propagated super-cell upper bounds $W_m^{\mathrm{hi}}(J_q) \ge \sup_{s \in J_q} W_m(s)$ and $K_k/C^{k-2}$ are accumulated in exact arbitrary-precision integer arithmetic, where periodized mass $\nu_{k-2, m}^{\mathrm{per}}(J_q) \ge \nu_{k-2, m}(J_q)$ is automatically a rigorous upper bound.
4. **Classical BV Sieve Level**: `choose_bv_sieve_alpha` selects an explicit rational $\alpha = 999{,}999 / 2{,}000{,}000 < 1/2$, so classical Bombieri–Vinogradov unconditionally supplies $\theta \in (\alpha, 1/2)$ with $\alpha(1 + \varepsilon) < 1$.

---

## 3. Classical-BV End-Pair Trimming Results (`k = 3,408..3,420`)

All tuples are deterministically verified admissible via `verify_tuple_diameter_exact` (all primes $p \le k$ checked), anchored on `results/classical-bv-30634/tuple-3409.txt` (diameter `30,634`).

### 3.1 High-Resolution Record Certificates (`inv_h = 65,536`, `modes = 768`, `n_boxes = 28`, `n_radii = 139`, `dps = 40`)

| $k$ | Tuple Diam | $M_{k, 9/2048}$ Lower Bound | $K_k / I_k$ Upper Bound | Penalty / Pair | $N_{\max}$ | Certified $H_2$ (W-trick) | vs `30,628` | vs `30,634` | Certified $H_2$ (Sing. Series) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,408 | 30,628 | `8.0000087464` (Phase 13) | $\approx 6.03 \times 10^{-6}$ | $\approx 1.22 \times 10^{-5}$ | 0 | **30,628** | `0` | `-6` | 30,628 |
| **3,409** | **30,634** | **`8.0003000878128816`** | **`6.0246428e-06`** | **`1.2155841e-05`** | **6** | **30,620** | **`-8`** | **`-14`** | **30,624** (`-4` / `-10`) |
| **3,411** | **30,646** | **`8.0008739128595856`** | **`6.0184270e-06`** | **`1.2143299e-05`** | **17** | **30,618** | **`-10`** | **`-16`** | 30,630 (`+2` / `-4`) |
| **3,412** | **30,652** | **`8.0011606974981238`** | **`6.0153440e-06`** | **`1.2137079e-05`** | **23** | **30,618** | **`-10`** | **`-16`** | 30,630 (`+2` / `-4`) |

### 3.2 Medium-Resolution Sweep (`inv_h = 32,768`, `modes = 576`, `n_boxes = 24`, `dps = 40`)

| $k$ | Tuple Diam | $M_{k, 9/2048}$ Lower Bound | $K_k / I_k$ Upper Bound | $N_{\max}$ | Certified $H_2$ (W-trick) | vs `30,628` | vs `30,634` | Certified $H_2$ (Sing. Series) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,409 | 30,634 | `7.999979` | `5.97916e-06` | 0 | 30,634 | `+6` | `0` | 30,634 |
| 3,410 | 30,642 | `8.000265` | `5.97610e-06` | 5 | 30,630 | `+2` | `-4` | 30,632 |
| 3,411 | 30,646 | `8.000552` | `5.97300e-06` | 11 | 30,628 | `0` | `-6` | 30,632 |
| 3,412 | 30,652 | `8.000839` | `5.96995e-06` | 17 | **30,626** | **`-2`** | **`-8`** | 30,634 |

### 3.3 Fast Compact Sweep Across `k = 3,410..3,420` (`inv_h = 16,384`, `modes = 448`, `n_boxes = 18`, `dps = 40`)

| $k$ | Tuple Diam | $M_{k, 9/2048}$ Lower | $K_k / I_k$ Upper | $N_{\max}$ | Certified $H_2$ (W-trick) | Shaved from Tuple |
|---:|---:|---:|---:|---:|---:|---:|
| 3,410 | 30,642 | `7.999694` | `5.8826e-06` | 0 | 30,642 | 0 |
| 3,411 | 30,646 | `7.999981` | `5.8795e-06` | 0 | 30,646 | 0 |
| 3,412 | 30,652 | `8.000267` | `5.8765e-06` | 5 | 30,640 | 12 |
| 3,413 | 30,666 | `8.000553` | `5.8735e-06` | 11 | 30,640 | 26 |
| 3,414 | 30,684 | `8.000839` | `5.8705e-06` | 17 | 30,640 | 44 |
| 3,415 | 30,694 | `8.001125` | `5.8675e-06` | 23 | 30,640 | 54 |
| 3,416 | 30,714 | `8.001411` | `5.8645e-06` | 29 | 30,642 | 72 |
| 3,418 | 30,742 | `8.001984` | `5.8585e-06` | 41 | 30,656 | 86 |
| 3,420 | 30,766 | `8.002555` | `5.8525e-06` | 53 | 30,670 | 96 |

**Takeaway**: Because the long-pair count $|E_D(\mathcal{H})|$ grows quadratically as $\sim \frac{1}{2}((D_{\mathrm{full}} - D)/9)^2$ while the excess sieve margin $(\frac{\alpha}{2} M_{k, \varepsilon} - 2)$ grows linearly in $(k - 3408)$, the optimal classical-BV pair-penalty sweet spot lies at **`k = 3,409..3,412`**, where exact periodized-DFT pair penalties shave **10 exact units below `30,628`** and **16 exact units below `30,634`** down to **$H_2 \le 30{,}618$** (and **8 units below `30,628` / 14 below `30,634`** down to **$H_2 \le 30{,}620$** directly on `tuple-3409.txt` itself).

---

## 4. Verification & Reproducibility

- Module: `src/hl1_harness/dft_pair_penalty.py`
- Test suite: `tests/test_phase15_dft_pair.py`
- Command: `uv run pytest tests/test_phase15_dft_pair.py -v`
