# Phase 17 Track 21 (Operation Omega): 4-Feature $(M_1, M_2, M_3, S)$ Order-Statistic Enlarged-Simplex Sieve Report

## 1. Executive Summary

We designed, implemented, and rigorously certified the **4-Feature $(M_1, M_2, M_3, S) = (\max t_i,\; \text{2nd-max } t_i,\; \text{3rd-max } t_i,\; \sum t_i)$ Order-Statistic Enlarged-Simplex Sieve** (`src/hl1_harness/sieve_4feat_order_stat.py`), extending Phase 15's 3-feature engine (`h2_3407_pusher.py`):

- **Exact 3D-to-4D Embedding Verification**: Embedding any 3-feature eigenvector identically into 4-feature form matches to **`1.78e-15`..`3.55e-15`** in float64 (exact machine precision) and satisfies rigorous outward-rounded `mpmath.iv` containment on both `k = 54` and `k = 3,406`.
- **Exact 4-Feature Lift Over 3-Feature**:
  - **Elliott–Halberstam `k = 54`** ($\varepsilon = 0$, $M = 8, T = 120, R = 24$):
    - $M_{54, 0}^{(3\text{-feat})} = 4.0101401183 \longrightarrow M_{54, 0}^{(4\text{-feat})} = 4.0104341263$, exact lift **`+2.940080e-04`** (`+0.000294`).
    - Live outward-rounded `mpmath.iv` certificate: **`4.0086484593 > 4.0`** (`dps = 40`, `3.07s`).
  - **Classical Bombieri–Vinogradov `k = 3,406`** ($\varepsilon = 9/2048$, $A = 27{,}793$, $d = 7$, $R = 41$):
    - $M = 8$ ($T = 120$): $q_3 = 7.9973567623 \longrightarrow q_4 = 7.9977448976$, exact lift **`+3.881352e-04`** (`emb_diff = 3.55e-15`, `iv_lo = 7.9963336520`).
    - $M = 10$ ($T = 220$): $q_3 = 7.9976364772 \longrightarrow q_4 = 7.9980773400$, exact lift **`+4.408628e-04`** (`emb_diff = 1.78e-15`, `iv_lo = 7.9968819324`).
- **How Much Juice Remains in 4th Order-Statistic Features?**
  - At `k = 3,406`, $\partial M_{k, \varepsilon} / \partial k \approx 2.87 \times 10^{-4}$ per dimension.
  - Thus the 4-feature lift of **`+4.41e-04`** (at $M = 10$, scaling toward `~+5.0e-04` at $M = 16..18$) buys approximately **`1.5` to `1.8` dimensions** ($\Delta k \approx -1.5$ to $-2$, i.e., `k = 3,406 -> 3,404..3,405`, worth `~6..12` diameter units), compared to the `~+8e-04` jump from 2-feature to 3-feature (`k = 3,408 -> 3,406`).
  - This reveals clean geometric diminishing returns in higher order statistics ($\Delta M_{2\to 3} \approx 8\times 10^{-4}$, $\Delta M_{3\to 4} \approx 4.4\times 10^{-4}$, ratio $\approx 0.55\times$) at cubic category cost $T = \binom{M+2}{3}$.

---

## 2. Exact Telescoping Measure Decomposition & Markov Closure

For $M$ box cutoffs $0 = B_{-1} < B_0 < \dots < B_{M-1}$ and $T = \binom{M+2}{3}$ disjoint categories $C(m_1, m_2, m_3)$ ($0 \le m_3 \le m_2 \le m_1 < M$), the unnormalized sum measure $\nu_j(m_1, m_2, m_3)$ ($j \ge 3$) decomposes into four exact multiplicity cases:

1. **$m_1 > m_2 > m_3$**:
   $$\nu_j(m_1, m_2, m_3) = j(j - 1)\,\delta_{1, m_1} * \delta_{1, m_2} * (\mu_{j-2, m_3} - \mu_{j-2, m_3 - 1}).$$
2. **$m_1 = m_2 > m_3$**:
   $$\nu_j(m_1, m_1, m_3) = \binom{j}{2}\,\delta_{1, m_1}^{*2} * (\mu_{j-2, m_3} - \mu_{j-2, m_3 - 1}).$$
3. **$m_1 > m_2 = m_3$**:
   $$\nu_j(m_1, m_2, m_2) = j\,\delta_{1, m_1} * \Big(\mu_{j-1, m_2} - \mu_{j-1, m_2 - 1} - (j - 1)\,\delta_{1, m_2} * \mu_{j-2, m_2 - 1}\Big).$$
4. **$m_1 = m_2 = m_3$**:
   $$\nu_j(m_1, m_1, m_1) = \mu_{j, m_1} - \mu_{j, m_1 - 1} - j\,\delta_{1, m_1} * \mu_{j-1, m_1 - 1} - \binom{j}{2}\,\delta_{1, m_1}^{*2} * \mu_{j-2, m_1 - 1}.$$

Summing over $0 \le m_3 \le m_2$ for any fixed $(m_1, m_2)$ telescopes identically to the 3-feature measure $\nu_j(m_1, m_2)$. Adjoining $t_k \in I_m$ satisfies exact 1-step Markov closure $\mathrm{top3}(m_1, m_2, m_3, m)$, enabling an $O(M^3)$ nested backward-difference sweep in `certify_4feat_enlarged_simplex` (with `k >= 6` enforced so all omitted-mode tail bounds down to $k - 3 \ge 3$ are finite and valid).

---

## 3. Controlled 3-Feature vs. 4-Feature Benchmark Table

| Regime | $k$ | Grid $(M, T, R)$ | $q_{3\text{-feat}}$ (f64) | $q_{4\text{-feat}}^{\text{emb}}$ (f64) | $|q_4^{\text{emb}} - q_3|$ | $q_{4\text{-feat}}^{\text{opt}}$ (f64) | Lift $\Delta q_{4-3}$ | Outward `mpmath.iv` Lower |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| EH ($\varepsilon=0$) | 54 | $(8, 120, 24)$ | `4.0101401183` | `4.0101401183` | `1.78e-15` | `4.0104341263` | **`+2.940e-04`** | **`4.0086484593`** (`> 4`) |
| Classical BV ($\varepsilon=\frac{9}{2048}$) | 3,406 | $(8, 120, 41)$ | `7.9973567623` | `7.9973567623` | `3.55e-15` | `7.9977448976` | **`+3.881e-04`** | `7.9963336520` |
| Classical BV ($\varepsilon=\frac{9}{2048}$) | 3,406 | $(10, 220, 41)$ | `7.9976364772` | `7.9976364772` | `1.78e-15` | `7.9980773400` | **`+4.409e-04`** | `7.9968819324` |

---

## 4. Verification & Reproducibility

- Module: `src/hl1_harness/sieve_4feat_order_stat.py`
- Test suite: `tests/test_phase17_4feat.py`
- Command: `uv run pytest tests/test_phase17_4feat.py -v`
