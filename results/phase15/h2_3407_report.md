# Phase 15 Track A1: Pushing Classical Bombieri–Vinogradov $H_2$ Below $30{,}628$ via a 3-Feature $(\max t_i,\, \text{2nd-max } t_i,\, \sum t_i)$ Enlarged-Simplex Certifier

## Executive Summary

Under **100% classical Bombieri–Vinogradov** ($\theta < 1/2$, Polymath8b Theorem 26(i), requiring $M_{k,\varepsilon} > 8$ with $0 \le \varepsilon < 1$), we break the Phase 13 record $H_2 \le 30{,}628$ ($k = 3{,}408$) and the $30{,}634$ ($k = 3{,}409$) benchmark **twice** — first at $k = 3{,}407$ (**$H_2 \le 30{,}612$**, $-16$ vs. Phase 13) and further at **$k = 3{,}406$ ($H_2 \le 30{,}606$, $-22$ vs. Phase 13 and $-28$ vs. $30{,}634$)** — by generalizing the 2D $(\max t_i, \sum t_i)$ enlarged-simplex trial function of `src/hl1_harness/arb_enlarged_simplex.py` to an exact **3-feature $(\max t_i,\, \text{2nd-max } t_i,\, \sum t_i)$** trial function with **live 100% outward-rounded `mpmath.iv` + Rump/Higham libm-free ball arithmetic** certification (`dps = 40`).

| Regime / Record | $k$ | Admissible Diameter ($H_2 \le$) | $\Delta$ vs. Phase 13 ($30{,}628$) | $\Delta$ vs. Baseline ($30{,}634$) | Trial Family | Live `mpmath.iv` Lower Bound ($M_{k,\varepsilon} > 8$) | Cert Time |
|---|---:|---:|---:|---:|---|---:|---:|
| Baseline (`classical-bv-30634`) | $3{,}409$ | $30{,}634$ | $+6$ | $0$ | 2D $(\max, \sum)$ | $8.000181\ldots$ | — |
| Phase 13 KAIOKEN (`h2_kaioken_pusher.py`) | $3{,}408$ | $30{,}628$ | $0$ | $-6$ | 2D $(\max, \sum)$ | $8.00000874643128235$ | — |
| **Phase 15 Track A1 ($k = 3{,}407$)** | **$3{,}407$** | **$30{,}612$** | **$-16$** | **$-22$** | **3-Feature $(M_1, M_2, S)$** | **`8.00021685869718802`** | **8.8 s** |
| **Phase 15 Track A1 ($k = 3{,}406$)** | **$3{,}406$** | **$30{,}606$** | **$-22$** | **$-28$** | **3-Feature $(M_1, M_2, S)$** | **`8.00022733706881972`** | **9.6 s** |

Both admissible tuples are deterministically verified contiguous subtuples of `results/classical-bv-30634/tuple-3409.txt` (zero blocking primes across all primes $p \le k$, verified independently by both `verify_tuple_diameter_exact` and `verify_admissible_large_k`):
- $k = 3{,}407$: slice `[2:3409]`, normalized diameter **$30{,}612$** (removing $\{0, 4\}$ drops the diameter by $22$ from $30{,}634$).
- $k = 3{,}406$: slice `[2:3408]`, normalized diameter **$30{,}606$** (removing $\{0, 4\}$ and the final element drops the diameter by $28$ from $30{,}634$).

---

## 1. Mathematical Formulation of the 3-Feature $(M_1, M_2, S)$ Trial Function

Let $g(t) = \frac{1}{1 + At} + \frac{d}{A}$ on $[0, B_{M-1}]$ with exact rational grid-aligned box cutoffs $0 < B_0 < B_1 < \dots < B_{M-1}$ and radial cutoffs $0 < R_0 < \dots < R_{N_R - 1} \le 1 + \varepsilon$. Put $C_b = \int_0^b g(t)^2\,dt$, $C = C_{B_{M-1}}$, $r_m = C_{B_m}/C$, and $\Delta r_m = (C_{B_m} - C_{B_{m-1}})/C$.

Let $M_1 = \max_{1 \le i \le k} t_i$, $M_2 = \text{2nd-max}_{1 \le i \le k} t_i$, and $S = \sum_{i=1}^k t_i$. Partition $(M_1, M_2)$ into $P = \frac{M(M+1)}{2}$ disjoint order-statistic categories $C(m_1, m_2)$ ($0 \le m_2 \le m_1 < M$, with $B_{-1} = 0$):
- **Off-diagonal ($m_2 < m_1$)**: $M_1 \in (B_{m_1 - 1}, B_{m_1}]$ and $M_2 \in (B_{m_2 - 1}, B_{m_2}]$ (exactly one coordinate in $(B_{m_1-1}, B_{m_1}]$, at least one in $(B_{m_2-1}, B_{m_2}]$, all others $\le B_{m_2}$).
- **Diagonal ($m_2 = m_1$)**: $B_{m_1 - 1} < M_2 \le M_1 \le B_{m_1}$ (at least two coordinates in $(B_{m_1-1}, B_{m_1}]$, none $> B_{m_1}$).

### 1.1 Exact Sum Measures $\nu_j(m_1, m_2)$
For $j \ge 3$ i.i.d. coordinates with density $g^2 \mathbf{1}_{[0, B_{M-1}]} / C$, let $\mu_{j, m}$ be the unnormalized law of $X_1 + \dots + X_j$ restricted to $\{\max_{i \le j} X_i \le B_m\}$ (transform $(r_m \phi_m(z))^j$), and let $\delta_{1, m} = \mu_{1, m} - \mu_{1, m-1}$ (transform $r_m \phi_m(z) - r_{m-1}\phi_{m-1}(z)$). Then the unnormalized measure $\nu_j(m_1, m_2)$ of $X_1 + \dots + X_j$ restricted to $C(m_1, m_2)$ is a nonnegative measure satisfying:
$$
\nu_j(m_1, m_2) =
\begin{cases}
j \cdot \delta_{1, m_1} * (\mu_{j-1, m_2} - \mu_{j-1, m_2 - 1}), & m_2 < m_1, \\[4pt]
\mu_{j, 0}, & m_2 = m_1 = 0, \\[4pt]
(\mu_{j, m_1} - \mu_{j, m_1 - 1}) - j \cdot \delta_{1, m_1} * \mu_{j-1, m_1 - 1}, & m_2 = m_1 > 0.
\end{cases}
$$
Summing over $0 \le m_2 \le m_1$ telescopes identically to $\mu_{j, m_1} - \mu_{j, m_1 - 1}$ (the 2D category measure).

### 1.2 Exact Markov Closure of the Inner Coordinate Integral
Fix $(t_1, \dots, t_{k-1}) \in C(m_1', m_2')$ with sum $s \le 1 - \varepsilon$, and append $t_k = t \in [0, B_{M-1}]$. Crucially, the resulting category $(m_1, m_2)$ of all $k$ coordinates depends **only** on the discrete pair $(m_1', m_2')$ and which bin contains $t$, independent of the continuous values of $(M_1', M_2')$:
- If $m_2' = m_1'$: $t \in [0, B_{m_1'}] \mapsto (m_1', m_1')$; $t \in (B_{m-1}, B_m]$ ($m > m_1'$) $\mapsto (m, m_1')$.
- If $m_2' < m_1'$: $t \in [0, B_{m_2'}] \mapsto (m_1', m_2')$; $t \in (B_{m-1}, B_m]$ ($m_2' < m < m_1'$) $\mapsto (m_1', m)$; $t \in (B_{m_1'-1}, B_{m_1'}] \mapsto (m_1', m_1')$; $t \in (B_{m-1}, B_m]$ ($m > m_1'$) $\mapsto (m, m_1')$.

Therefore, taking mixed backward differences along $(m, a)$ expresses the inner coordinate integral $V_{(m_1', m_2')}(s)$ as an exact integer linear combination of the same 1D primitives $U(\min(B_m, (R_a - s)_+))$ ($U(x) = \log(1 + Ax) + dx$) used in `arb_enlarged_simplex.py`. Moreover, for fixed $m_1'$ as $m_2'$ descends from $m_1'$ to $0$, only row $m_2'$ updates at each step, reducing the inner accumulation from $O(P M N_R \cdot \text{inner})$ to $O(P N_R \cdot \text{inner})$.

### 1.3 Rigorous Outward-Rounded Tail, Lipschitz, and Wraparound Bounds
Since $|\widehat{\delta_{1, m_1}}(i\omega)| \le \Delta r_{m_1}$ for all $\omega \in \mathbb{R}$, the omitted-mode cell-mass truncation error and Lipschitz density slope bound for every $\nu_j(m_1, m_2)$ follow directly from the triangle inequality and `_iv_tails` in `arb_enlarged_simplex.py`. Every box difference ($d_1$, $\Delta p_{k-2}$, $\Delta p_{k-1}$, and the $M$ diagonal spectra) is evaluated in `dps = 40` `mpmath.iv` before conversion to Rump/Higham IEEE-754 float64 balls for the batched libm-free DFT, preventing catastrophic cancellation. Because $\nu_{k-1}(m_1', m_2') \le \mu_{k-1, m_1'}$ as positive measures, the Markov wraparound penalty is rigorously bounded by $(r_{m_1'} \phi_{m_1'}(\text{tilt}))^{k-1} e^{-\text{tilt} \cdot L} \cdot \text{cap}_{(m_1', m_2')}^2$.

---

## 2. 2D vs. 3-Feature Ablation & Certified Witness Parameters

On an identical coarse grid ($k = 3{,}407$, $d = 7$, $A = 27{,}801$, $\varepsilon = 9/2048$, $12$ boxes, $48$ radii, `snap_den = 2048`), upgrading from 2D $(\max t_i, \sum t_i)$ to 3-feature $(M_1, M_2, S)$ yields:
- 2D $(\max, \sum)$: $q = 7.9991321$
- 3-Feature $(M_1, M_2, S)$: $q = 8.0002754$ (**$+0.0011433$ gain**, worth $\approx 4$ full dimensions of $k$)
- Exact 2D-into-3D embedding sanity check: $|q_{\text{emb}} - q_{\text{2D}}| = 4.441 \times 10^{-15}$ (machine epsilon).

### Certified Witness Specifications (`src/hl1_harness/h2_3407_pusher.py`)

| Parameter | `H2_BV_30612_K3407_SPEC` | `H2_BV_30606_K3406_SPEC` |
|---|---|---|
| $k$ | $3{,}407$ | $3{,}406$ |
| $A$ | $27{,}801$ ($\approx 8.16 k$) | $27{,}793$ ($\approx 8.16 k$) |
| Offset $d$ | $7$ | $7$ |
| Enlargement $\varepsilon$ | $9/2048$ | $9/2048$ |
| Boxes $M$ / Pairs $P$ | $16$ / $136$ ($[0.03, 0.52]$) | $18$ / $171$ ($[0.03, 0.52]$) |
| Radii $N_R$ | $83$ ($[0.62, 1 + \varepsilon]$) | $99$ ($[0.62, 1 + \varepsilon]$) |
| Period $L$ / `fft_size` ($h = 1/16384$) | $10$ / $163{,}840$ | $10$ / $163{,}840$ |
| Modes / Tilt / `dps` | $768$ / $6$ / $40$ | $768$ / $6$ / $40$ |
| Subtuple of `tuple-3409.txt` | `[2:3409]` (diam **$30{,}612$**) | `[2:3408]` (diam **$30{,}606$**) |
| Certified $M_{k,\varepsilon}$ (`mpmath.iv`) | **`>= 8.00021685869718802`** | **`>= 8.00022733706881972`** |
| Implied $\theta_{\min} = 4 / M_{\text{lo}}$ | $0.4999864 < 1/2$ | $0.4999858 < 1/2$ |
| Allowed $\theta_{\max} = 1/(1+\varepsilon)$ | $0.9956247 > 1/2$ | $0.9956247 > 1/2$ |

---

## 3. Reproducibility & Verification

Run the full live outward-rounded `mpmath.iv` + deterministic admissibility test suite:

```bash
uv run pytest tests/test_phase15_h2_3407.py -v
```

All 5 tests pass live in under 20 seconds, including both full `dps = 40`, `h = 1/16384`, `modes = 768` outward-rounded `mpmath.iv` certifications (`k = 3,406` and `k = 3,407`), deterministic admissibility checks (0 blocking primes), live 2D-to-3D embedding equivalence against `arb_enlarged_simplex.certify_enlarged_simplex`, and adversarial witness tamper-rejection checks.
