# Phase 16 Track 4: Classical-BV 3-Feature $(M_1, M_2, S)$ Multi-Prime Gap Ladder ($H_4 \dots H_7$)

## Overview

This report certifies the entire unconditional **classical Bombieri–Vinogradov** ($\theta < 1/2$, Polymath8b Theorem 26(i), $M_{k,\varepsilon}(F) > 4(m - 1)$) multi-prime gap ladder from $H_4$ through **first-ever $H_7$ ($m = 8$, $M_{k,\varepsilon} > 28$)** using our **3-feature $(M_1, M_2, S)$ order-statistic enlarged-simplex certifier** upgraded with high-order self-certified Gauss–Legendre quadrature (`gl_order = 12..16`) in [`src/hl1_harness/h7_3feat_ladder.py`](../../src/hl1_harness/h7_3feat_ladder.py).

### Key Achievements

1. **First-ever classical-BV $H_7$ ($m = 8$, $M_{k,\varepsilon} > 28$) certificate** at $k = 1{,}868{,}000{,}000{,}000$: **Rosser–Schoenfeld (1962) $H_7 \le 59{,}865{,}027{,}178{,}215$ ($< 60\text{T}$)** and **unconditional Dusart (2010) $H_7 \le 57{,}566{,}468{,}271{,}806$**.
2. **$H_6$ ($m = 7$, $M_{k,\varepsilon} > 24$) smashed below 900 billion ($< 900\text{B}$)** at $k = 33{,}735{,}000{,}000$ ($-465\text{M}$ vs Phase 15): **unconditional Dusart (2010) $H_6 \le 899{,}875{,}746{,}098$** ($-12.89\text{B}$ vs Phase 15's $912.76\text{B}$; RS 1962 $\le 941{,}384{,}388{,}724$).
3. **Tightened $H_5$ ($m = 6$, $M_{k,\varepsilon} > 20$)** at $k = 611{,}000{,}000$ ($-1.5\text{M}$ vs Phase 15, $-9.0\text{M}$ vs Phase 12): **unconditional Dusart (2010) $H_5 \le 13{,}756{,}865{,}914$** ($-35.3\text{M}$ vs Phase 15, $-975.4\text{M}$ vs Phase 12; RS 1962 $\le 14{,}509{,}112{,}831$).
4. **Tightened $H_4$ ($m = 5$, $M_{k,\varepsilon} > 16$)** at $k = 11{,}015{,}000$ ($-15\text{k}$ vs Phase 15, $-135\text{k}$ vs Phase 12): **unconditional Dusart (2010) $H_4 \le 201{,}826{,}492$** ($-290.6\text{k}$ vs Phase 15, $-16.37\text{M}$ vs Phase 12; RS 1962 $\le 215{,}416{,}557$).

---

## Headline Certified Ladder (100% Classical Bombieri–Vinogradov, $\theta < 1/2$)

| Gap | $m$ | Threshold | Phase 15 $k$ | Phase 15 $H_{m-1} \le$ (Dusart) | **Phase 16 3-Feat $k$** | **Certified $M_{k,\varepsilon}$ Lower Bound** | **Phase 16 $H_{m-1} \le$ (RS 1962)** | **Phase 16 $H_{m-1} \le$ (Dusart 2010)** | **Cert Time** |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **$H_4$** | 5 | $> 16$ | `11,030,000` | `202,117,076` | **`11,015,000`** | **`16.000252`** | `215,416,557` | **`201,826,492`** | `3.17s` |
| **$H_5$** | 6 | $> 20$ | `612,500,000` | `13,792,200,895` | **`611,000,000`** | **`20.000590`** | `14,509,112,831` | **`13,756,865,914`** | `6.59s` |
| **$H_6$** | 7 | $> 24$ | `34,200,000,000` | `912,763,750,397` | **`33,735,000,000`** | **`24.000288`** | `941,384,388,724` | **`899,875,746,098`** | `9.69s` |
| **$H_7$** | 8 | $> 28$ | — *(first-ever)* | — *(first-ever)* | **`1,868,000,000,000`** | **`28.000341`** | `59,865,027,178,215` | **`57,566,468,271,806`** | `8.11s` |

Total live outward-rounded `mpmath.iv` certification time across all 4 rungs: **`27.56s`**.

---

## Technical Breakthrough: High-Order Self-Certified Gauss–Legendre Quadrature

At $k \sim 10^{11}$–$10^{12}$, the default 12-point Gauss–Legendre Cauchy-stadium remainder $C_{12} / 2.5^{24} \approx 2.6 \times 10^{-17}$ per panel is amplified by a factor of $k$ when raising $\phi_b(z)$ to the $(k - 1)$-th power, inflating per-mode interval widths to $\sim 2 \times 10^{-4}$ at $H_7$ and creating a $\sim 0.57$ certification gap.

Upgrading `certify_3feat_high_gl` to use self-certified Gauss–Legendre order `gl_order = 15..16` (with interval Newton root certification in `mpmath.iv`) shrinks $C_q / 2.5^{2q}$ by **$> 6$ orders of magnitude**, collapsing the $H_7$ certification gap from $0.57$ down to $< 0.01$ and cutting the $H_6$ gap to $0.0028$ — unlocking both **$H_6 < 900\text{B}$** and **first-ever $H_7$** in a single unified 3-feature $(M_1, M_2, S)$ architecture.

### Exact Certified Witness Parameters

| Parameter | **$H_4$** | **$H_5$** | **$H_6$** | **$H_7$** |
| :--- | ---: | ---: | ---: | ---: |
| Multiplicity $m$ | `5` | `6` | `7` | `8` |
| Tuple size $k$ | `11,015,000` | `611,000,000` | `33,735,000,000` | `1,868,000,000,000` |
| Pole scale $A$ | `177,176,830` | `12,262,013,983` | `811,254,803,276` | `52,359,745,491,287` |
| Offset $d$ / Enlargement $\varepsilon$ | `0` / `1/4096` | `0` / `1/4096` | `0` / `1/4096` | `0` / `1/4096` |
| Period $L$ / FFT size $N$ | `4` / `16,384` | `3` / `12,288` | `3` / `12,288` | `3` / `12,288` |
| Fourier modes / Tilt | `448` / `10` | `384` / `14` | `464` / `14` | `448` / `14` |
| Boxes $M$ / Pairs $P$ / Radii | `9` / `45` / `46` | `9` / `45` / `46` | `8` / `36` / `46` | `7` / `28` / `46` |
| Self-certified GL order / `dps` | `12` / `25` | `14` / `25` | `15` / `25` | `16` / `25` |
| **Rigorous `mpmath.iv` lower bound** | **`16.000252`** | **`20.000590`** | **`24.000288`** | **`28.000341`** |
| Rigorous `mpmath.iv` upper bound | `16.000252` | `20.000590` | `24.000288` | `28.000341` |

### Structural Note on $H_4 < 200\text{M}$ and $H_5 < 13.5\text{B}$

For any $k$, the exact consecutive prime window $\{p > k\}$ has diameter $\approx k(\ln k + \ln\ln k - 1)$, and Dusart (2010, Theorem 6.9 & Proposition 6.6) lies within $< 0.08\%$ of the exact prime window. Reaching $H_4 < 200\text{M}$ requires $k \lesssim 10{,}920{,}000$ (needing $\Delta M \approx +0.009$ above the 3-feature $(M_1, M_2, S)$ plateau), and $H_5 < 13.5\text{B}$ requires $k \lesssim 600{,}000{,}000$ (needing $\Delta M \approx +0.018$). Breaking those thresholds unconditionally under classical BV will require 4-feature order statistics or non-separable pair-penalty trial functions.

---

## Asymptotic Scaling Projections for $H_8$ – $H_{10}$ *(Non-Certified)*

> [!NOTE]
> The rows below are **non-certified asymptotic projections** extrapolating the certified $H_6 \to H_7$ ratio $k_7 / k_6 \approx 55.37$. Only $H_4, H_5, H_6, H_7$ above are rigorously certified.

| Gap | $m$ | Threshold | Projected $k$ | Projected $H_{m-1}$ (Dusart 2010) | $\log_{10} H_{m-1}$ | Status |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| $H_{8}$ | 9 | $> 32$ | `1.034e+14` | `3.615e+15` | `15.56` | *Asymptotic projection* |
| $H_{9}$ | 10 | $> 36$ | `5.728e+15` | `2.237e+17` | `17.35` | *Asymptotic projection* |
| $H_{10}$ | 11 | $> 40$ | `3.172e+17` | `1.369e+19` | `19.14` | *Asymptotic projection* |

---

## Verification

```bash
uv run pytest tests/test_phase16_h7_ladder.py -v
```
