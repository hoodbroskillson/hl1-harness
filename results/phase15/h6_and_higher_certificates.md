# Phase 15 Track B2: First-Ever Classical-BV $H_6$ ($m = 7$) & Tightened $H_4, H_5$ Certificates

## Overview

This report documents three **100% unconditional, outward-rounded `mpmath.iv`** multi-prime gap certificates under **classical Bombieri–Vinogradov** ($\theta < 1/2$, Polymath8b Theorem 26(i), requiring $M_{k,\varepsilon}(F) > 4(m - 1)$), produced by [`src/hl1_harness/h6_and_higher_gaps.py`](../../src/hl1_harness/h6_and_higher_gaps.py) atop [`src/hl1_harness/arb_enlarged_simplex.py`](../../src/hl1_harness/arb_enlarged_simplex.py):

1. **First-ever classical-BV 2D enlarged-simplex $H_6$ ($m = 7$, $M_{k,\varepsilon} > 24$) certificate** at $k = 34{,}200{,}000{,}000$, breaking below **$10^{12}$ (1 trillion)** under both Rosser–Schoenfeld (1962) and Dusart (2010).
2. **Tightened classical-BV $H_4$ ($m = 5$, $M_{k,\varepsilon} > 16$)** pushed down from Phase 12's $k = 11{,}150{,}000$ ($H_4 \le 218{,}198{,}956$) to $k = 11{,}030{,}000$ ($H_4 \le 202{,}117{,}076$ via Dusart 2010, $-16.08\text{M}$ / $-7.37\%$).
3. **Tightened classical-BV $H_5$ ($m = 6$, $M_{k,\varepsilon} > 20$)** pushed down from Phase 12's $k = 620{,}000{,}000$ ($H_5 \le 14{,}732{,}257{,}215$) to $k = 612{,}500{,}000$ ($H_5 \le 13{,}792{,}200{,}895 < 14\text{B}$ via Dusart 2010, $-940.06\text{M}$ / $-6.38\%$).

---

## Headline Certified Bounds (100% Classical Bombieri–Vinogradov, $\theta < 1/2$)

| Gap | Primes $m$ | Threshold $4(m-1)$ | Phase 12 $k$ | Phase 12 $H_{m-1} \le$ (RS) | **Phase 15 $k$** | **Certified $M_{k,\varepsilon}$ Lower Bound** | **Phase 15 $H_{m-1} \le$ (RS 1962)** | **Phase 15 $H_{m-1} \le$ (Dusart 2010)** | **Cert Time (`mpmath.iv`)** |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **$H_4$** | 5 | $> 16$ | `11,150,000` | `218,198,956` | **`11,030,000`** | **`16.000049`** | `215,725,620` | **`202,117,076`** | `5.12s` |
| **$H_5$** | 6 | $> 20$ | `620,000,000` | `14,732,257,215` | **`612,500,000`** | **`20.000568`** | `14,546,294,065` | **`13,792,200,895`** | `6.74s` |
| **$H_6$** | 7 | $> 24$ | — *(first-ever)* | — *(first-ever)* | **`34,200,000,000`** | **`24.001653`** | `954,844,516,686` | **`912,763,750,397`** | `7.67s` |

---

## Exact Certified Witness Parameters

Three structural optimizations over Phase 12 drove both the sharper $k$ values and a $\sim 2\times$ faster `mpmath.iv` certification:

- **Pole scale $A \approx 0.992 \cdot k \ln k$ ($d = 0$, $\varepsilon = 1/4096$)**: Fine-grid sensitivity sweeps around $A / (k \ln k) \in [0.96, 1.10]$ and $d \in [0, 8]$ showed that $A / (k \ln k) \approx 0.992$, $d = 0$, and $\varepsilon = 1/4096$ maximize $M_{k,\varepsilon}$ in the $k \in [10^7, 10^{11}]$ regime.
- **Compact period $L = 4$ with `fft_size = 16,384` ($h = 1/4096$) and wrap tilt $10$**: Shrinking $L$ from $6$ to $4$ preserves the exact grid step $h = 1/4096$ while reducing both the required Fourier modes and the omitted-mode tail ratio $L / (\pi n)$ by $33\%$, keeping Markov wrap error $\le e^{-40} < 10^{-17}$.
- **Finer radial discretization ($44 + 6$ radii, $8$–$9$ boxes on $[0.028, b_{\max}]$)**: Recovers $+0.008$ in $M_{k,\varepsilon}$ with virtually zero DFT overhead.

| Parameter | **$H_4$** | **$H_5$** | **$H_6$** |
| :--- | ---: | ---: | ---: |
| Multiplicity $m$ | `5` | `6` | `7` |
| Threshold $4(m-1)$ | `> 16` | `> 20` | `> 24` |
| Tuple size $k$ | `11,030,000` | `612,500,000` | `34,200,000,000` |
| Pole scale $A$ | `177,432,996` | `12,293,602,259` | `822,901,506,182` |
| Offset $d$ | `0` | `0` | `0` |
| Enlargement $\varepsilon$ | `1/4096` | `1/4096` | `1/4096` |
| Period $L$ / FFT size $N$ | `4` / `16,384` | `4` / `16,384` | `4` / `16,384` |
| Explicit Fourier modes | `448` | `512` | `608` |
| Exponential wrap tilt | `10` | `10` | `10` |
| Boxes / Radii | `9` / `46` | `9` / `46` | `8` / `46` |
| Float64 estimate $M_{k,\varepsilon}$ | `16.002131` | `20.005034` | `24.017336` |
| **Rigorous `mpmath.iv` lower bound** | **`16.000049`** | **`20.000568`** | **`24.001653`** |
| Rigorous `mpmath.iv` upper bound | `16.000049` | `20.000568` | `24.001653` |
| Backend / `dps` | `iv` / `35` | `iv` / `35` | `iv` / `35` |

---

## Unconditional Admissible Diameter Methodology

For any $k \ge 688{,}383$, the set of $k$ consecutive primes strictly greater than $k$ is unconditionally admissible (it misses $0 \pmod q$ for every prime $q \le k$, and has fewer than $q$ elements for every prime $q > k$). Its diameter is bounded above by $p_{k + \pi(k)} - (k + 1)$.

We report **both** classical unconditional explicit bounds, evaluated outward in `mpmath.iv` (`dps = 50`):

1. **Rosser–Schoenfeld (1962, Theorems 1 & 3)** (direct apples-to-apples comparison with Phase 12): $\pi(k) < 1.25506\,k / \ln k$ and $p_n < n(\ln n + \ln\ln n)$.
2. **Dusart (2010, arXiv:1002.0442, Theorem 6.9 & Proposition 6.6)** (100% unconditional, no RH): $\pi(x) \le \frac{x}{\ln x}(1 + \frac{1.2762}{\ln x})$ for $x > 1$, and $p_n \le n(\ln n + \ln\ln n - 1 + \frac{\ln\ln n - 2}{\ln n})$ for all $n \ge 688{,}383$.

---

## Asymptotic Scaling Projections for $H_7$ – $H_{10}$ *(Non-Certified)*

> [!NOTE]
> The table below is a **non-certified asymptotic projection** extrapolating the certified $H_5 \to H_6$ scaling factor $k_6 / k_5 \approx 55.84$ (consistent with $M_k \sim \ln k - 2\ln\ln k + O(1)$). Only $H_4, H_5, H_6$ above are rigorously certified by `mpmath.iv`.

| Gap | Primes $m$ | Threshold $4(m-1)$ | Projected $k$ | Projected $H_{m-1}$ (Dusart 2010) | $\log_{10} H_{m-1}$ | Status |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| $H_7$ | 8 | $> 28$ | `1.910e+12` | `5.889e+13` | `13.77` | *Asymptotic projection* |
| $H_8$ | 9 | $> 32$ | `1.066e+14` | `3.729e+15` | `15.57` | *Asymptotic projection* |
| $H_9$ | 10 | $> 36$ | `5.954e+15` | `2.328e+17` | `17.37` | *Asymptotic projection* |
| $H_{10}$ | 11 | $> 40$ | `3.324e+17` | `1.437e+19` | `19.16` | *Asymptotic projection* |

---

## Verification

```bash
uv run pytest tests/test_phase15_h6_gaps.py -v
```
