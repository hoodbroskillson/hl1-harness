# Phase 16 Track 3: 3-Feature $(M_1, M_2, S)$ Classical-BV $H_3$ Pusher Report

## Executive Summary

Porting `h2_3407_pusher.py`'s **3-feature $(M_1 = \max t_i,\; M_2 = \text{2nd-max } t_i,\; S = \sum t_i)$** order-statistic enlarged-simplex certifier to $H_3$ ($m = 4$, threshold $M_{k,\varepsilon} > 12$) breaks the 2D classical Bombieri--Vinogradov ($\theta < 1/2$) floor ($k \approx 196,350$) and tightens our unconditional bound on gaps between four consecutive primes to:

$$H_3 = \liminf_{n \to \infty} (p_{n+3} - p_n) \le 2,618,282$$

- **Certified tuple size**: $k = 196,150$ (`-350` vs. Phase 15 2D's `196,500`; `-2,350` vs. Phase 12/13's `198,500`; strictly below the 2D floor `k ~ 196,350`)
- **Rigorous `mpmath.iv` 3-feature sieve bound**: $M_{196,150,\, 1/1024} \ge 12.000101 > 12$ (`backend=iv_3feat`, `dps=35`, `16` boxes / `136` order-statistic pairs / `80` radii, `6.29s`)
- **2D vs. 3-Feature separation at $k = 196,150$**: 2D enlarged simplex attains only `11.998916 < 12.0` (cannot certify), whereas 3-feature $(M_1, M_2, S)$ certifies **`12.000101 > 12.0`** (**`+0.001185`** genuine certified lift)
- **Sutherland diameter (pre-tabu)**: `2,618,372` (`W = 2,620,000`, `x_min = -1,185,000`, `cutoff = 11,500`)
- **Tabu-polished verified diameter**: **`2,618,282`** (shaved `-90` via `8` exact-bincount residue swaps, `+8` net survivors)
- **Deterministic admissibility audit**: `admissible = True`, `blocking_primes = []`, all `17,669` primes $p \le 196,150$ verified to omit at least one residue class
- **Improvement vs. Phase 15 2D (`2,623,238`)**: `-4,956` (**`-0.19%`**)
- **Improvement vs. Phase 13 Sutherland (`2,652,034`)**: `-33,752` (**`-1.27%`**)
- **Improvement vs. Phase 12 prime window (`2,794,858`)**: `-176,576` (**`-6.32%`**)
- **Improvement vs. Phase 9 Layer-Cake (`14,471,560`)**: **`5.53x`** (`-81.91%`)
- **Improvement vs. Polymath8b (`24,797,814`)**: `-22,179,532` (**`9.47x`**, **`-89.44%`**)
- **Runtime**: 3-feature sieve `6.29s` + sweep `5.49s` + tabu `2.54s` + verify `0.06s` = `19.74s` total

---

## Unconditional Classical-BV $H_3$ Progression

| Source / Method | Tuple Size $k$ | Sieve Lower Bound $M_{k,\varepsilon}$ | Admissible Tuple Method | Verified $H_3 \le$ | vs. Phase 15 | vs. Polymath8b |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Polymath8b (2014) | `1,649,821` | `> 12` | Prime window / sieve | `24,797,814` | — | — |
| Phase 9 Layer-Cake (`mpmath.iv`) | `921,594` | `> 12` | Prime window `[921,733..15,393,293]` | `14,471,560` | — | `-41.64%` (`1.71x`) |
| Phase 12 2D Enlarged-Simplex | `198,500` | `12.000992` | Raw prime window `[198,589..2,993,447]` | `2,794,858` | — | `-88.73%` (`8.87x`) |
| Phase 13 Asymmetric Sutherland | `198,500` | `12.000992` | Bit-packed Sutherland (`c=15,000`) | `2,652,034` | — | `-89.31%` (`9.35x`) |
| Phase 15 2D Optimized + Tabu | `196,500` | `12.000226` | Asymmetric Sutherland + exact-bincount tabu | `2,623,238` | — | `-89.42%` (`9.45x`) |
| **Phase 16 3-Feature $(M_1, M_2, S)$ + Tabu** | **`196,150`** | **`12.000101`** | **Asymmetric Sutherland + exact-bincount tabu** | **`2,618,282`** | **`-0.19%`** | **`-89.44%` (`9.47x`)** |

---

## 3-Feature $(M_1, M_2, S)$ Frontier & Honest Barrier Note

Adding the second-largest coordinate $M_2$ lifts $M_{k, 1/1024}$ by `~+0.0013` over 2D at $k \approx 196,000$, pushing the rigorously certified threshold from $k = 196,500$ (2D) down to **$k = 196,150$** (3-feature, with $k = 196,100$ at $11.999848$ and $k = 196,000$ at $11.999454$). This proves the 3-feature $(M_1, M_2, S)$ floor lies near **$k \approx 196,100$** (`H_3 ~ 2.617M`). Reaching $H_3 < 2,500,000$ (`k <= 187,300`, where 3-feature gives `< 11.97`) still requires either higher-order symmetric features beyond $(M_1, M_2, S)$ or prime distribution beyond classical Bombieri--Vinogradov ($\theta > 1/2$).

---

## Sutherland Sweep & Exact-Bincount Tabu Results (`k = 196,150`)

| Config | Width $W$ | $x_{\min}$ | Cutoff $c$ | Survivors | Sutherland Diameter | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `symmetric_centered` | `2,621,000` | `-1,310,500` | `11,500` | `196,182` | `2,620,530` | `2.77` |
| `asymmetric_shift_125k` | `2,620,000` | `-1,185,000` | `11,500` | `196,262` | `2,618,372` | `2.72` |

- **Tabu polish**: 2-pass exact-bincount residue-swap scan over `p in [10,000, 35,000]` accepted `8` swaps (`+8` net survivors inside `[0, 2,618,372]`), tightening `2,618,372` -> **`2,618,282`** (`-90`) in `2.54s`.
- **Winning tuple first 10 elements**: `[0, 2, 12, 32, 50, 56, 66, 68, 78, 80]`
- **Winning tuple last 10 elements**: `[2618208, 2618220, 2618228, 2618238, 2618250, 2618256, 2618262, 2618276, 2618280, 2618282]`

## Reproduction

```bash
uv run python -m hl1_harness.h3_3feat_pusher
uv run pytest tests/test_phase16_h3_3feat.py -v
```
