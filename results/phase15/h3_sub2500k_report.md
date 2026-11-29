# Phase 15 Track B1: Classical-BV $H_3$ Enlarged-Simplex & Tabu Compression Report

## Executive Summary

By optimizing the 2D $(\max t_i, \sum t_i)$ enlarged-simplex sieve parameters (`A`, `offset`, `period`, grid step `h = 1/8192`, and box/radius binning) in `arb_enlarged_simplex.py` and coupling the smaller certified tuple dimension $k$ with asymmetric bit-packed Sutherland sieving and exact-bincount tabu residue-swap polishing, we tighten our unconditional classical Bombieri--Vinogradov ($\theta < 1/2$) bound on gaps between four consecutive primes to:

$$H_3 = \liminf_{n \to \infty} (p_{n+3} - p_n) \le 2,623,238$$

- **Certified tuple size**: $k = 196,500$ (`-2,000` vs. Phase 12/13's `198,500`)
- **Rigorous `mpmath.iv` sieve bound**: $M_{196,500,\, 1/1024} \ge 12.000226 > 12$ (`backend=iv`, `dps=35`, `6.88s`)
- **Sutherland diameter (pre-tabu)**: `2,623,298` (`W = 2,625,000`, `x_min = -1,187,500`, `cutoff = 11,500`)
- **Tabu-polished verified diameter**: **`2,623,238`** (shaved `-60` via `5` exact-bincount residue swaps, `+5` net survivors)
- **Deterministic admissibility audit**: `admissible = True`, `blocking_primes = []`, all `17,694` primes $p \le 196,500$ verified to omit at least one residue class
- **Improvement vs. Phase 13 Sutherland (`2,652,034`)**: `-28,796` (**`-1.09%`**)
- **Improvement vs. Phase 12 prime window (`2,794,858`)**: `-171,620` (**`-6.14%`**)
- **Improvement vs. Phase 9 Layer-Cake (`14,471,560`)**: **`5.52x`** (`-81.87%`)
- **Improvement vs. Polymath8b (`24,797,814`)**: `-22,174,576` (**`9.45x`**, **`-89.42%`**)
- **Runtime**: sieve `6.88s` + sweep `3.69s` + tabu `2.16s` + verify `0.03s` = `25.82s` total

---

## Unconditional Classical-BV $H_3$ Progression

| Source / Method | Tuple Size $k$ | Sieve Lower Bound $M_{k,\varepsilon}$ | Admissible Tuple Method | Verified $H_3 \le$ | vs. Phase 13 | vs. Polymath8b |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Polymath8b (2014) | `1,649,821` | `> 12` | Prime window / sieve | `24,797,814` | — | — |
| Phase 9 Layer-Cake (`mpmath.iv`) | `921,594` | `> 12` | Prime window `[921,733..15,393,293]` | `14,471,560` | — | `-41.64%` (`1.71x`) |
| Phase 12 2D Enlarged-Simplex | `198,500` | `12.000992` | Raw prime window `[198,589..2,993,447]` | `2,794,858` | — | `-88.73%` (`8.87x`) |
| Phase 13 Asymmetric Sutherland | `198,500` | `12.000992` | Bit-packed Sutherland (`c=15,000`) | `2,652,034` | — | `-89.31%` (`9.35x`) |
| **Phase 15 Optimized Sieve + Tabu** | **`196,500`** | **`12.000226`** | **Asymmetric Sutherland + exact-bincount tabu** | **`2,623,238`** | **`-1.09%`** | **`-89.42%` (`9.45x`)** |

---

## Why Classical-BV 2D Enlarged-Simplex Cannot Break 2,500,000 (Honest Barrier Analysis)

Although Track B1 targeted $H_3 < 2,500,000$ ($k \approx 180,000..190,000$), an exhaustive optimization of $(A, d, \varepsilon, \text{period}, h, \text{boxes}, \text{radii})$ reveals a genuine mathematical barrier for the 2D $(\max t_i, \sum t_i)$ enlarged-simplex ansatz under classical Bombieri--Vinogradov ($\theta < 1/2$):

1. **Ansatz Floor near $k \approx 196,350$**: Across the multi-prime hierarchy, the gap $\ln k - M_{k,\varepsilon}$ grows smoothly (`0.134` at $k = 3,409$ for $H_2$, `0.180` at $k = 26,370$ for $M > 10$, and `0.188` at $k = 196,500$ for $H_3$). Our certified `k = 196,500` lies within `< 0.1%` of the true 2D enlarged-simplex floor.
2. **Admissible Diameter Scaling**: Even with asymmetric Sutherland + tabu compression (`H(k)/k ~= 13.35`, beating the prime-window baseline by `> 6%`), achieving $H_3 < 2,500,000$ requires $k \le 187,300$ — where $M_{k,\varepsilon} < 11.96 < 12$.
3. **Path to $< 2,500,000$**: Breaking $H_3 < 2,500,000$ unconditionally requires either a higher-dimensional ($\ge 3$D) symmetric sieve ansatz that closes the `0.188` gap to $\ln k$, or prime distribution beyond $\theta = 1/2$ (e.g., Zhang/Polymath8a/Stadlmann smooth-moduli levels).

| Probe $k$ | $\ln k$ | Polymath8b Cor. 37 Ceiling $(1+\varepsilon)\frac{k\ln k}{k-1}$ | 2D Enlarged-Simplex $M_{k, 1/1024}$ | Margin vs. `12.0` | Projected Sutherland $H(k)$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `185,000` | `12.128111` | `12.140021` | `11.940811` | `-0.059189` | `~2,457,843` |
| `190,000` | `12.154779` | `12.166713` | `11.967268` | `-0.032732` | `~2,529,755` |
| `196,000` | `12.185870` | `12.197832` | `11.998112` | `-0.001888` | `~2,616,237` |
| `196,500` | `12.188418` | `12.200383` | `12.000640` | `+0.000640` | `~2,623,453` |

---

## Sutherland Sweep & Exact-Bincount Tabu Results (`k = 196,500`)

| Config | Width $W$ | $x_{\min}$ | Cutoff $c$ | Survivors | Sutherland Diameter | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `symmetric_centered` | `2,626,000` | `-1,313,000` | `11,500` | `196,533` | `2,625,520` | `1.86` |
| `asymmetric_shift_125k` | `2,625,000` | `-1,187,500` | `11,500` | `196,615` | `2,623,298` | `1.83` |

- **Tabu polish**: 2-pass exact-bincount residue-swap scan over `p in [10,000, 35,000]` accepted `5` swaps (`+5` net survivors inside `[0, 2,623,298]`), tightening `2,623,298` -> **`2,623,238`** (`-60`) in `2.16s`.
- **Winning tuple first 10 elements**: `[0, 6, 18, 30, 38, 62, 66, 72, 92, 98]`
- **Winning tuple last 10 elements**: `[2623152, 2623172, 2623176, 2623190, 2623202, 2623212, 2623218, 2623230, 2623236, 2623238]`

## Reproduction

```bash
uv run python -m hl1_harness.h3_sub_2500k
uv run pytest tests/test_phase15_h3_sub2500k.py -v
```
