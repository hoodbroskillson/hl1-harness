# Phase 13 Workstream 5: Tightened Unconditional Classical-BV $H_3$ Sutherland Certificate

## Executive Summary

Combining the Phase 12 2D enlarged-simplex classical Bombieri--Vinogradov sieve certificate ($k = 198,500$, $\varepsilon = 1/1024$, $M_{k,\varepsilon} \ge 12.000992 > 12$) with a bit-packed `uint64` asymmetric Sutherland residue-avoidance sieve tightens our unconditional bound on gaps between four consecutive primes to:

$$H_3 = \liminf_{n \to \infty} (p_{n+3} - p_n) \le 2,652,034$$

- **Tuple size**: $k = 198,500$
- **Verified admissible diameter**: `2,652,034` (strictly increasing, $h_1 = 0$, $h_k = 2,652,034$)
- **Winning Sutherland parameters**: `W = 2,652,500`, `x_min = -1,201,250`, `cutoff = 15,000` (greedy residue avoidance through $p \le 35,000$)
- **Deterministic admissibility audit**: `admissible = True`, `blocking_primes = []`, all `17,864` primes $p \le 198,500$ verified to omit at least one residue class
- **Improvement vs. Phase 12 prime-window baseline (`2,794,858`)**: `-142,824` (**`-5.11%`**)
- **Improvement vs. Phase 9 Layer-Cake (`14,471,560`)**: **`5.46x`** (`-81.67%`)
- **Improvement vs. Polymath8b (`24,797,814`)**: `-22,145,780` (**`9.35x`**, **`-89.31%`**)
- **Runtime**: sweep `5.88s` + deterministic verification `2.91s` = `8.79s` total

---

## Comparison Table: Unconditional Classical-BV $H_3$ Progression

| Source / Method | Tuple Size $k$ | Admissible Tuple Method | Verified $H_3 \le$ | vs. Phase 12 | vs. Polymath8b |
| :--- | ---: | :--- | ---: | ---: | ---: |
| Polymath8b (2014) | `1,649,821` | Prime window / sieve | `24,797,814` | — | — |
| Phase 9 Layer-Cake (`mpmath.iv`) | `921,594` | Prime window `[921,733..15,393,293]` | `14,471,560` | — | `-41.64%` (`1.71x`) |
| Phase 12 2D Enlarged-Simplex | `198,500` | Raw prime window `[198,589..2,993,447]` | `2,794,858` | — | `-88.73%` (`8.87x`) |
| **Phase 13 Sutherland Compression** | **`198,500`** | **Asymmetric bit-packed Sutherland (`W=2,652,500, x_min=-1,201,250, c=15,000`)** | **`2,652,034`** | **`-5.11%`** | **`-89.31%` (`9.35x`)** |

---

## Sweep Results (`(W, x_min, cutoff)`)

Shifting `x_min` away from `-W/2` breaks the $x \mapsto -x$ reflection symmetry of the surviving set. On a centered window, residue counts $c[r]$ and $c[p - r] \pmod p$ are identical, halving the effective number of independent draws for $\min_r c[r]$. Breaking symmetry decorrelates opposite residues so greedy avoidance reaches zero-hit residues earlier and tightens the diameter by over `2,100` relative to the symmetric centered window.

| Config | Width $W$ | $x_{\min}$ | Cutoff $c$ | Survivors | Verified Diameter | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `symmetric_centered` | `2,655,000` | `-1,327,500` | `15,000` | `198,551` | `2,654,166` | `1.46` |
| `asymmetric_shift_110k` | `2,653,000` | `-1,216,500` | `15,000` | `198,548` | `2,652,150` | `2.09` |
| `asymmetric_shift_125k` | `2,652,500` | `-1,201,250` | `15,000` | `198,534` | `2,652,034` | `2.33` |

---

## Winning Tuple Endpoints & Reproduction

- **First 10 elements**: `[0, 6, 16, 30, 42, 54, 60, 76, 82, 84]`
- **Last 10 elements**: `[2651964, 2651974, 2651976, 2651980, 2652006, 2652010, 2652016, 2652022, 2652030, 2652034]`

Reproduce and deterministically verify via:

```bash
uv run python -m hl1_harness.h3_sutherland_tighten
uv run pytest tests/test_phase13_h3_tighten.py -v
```
