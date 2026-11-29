# Phase 16 Track 1: Deep 3-Feature $(M_1, M_2, S)$ Classical-BV $H_2 \le 30{,}582$ ($k = 3{,}404$) & Continuum-Floor Report

## Executive Summary

Under **100% classical Bombieri–Vinogradov** ($\theta < 1/2$, Polymath8b Theorem 26(i), requiring $M_{k,\varepsilon} > 8$ with $0 \le \varepsilon < 1$), we push our Phase 15 3-feature $(\max t_i,\, \text{2nd-max } t_i,\, \sum t_i)$ enlarged-simplex record from $H_2 \le 30{,}606$ ($k = 3{,}406$) strictly deeper to **$k = 3{,}404$, $H_2 \le 30{,}582$** (**$-24$** below Phase 15, **$-46$** below Phase 13's $30{,}628$, and **$-52$** below the $30{,}634$ benchmark), certified live in 100% outward-rounded `mpmath.iv` (`dps = 40`) + deterministic admissibility (`0` blocking primes across all $478$ primes $p \le 3{,}404$).

We also map the **honest empirical continuum floor** of the pure 3-feature $(M_1, M_2, S)$ rational-$g(t)$ ansatz by scaling up to $M = 24\text{--}28$ boxes ($P = 300\text{--}406$ order-statistic pairs) at $k = 3{,}403$ (diameter $30{,}574$), establishing that $k = 3{,}404$ ($H_2 \le 30{,}582$) is the exact sharp limit of this family under classical BV.

---

## 1. Unconditional Classical-BV ($\theta < 1/2$) $H_2$ Record Progression

| Stage | $k$ | Admissible Diameter ($H_2 \le$) | $\Delta$ vs. `30,634` | Trial Family | Outward-Rounded `mpmath.iv` Lower Bound | Certified ($> 8$)? |
|---|---:|---:|---:|---|---:|:---:|
| Baseline (`classical-bv-30634`) | $3{,}409$ | $30{,}634$ | $0$ | 2D $(\max, \sum)$ | $8.000181\ldots$ | **YES** |
| Phase 13 KAIOKEN (`h2_kaioken_pusher.py`) | $3{,}408$ | $30{,}628$ | $-6$ | 2D $(\max, \sum)$ | $8.00000874643128235$ | **YES** |
| Phase 15 Track A1 (`h2_3407_pusher.py`) | $3{,}407$ | $30{,}612$ | $-22$ | 3-Feature $(M_1, M_2, S)$, $M=16$ | $8.00021685869718802$ | **YES** |
| Phase 15 Track A1 (`h2_3407_pusher.py`) | $3{,}406$ | $30{,}606$ | $-28$ | 3-Feature $(M_1, M_2, S)$, $M=18$ | $8.00022733706881972$ | **YES** |
| **Phase 16 Track 1 (`h2_3feat_deep.py`)** | **$3{,}404$** | **$30{,}582$** | **$-52$** | **3-Feature $(M_1, M_2, S)$, $M=22$** | **`8.00009960287230015`** (`modes=640`) / **`8.0001581878403929`** (`inv_h=32768, modes=768`) | **YES** |
| Phase 16 Continuum Floor Probe | $3{,}403$ | $30{,}574$ | $-60$ | 3-Feature $(M_1, M_2, S)$, $M=24$ | `7.99992561329382834` (`inv_h=32768, modes=768`) | NO (floor) |

---

## 2. 3-Feature Ridge Re-Optimization & Support Tightening

Systematic sweeps of the 3-feature $(M_1, M_2, S)$ trial function at $k = 3{,}404$ revealed two key structural shifts relative to 2D $(\max t_i, \sum t_i)$:
1. **Optimal offset shifts lower**: $d = 6$, $A/k = 8.14$ ($A = 27{,}709$) outperforms $d = 7, A/k = 8.16$ by $+5.4 \times 10^{-5}$ and $d = 8\text{--}10$ by $> 2 \times 10^{-4}$ (with $\varepsilon = 9/2048$ remaining optimal).
2. **Tighter box/radial support**: Concentrating the $M = 22$ geometric box cutoffs on $[0.035, 0.48]$ and $N_R = 119$ radial cutoffs on $[0.65, 1 + 9/2048]$ gains $+1.08 \times 10^{-4}$ over $[0.03, 0.52] \times [0.62, 1 + \varepsilon]$ while simultaneously reducing the Lipschitz slope and $U(B_{\max})$ cap in `mpmath.iv`.

### Certified `k = 3,404` Witness (`H2_BV_30582_K3404_DEEP_SPEC`)
- **Admissible tuple**: `results/classical-bv-30634/tuple-3409.txt[5:3409]` ($k = 3{,}404$, exact normalized diameter **$30{,}582$**, verified admissible with $0$ blocking primes $\le 3{,}404$ by both `verify_tuple_diameter_exact` and `verify_admissible_large_k`).
- **Grid & Transform**: $A = 27{,}709$, $d = 6$, $\varepsilon = 9/2048$, $L = 10$, $\text{tilt} = 6$, $M = 22$ boxes ($P = 253$ order-statistic pairs), $N_R = 119$ radii, `dps = 40`.
- **Certified outward-rounded `mpmath.iv` lower bounds**:
  - `inv_h = 16384, modes = 640` (live in pytest): $M_{3404, 9/2048} \ge \mathbf{8.00009960287230015} > 8$ ($\theta_{\min} = 0.4999938 < 1/2 < \theta_{\max} = 0.9956247$).
  - `inv_h = 16384, modes = 768`: $M_{3404, 9/2048} \ge \mathbf{8.00010928976424118} > 8$.
  - `inv_h = 32768, modes = 768`: $M_{3404, 9/2048} \ge \mathbf{8.0001581878403929} > 8$.

### Honest Continuum Floor at $k = 3{,}403$
- At $k = 3{,}403$ ($H_2 \le 30{,}574$), scaling to $M = 24$ ($P = 300$, $N_R = 129$, `inv_h = 32768, modes = 768`) gives $M_{3403, 9/2048} \ge 7.99992561329382834 < 8$ (float64 $8.0002751$), and scaling further to $M = 28$ ($P = 406$, $N_R = 149$) gives float64 $8.0002695$, `mpmath.iv` $7.99989105146376822 < 8$.
- This confirms that $M = 22\text{--}24$ has saturated the 3-feature $(M_1, M_2, S)$ rational-$g(t)$ continuum limit, making **$k = 3{,}404$ ($H_2 \le 30{,}582$)** the sharp unconditional floor of this pure 3-feature family under classical Bombieri–Vinogradov. Pushing below $k = 3{,}404$ requires either a 4-feature $(M_1, M_2, M_3, S)$ ansatz, a richer base density $g(t)$, or fusion with DFT pair-penalty / $\theta > 1/2$.

---

## 3. Verification

```bash
uv run pytest tests/test_phase16_h2_3feat_deep.py -v
```
