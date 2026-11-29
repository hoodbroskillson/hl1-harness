# Phase 13 Workstream 3 ("KAIOKEN x200"): Classical-BV $H_2 < 30,634$ & Conditional $H_2 < 10,000$ Record Push Report

## Executive Summary

Using the 2D $(\max t_i, \sum t_i)$ $\varepsilon$-enlarged simplex certifier ([arb_enlarged_simplex.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/arb_enlarged_simplex.py)) and the pure-NumPy bit-packed `uint64` Sutherland/tabu tuple engine ([fast_tuple_engine.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/fast_tuple_engine.py)), Phase 13 Workstream 3 ([h2_kaioken_pusher.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/h2_kaioken_pusher.py)) achieves **three 100% outward-rounded `mpmath.iv` (`dps = 40`) computer-certified records**:

| Campaign | Regime | Prior Benchmark | **Phase 13 KAIOKEN x200** | Certified $k$ | Certified $H_2$ | Outward-Rounded `mpmath.iv` Lower Bound | Required Threshold / $\theta_{\text{cert}}$ | Admissibility Check |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **Campaign A** | Classical BV ($\theta < 1/2$) | $k = 3,409$, $H_2 \le 30,634$ | **$k = 3,408$, $H_2 \le 30,628$** (**$-6$**) | `3,408` | **`30,628`** | **`8.00000874643128235`** | $> 8.0$ ($\theta < 1/2$) | Exact + `verify_admissible_large_k` |
| **Campaign B1** | Elliott–Halberstam ($\theta < 1$, $\varepsilon = 0$) | $H_2 \le 1,452$ (Phase 9) | **$k = 54$, $H_2 \le 276$** (**$5.26\times$ better**) | `54` | **`276`** | **`4.0097266`** | $> 4.0$ ($\theta < 1$) | Exact + `verify_admissible_large_k` |
| **Campaign B2** | Conditional $H_2 < 10,000$ | Target $\theta < 0.60$ | **$k = 1,223$, $H_2 \le 9,996$** | `1,223` | **`9,996`** | **`6.9998077`** | **$\theta_{\text{cert}} = 0.5714443 < 0.5715$** | Exact + `verify_admissible_large_k` |

---

## Campaign A: Breaking Classical Bombieri–Vinogradov $H_2 \le 30,634$ ($k = 3,409 \to 3,408$, $H_2 \le 30,628$)

### 1. Mathematical & Algorithmic Discovery: The Coupled $(d, A/k)$ Ridge
In the 2D $(\max t_i, \sum t_i)$ enlarged-simplex sieve ([PROOF.md](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/results/classical-bv-30634/PROOF.md)), the base marginal weight is
$$g(t) = \frac{1}{1 + A t} + \frac{d}{A}, \qquad t \in [0, B_*].$$
The prior classical-BV benchmark ([witness.json](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/results/classical-bv-30634/witness.json)) fixed $d = 3$, $A = 27,613 \approx 8.10\,k$, $b \in [0.02, 0.57]$, $r \in [0.58, 1 + 9/2048]$, and period $L = 8$.

Systematic grid-aligned sweeps revealed two compounding improvements:
1. **Coupled $(d, A/k)$ ridge**: Increasing the constant offset $d$ lifts the upper tail of $g(t)$ and shifts the optimal $A/k$ upward along a narrow ridge ($d = 3 \to A/k \approx 8.10$; $d = 4 \to 8.11$; $d = 5 \to 8.12$; $d = 6 \to 8.14$; $d = 7 \to 8.18$). Increasing $d$ from $3$ to $6$ raises $M_{k,\varepsilon}$ by $\approx +0.00025$ — nearly a full unit of $k$ ($\partial M / \partial k \approx 0.00029$).
2. **Support concentration & wraparound elimination**: Tightening the box range to $b \in [0.04, 0.50]$ ($28$ geometric bins) and the radial range to $r \in [0.64, 1 + 9/2048]$ ($138$ piecewise-uniform bins) concentrates degrees of freedom where the 2D density actually lives. Because larger $d$ slightly increases $\mathbb{E}[\sum t_i]$, widening the period from $L = 8$ to $L = 10$ with tilt $t = 6$ drives the Markov wraparound penalty to $< 7.7 \times 10^{-13}$ while `modes = 896` eliminates Fourier tail error.

### 2. Contiguous Subtuple Admissibility Trick
Any contiguous $k$-element subtuple of a sorted admissible $3,409$-tuple is automatically admissible and has strictly smaller diameter. Extracting the narrowest contiguous $3,408$-subtuple of [tuple-3409.txt](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/results/classical-bv-30634/tuple-3409.txt) (indices `[0:3408]`) immediately yields a deterministically verified admissible $3,408$-tuple of diameter **`30,628`** ($-6$ below `30,634`).

### 3. Exact Certified Parameters (`CAMPAIGN_A_BV_30628_SPEC`)
- **Dimension**: $k = 3,408$
- **Base weight**: $A = 27,741 = \operatorname{round}(8.14 \times 3408)$, offset $d = 6$
- **Enlargement**: $\varepsilon = 9/2048 = 0.00439453125$
- **Period & DFT grid**: $L = 10$, $h = 1/65536$ (`fft_size = 655,360`), `modes = 896`, `tilt = 6`
- **2D discretization**: $28$ boxes on $[0.04, 0.50]$, $138$ radii on $[0.64, 1 + 9/2048]$ (all exact multiples of $1/4096$)
- **Float64 eigensolver estimate**: $M_{3408, 9/2048}^{\text{float64}} = 8.0003925$
- **100% Outward-Rounded `mpmath.iv` (`dps = 40`) Certification**:
  $$M_{3408,\; 9/2048} \in [8.00000874643128235,\; 8.0000087\ldots] > 8$$
  Certified in `66.50s` in pure-Python `mpmath.iv` + Rump ball arithmetic (no `python-flint` required).
- **Frontier note on $k = 3,407$**: At $k = 3,407$ (contiguous subtuple diameter `30,622`), our float64 eigensolver reaches $8.0000992$ ($d = 6$) and $\approx 8.00014$ ($d = 7$), right at the continuous knife-edge where a finer grid ($1/h \ge 131,072$, e.g. under FLINT/Arb) is needed to push the rigorous lower bound across $8.0$.

---

## Campaign B: Crossing $H_2 < 10,000$ ($\theta < 0.60$) & Smashing $H_2 < 1,000$ Under Elliott–Halberstam

### 1. Campaign B1 — Elliott–Halberstam ($\theta < 1$, $\varepsilon = 0$): $H_2 \le 276$ ($k = 54$)
Under Polymath8b Theorem 26(i), the support condition $1 + \varepsilon < 1/\theta$ requires $\varepsilon = 0$ to hold for all $\theta < 1$ (full Elliott–Halberstam). Setting $\varepsilon = 0$ in the 2D $(\max t_i, \sum t_i)$ certifier:
- **Minimum certified dimension**: $k = 54$ ($k = 53$ yields $M_{53,0} \approx 3.9927 < 4$).
- **Exact parameters**: $A = 216$, $d = 0$, $\varepsilon = 0$, $L = 8$, `fft_size = 16,384`, `modes = 256`, `tilt = 6`, $12$ boxes on $[0.05, 0.75]$, $32$ radii on $[0.40, 1.0]$.
- **100% Outward-Rounded `mpmath.iv` (`dps = 40`) Certification**:
  $$M_{54,\; 0} \ge 4.0097266 > 4 \qquad (\text{certified live in } 0.78\text{s}).$$
- **Deterministically verified admissible $54$-tuple**: Generated by `FastBitpackedSutherlandSieve` + `IncrementalTabuPolisher` in $< 0.01\text{s}$, diameter **`276`** (verified via both `verify_admissible_large_k` and `verify_tuple_diameter_exact`).
- **Improvement**: Reduces the Phase 9 EH bound ($H_2 \le 1,452$) by **$5.26\times$** and smashes the $H_2 < 1,000$ target by **$724$**.

### 2. Campaign B2 — Crossing $H_2 < 10,000$: $H_2 \le 9,996$ ($k = 1,223$) at $\theta_{\text{certified}} = 0.5714443 < 0.60$
Using `FastBitpackedSutherlandSieve` + `IncrementalTabuPolisher` to maximize $k$ subject to deterministically verified admissible diameter $\le 9,998$:
- **Maximum $k$ under $10,000$**: **`k = 1,223`** with deterministically verified admissible diameter **`9,996`** (computed in `0.03s`; $k = 1,224$ crosses to `10,006`).
- **Exact parameters**: $A = 8,744 = \operatorname{round}(7.15 \times 1223)$, $d = 3$, $\varepsilon = 3/512$, $L = 8$, `fft_size = 32,768`, `modes = 512`, `tilt = 6`, $18$ boxes on $[0.03, 0.52]$, $58$ radii on $[0.60, 1 + 3/512]$.
- **100% Outward-Rounded `mpmath.iv` (`dps = 40`) Certification**:
  $$M_{1223,\; 3/512} \ge 6.9998077 \qquad (\text{certified live in } 3.55\text{s}).$$
- **Exact Certified Distribution Level Window**:
  $$\theta_{\text{certified}} = \frac{4}{M_{1223,\; 3/512}^{\text{lower}}} = 0.5714443 < 0.5715 < 0.60,$$
  with Polymath8b support validity $1 + \varepsilon = 515/512 = 1.00586 < 1/\theta$ satisfied for every $\theta \in (0.5714443,\; 0.99417)$.

---

## Reproducibility & Verification

All witness builders, tuple verifiers, and outward-rounded `mpmath.iv` certifiers are implemented in [h2_kaioken_pusher.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/h2_kaioken_pusher.py) and tested in [test_phase13_h2_kaioken.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/tests/test_phase13_h2_kaioken.py):

```bash
uv run pytest tests/test_phase13_h2_kaioken.py -v
```
