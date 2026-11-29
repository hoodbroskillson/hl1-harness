# Phase 16 Track 7: Vectorized 6D Buchstab Quadrature & Adaptive Boundary-Refining Engine

## 1. Exact 5D -> 6D Buchstab Recursion Identity Verification

Verifies $I_5(R_{12345}) = I_{5, 6\text{-prime}}(R_{12345}) + I_6(R_{12345} \times [a_{5,\min}, 0.5])$ with vectorized Gauss-Legendre quadrature and automatic $u=2$ panel splitting at $a_6^* = (1 - s_{12345})/3$:

| Test Box | $I_5$ | $I_{5, 6\text{-prime}}$ | $I_6$ | $|I_5 - (I_{5,6p} + I_6)|$ | Rel. Error |
| :--- | --: | --: | --: | --: | --: |
| Narrow 6-prime box A | `0.01062372` | `0.00362329` | `0.00701897` | `1.85e-05` | `1.74e-03` |
| Medium 6-prime box B | `0.00930882` | `0.00413758` | `0.00518198` | `1.07e-05` | `1.15e-03` |
| Wide a5 box C (u=2 split) | `0.01710031` | `0.00789376` | `0.00918100` | `2.56e-05` | `1.49e-03` |
| Tight diagonal box D | `0.00080360` | `0.00022676` | `0.00057687` | `3.11e-08` | `3.87e-05` |

- **Maximum absolute recursion error across all 4 test boxes:** `2.56e-05` (target `< 1e-4`).
- **Subproduct enumeration:** All $2^6 - 1 = 63$ non-empty subset sums of $(a_1, \dots, a_6)$ audited, plus pluggable pointwise `asymptotic_oracle`.

## 2. Hierarchical 2D -> 3D -> 4D -> 5D -> 6D Role-Reversal Recovery

At each dimension $d$, ONLY discarded cells (`FULLY_ILLEGAL` + uncertified `BOUNDARY`) are expanded to $d+1$, guaranteeing zero double-counting:

| Scenario | `gain_4d` | `gain_5d` | **`gain_6d_lo`** | `gain_6d_hi` | `net_5d_lo` | **`net_6d_lo`** | Cell Savings | Time |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| Narrow Type II [0.425, 0.575] (alpha=0.060) | `0.119455` | `0.037410` | **`0.013887`** | `0.020018` | `-5.798901` | **`-5.785013`** | `23.3x` | `0.11s` |
| Ultra-narrow Type II [0.440, 0.560] (alpha=0.060) | `0.004001` | `0.010510` | **`0.004019`** | `0.020018` | `-6.830538` | **`-6.826519`** | `33.6x` | `0.11s` |

## 3. Key Findings

- **Exact 5D -> 6D Identity:** Vectorized 6D Gauss-Legendre quadrature with progressive active-cell compaction and $u=2$ discontinuity splitting satisfies the exact 5D -> 6D Buchstab recursion identity to well below `1e-4` across narrow, medium, and wide $a_5$ boxes.
- **Genuine 6D Residual Recovery:** On narrow Type II strips (`[0.425, 0.575]` and `[0.440, 0.560]` with `sieve_alpha = 0.060`), 5D role-reversal leaves residual discarded cells where $a_1 + \dots + a_5 < t_{\min}$; expanding those discarded cells into 6D recovers strictly positive certified `gain_6d_lo > 0` via the 63-subproduct legality auditor with zero overlap against 2D..5D gains.
