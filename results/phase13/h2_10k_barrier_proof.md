# Phase 13: Exact Mathematical Barrier & Certified Conditional Frontier for $H_2 < 10{,}000$

## Executive Summary

This report settles quantitatively whether any full-tuple Maynard–Tao / Polymath8b sieve can prove
$H_2 = \liminf_{n \to \infty}(p_{n+2} - p_n) < 10{,}000$,
establishes the exact outward-rounded mathematical barrier, and certifies the exact level of distribution
$\theta^*$ at which our 2D $(\max t_i, \sum t_i)$ enlarged-simplex certifier actually crosses $H_2 < 10{,}000$.

| Quantity | Exact Certified Value | Method / Basis |
|:---|---:|:---|
| Maximum admissible tuple size $k_{\max}(10{,}000)$ (MIT table) | **1,507** | Exact DP block-chaining (`4*H(341)=9288 + 3*H(50)=738 = 10,026 > 10,000`) |
| Tightened $k_{\max}(10{,}000)$ (MIT + elementary $H(3)=6$) | **1,498** | Exact DP block-chaining (`4*H(342)=9312 + 1*H(105)=600 + 15*H(3)=90 = 10,002 > 10,000`) |
| Standard-simplex cap $M_{\max}(1,507)$ | $\le$ **7.32273535** | Polymath8b Corollary 37 ($k \ln k / (k - 1)$, `mpmath.iv`, 50 dps) |
| Minimum standard-simplex $\theta_{\min,\mathrm{std}}(10{,}000)$ | $\ge$ **0.54624397** | $4 / M_{\max}(1,507)$ (tightened to $\ge 0.54668928$ at $k=1,498$) |
| Min enlargement $\epsilon_{\min}$ for classical BV ($\theta = 0.50$) | $\ge$ **0.092488** (9.25%) | $M_{k,\epsilon} \le (1+\epsilon) M_k$ vs threshold $8$ |
| Min enlargement $\epsilon_{\min}$ for Stadlmann ($\theta = 0.525$) | $\ge$ **0.040465** (4.05%) | $M_{k,\epsilon} \le (1+\epsilon) M_k$ vs threshold $160/21 \approx 7.61905$ |
| **Certified crossing $\theta^*$ for $H_2 < 10{,}000$** | **$\theta^* \le 0.571656$** | Outward-rounded `iv` 2D enlarged-simplex at $k=1,223$, $\epsilon=1/128$ |
| **Certified admissible bound at $\theta^*$** | **$H_2(\theta^*) \le 9,996 < 10{,}000$** | Deterministically verified admissible $1,223$-tuple (`admissible=True`) |

---

## 1. Exact Admissible Block-Chaining Barrier ($k_{\max}(10{,}000)$)

Let $\mathcal{H} = \{h_1 < h_2 < \dots < h_k\}$ be **any** admissible $k$-tuple of diameter $D = h_k - h_1 \le 10{,}000$.
Because every subset of an admissible tuple is admissible, partitioning the $k - 1$ consecutive gaps into contiguous
blocks of sizes $j_1, \dots, j_r$ (with adjacent blocks sharing endpoints so $\sum_{i=1}^r (j_i - 1) = k - 1$) yields

$$D = h_k - h_1 \ge \sum_{i=1}^r H(j_i),$$

where $H(j)$ is the exact minimum diameter of an admissible $j$-tuple. From the MIT optimality table
(Engelsma / Sutherland, recorded in Polymath8b §10.2), we have the exact optimal values:

| $j$ | Exact Optimal $H(j)$ | Gap Density $H(j) / (j - 1)$ | Source |
|---:|---:|---:|:---|
| 2 | 2 | 2.0000 | Elementary (parity mod 2) |
| 3 | 6 | 3.0000 | Elementary (mod 2 and mod 3; $\{0,2,4\}$ inadmissible) |
| 50 | 246 | 5.0204 | MIT optimality table |
| 105 | 600 | 5.7692 | MIT optimality table |
| 251 | 1,644 | 6.5760 | MIT optimality table |
| 341 | 2,322 | 6.8294 | MIT optimality table |
| 342 | 2,328 | 6.8270 | MIT optimality table |

Dynamic programming over all block-chaining decompositions proves two exact integer upper bounds:

1. **MIT Optimal Table Only (+ parity $H(2)=2$):** $k_{\max}(10{,}000) = 1,507$.
   - At $k = 1,508$ ($m = 1,507$ consecutive gaps), the block chain
     `4*H(341)=9288 + 3*H(50)=738` uses exactly 1,507 gaps and forces
     $H(1,508) \ge 10,026 > 10{,}000$.
2. **Tightened with Elementary $H(3)=6$:** $k_{\max}(10{,}000) = 1,498$.
   - At $k = 1,499$ ($m = 1,498$ consecutive gaps), the block chain
     `4*H(342)=9312 + 1*H(105)=600 + 15*H(3)=90` uses exactly 1,498 gaps and forces
     $H(1,499) \ge 10,002 > 10{,}000$.

---

## 2. Standard-Simplex & Enlarged-Simplex Barriers (Polymath8b Corollary 37)

By Polymath8b Corollary 37, every standard-simplex full-tuple sieve satisfies

$$M_k \le \frac{k \log k}{k - 1},$$

which is strictly increasing in $k \ge 2$. To produce 3 primes ($H_2$) at level of distribution $\theta$,
the full-tuple criterion requires $M_k > 4/\theta$, hence $\theta > 4 / M_k \ge 4 / M_{\max}(k_{\max}(10{,}000))$.
Under the $\epsilon$-enlarged simplex relaxation, scaling the outer simplex and dropping the inner restriction
gives $M_{k,\epsilon} \le (1 + \epsilon) M_k$, so attaining $4/\theta$ requires

$$\epsilon > \frac{4 / \theta}{M_{\max}(k_{\max}(10{,}000))} - 1.$$

| Barrier Regime | $k_{\max}(10{,}000)$ | $M_{\max}$ (upper) | $\theta_{\min,\mathrm{std}}$ (lower) | $\epsilon_{\min}(\theta=0.50)$ | $\epsilon_{\min}(\theta=0.525)$ |
|:---|---:|---:|---:|---:|---:|
| MIT table (+ parity) | 1,507 | 7.32273535 | **0.54624397** | **0.09248793** | **0.04046470** |
| MIT table + $H(3)=6$ | 1,498 | 7.31677052 | **0.54668928** | **0.09337856** | **0.04131291** |

**Consequences (100% rigorous):**
- **Classical Bombieri–Vinogradov ($\theta = 0.50$) is completely ruled out** for any standard-simplex full-tuple proof of $H_2 \le 10{,}000$ ($0.50 < 0.546244$), and even with $\epsilon$-enlargement would require $\epsilon > 9.25\%$.
- **Unrestricted Stadlmann ($\theta = 0.525$) is ALSO completely ruled out** for any standard-simplex full-tuple proof of $H_2 \le 10{,}000$ ($0.525 < 0.546244$), and would still require $\epsilon > 4.05\%$ enlargement.
- Reaching $H_2 < 10{,}000$ via full-tuple Maynard–Tao / Polymath8b sieves therefore requires either $\theta > 0.54624$ or a non-full-tuple mechanism (e.g., short subclusters of a wider tuple, or parity/sieve-weight innovations beyond the standard simplex).

---

## 3. Certified Conditional $\theta \to H_2(\theta)$ Frontier Crossing $H_2 < 10{,}000$

Using our outward-rounded `mpmath.iv` 2D $(\max t_i, \sum t_i)$ enlarged-simplex certifier (`arb_enlarged_simplex.py`)
together with deterministically verified admissible $k$-tuples (`FastBitpackedSutherlandSieve` + `verify_admissible_large_k`),
we certify the full conditional frontier below.

### Exact $H_2 < 10{,}000$ Crossing Certificate

- **Tuple size:** $k = 1,223$
- **Verified admissible diameter:** $H(1,223) \le 9,996 < 10{,}000$ (`admissible = True`, 0 blocking primes across all $p \le 1,223$)
- **2D enlarged-simplex parameters:** $\epsilon = 1/128$, `modes = 384`, `fft_size = 16384`, backend = `iv`
- **Certified quotient lower bound:** $M_{1,223, 1/128} \ge 6.997211$ (`6.99721088375333533`)
- **Certified crossing level of distribution:** $\theta^* \le 0.571656$ (`0.571656345143`)
- **Polymath8b Theorem 26(i) support check:** $1 + \epsilon = 1.007812 < 1/\theta^* = 1.749303$ (`True`)

### Full Certified $\theta \to H_2(\theta)$ Frontier Table

| $\theta$ | Required $4/\theta$ | Certified $k$ | Certified $M_{k,\epsilon}$ (lower) | $\epsilon$ | Verified $H_2(\theta)$ | $< 10{,}000$? | Certified? |
|---:|---:|---:|---:|:---:|---:|:---:|:---:|
| 0.55 | 7.27273 | 1,694 | 7.273941 | `1/128` | **14,420** | no | YES |
| 0.57 | 7.01754 | 1,296 | 7.028792 | `1/128` | **10,728** | no | YES |
| 0.58 | 6.89655 | 1,144 | 6.913151 | `1/128` | **9,300** | **YES** | YES |
| 0.60 | 6.66667 | 902 | 6.690375 | `1/128` | **7,170** | **YES** | YES |
| 0.62 | 6.45161 | 721 | 6.478518 | `1/128` | **5,532** | **YES** | YES |
| 0.65 | 6.15385 | 530 | 6.185847 | `1/128` | **3,944** | **YES** | YES |
| 0.70 | 5.71429 | 335 | 5.748576 | `1/128` | **2,340** | **YES** | YES |
| 1.00 | 4.00000 | 56 | 4.038996 | `0` | **284** | **YES** | YES |

---

## 4. Gap Between Impossibility and Certified Achievability

- **Standard-simplex impossibility lower bound:** $\theta \ge 0.546244$ (or $\ge 0.546689$ with $H(3)=6$).
- **Certified 2D enlarged-simplex achievability:** $\theta^* \le 0.571656$ (proving $H_2(\theta^*) \le 9,996 < 10{,}000$).
- **Total remaining gap:** $\Delta\theta = 0.025412$ (only ~2.54 percentage points of distribution level),
  reflecting both the gap between our $k=1{,}223$ admissible tuple ($D=9{,}996$) and the block-chaining upper bound $k_{\max}=1{,}507$,
  and the ~1.6% gap between our certified $M_{1223, 1/128} \ge 6.9972$ and Corollary 37's upper cap $7.1141$.
