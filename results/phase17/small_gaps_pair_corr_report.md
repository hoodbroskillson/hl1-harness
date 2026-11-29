# Phase 17 Track 28: Montgomery Pair-Correlation & Small Prime Gaps Below Average ($G_1$)

## 1. Outward-Rounded `mpmath.iv` Classical & Modern $G_1$ Milestones

For $G_1 = \liminf_{n \to \infty} (p_{n+1} - p_n) / \log p_n$:

| Milestone | Year | Exact Formula | `mpmath.iv` Upper-Bound Enclosure | Method |
| :--- | :---: | :---: | :---: | :--- |
| `Erdos_Rankin_1940` | 1940 | `57 / 59 (< 1)` | `[0.9661016949, 0.9661016949]` | Brun sieve (first proof G_1 < 1) |
| `Bombieri_Davenport_1966` | 1966 | `(2 + sqrt(3)) / 8` | `[0.4665063509, 0.4665063509]` | Bombieri-Vinogradov (theta = 1/2) + Hardy-Littlewood circle method |
| `Huxley_1973` | 1973 | `1/4 + pi/16` | `[0.4463495408, 0.4463495408]` | Cosine trigonometric kernel + Bombieri-Vinogradov |
| `Huxley_1977` | 1977 | `0.4425` | `[0.4425000000, 0.4425000000]` | Optimal variational kernel + sieve refinement |
| `Maier_1988` | 1988 | `exp(-gamma) * 0.4425` | `[0.2484458215, 0.2484458215]` | Maier matrix method (e^gamma density boost) * Huxley (1977) |
| `Goldston_Pintz_Yildirim_2005` | 2005 | `lim_{k->inf} (1 - R_GPY(k, floor(sqrt(k/2)); 1/2)) = 0` | `[0.0000000000, 0.0000000000]` | Multidimensional Selberg sieve on admissible k-tuples (theta = 1/2) |
| `Maynard_Tao_2013` | 2013 | `0 (H_1 <= 600 via M_k >= log k - 2 log log k - 2)` | `[0.0000000000, 0.0000000000]` | Symmetric multidimensional Selberg sieve (bounded prime gaps) |

## 2. Exact Rational & `mpmath.iv` GPY (2005/2009) Selberg-Sieve Ladder ($\theta = 1/2$)

Using $R_{\mathrm{GPY}}(k, \ell; \theta) = \theta \cdot \frac{k}{k + 2\ell + 1} \cdot \frac{2\ell + 1}{\ell + 1}$
and $G_1 \le \max(0, 1 - R_{\mathrm{GPY}}(k, \ell; 1/2))$:

| $k$ | $\ell$ | $\theta$ | Exact $R_{\mathrm{GPY}}$ | Exact $G_1$ Upper Bound | `mpmath.iv` $G_1$ Enclosure | Bounded Gaps? |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 2 | `1/2` | `5/9` (0.555556) | `4/9` (0.444444) | `[0.44444444, 0.44444444]` | `False` |
| 50 | 4 | `1/2` | `45/59` (0.762712) | `14/59` (0.237288) | `[0.23728814, 0.23728814]` | `False` |
| 100 | 5 | `1/2` | `275/333` (0.825826) | `58/333` (0.174174) | `[0.17417417, 0.17417417]` | `False` |
| 1000 | 16 | `1/2` | `16500/17561` (0.939582) | `1061/17561` (0.060418) | `[0.06041797, 0.06041797]` | `False` |
| 10000 | 50 | `1/2` | `505000/515151` (0.980295) | `10151/515151` (0.019705) | `[0.01970490, 0.01970490]` | `False` |

- **Elliott–Halberstam ($\theta = 1$) GPY Bounded-Gap Witness**: at $k = 7, \ell = 1$, $R_{\mathrm{GPY}} = 21/20$ (`1.050000 > 1`), certifying bounded prime gaps ($H_1 \le 16$, $G_1 = 0$).

## 3. Conditional Montgomery Pair-Correlation + RH Integrals & $G_1$ Bounds

### 3.1 Montgomery (1973) Fejér Integral & Goldston–Heath-Brown (1984) $G_1$ Ladder

Under RH + $F(\alpha) \sim 1$ on $1 \le |\alpha| \le A$: $I_{\mathrm{Fejer}}(A) = A - 1 + 1/(3A)$,
simple-zeros proportion $\ge 1 - 1/(3A^2)$ (`2/3` unconditionally under RH at $A=1$), and $G_1 \le 1/(2A)$.

| Support $A$ | Exact $I_{\mathrm{Fejer}}(A)$ | Simple Zeros Lower | GHB $G_1 \le 1/(2A)$ | `mpmath.iv` $G_1$ Enclosure |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `1/3` (0.333333) | `2/3` (0.666667) | `1/2` (0.500000) | `[0.50000000, 0.50000000]` |
| `2` | `7/6` (1.166667) | `11/12` (0.916667) | `1/4` (0.250000) | `[0.25000000, 0.25000000]` |
| `5` | `61/15` (4.066667) | `74/75` (0.986667) | `1/10` (0.100000) | `[0.10000000, 0.10000000]` |
| `10` | `271/30` (9.033333) | `299/300` (0.996667) | `1/20` (0.050000) | `[0.05000000, 0.05000000]` |
| `100` | `29701/300` (99.003333) | `29999/30000` (0.999967) | `1/200` (0.005000) | `[0.00500000, 0.00500000]` |

### 3.2 Montgomery–Odlyzko GUE Pair-Correlation Integral $P_{\mathrm{GUE}}(L)$

$P_{\mathrm{GUE}}(L) = \int_0^L \left(1 - \left(\frac{\sin(\pi u)}{\pi u}\right)^2\right) du = L - \frac{1}{\pi}\left(\mathrm{Si}(2\pi L) - \frac{\sin^2(\pi L)}{\pi L}\right)$:

| $L$ | Poisson $L$ | `mpmath.iv` $P_{\mathrm{GUE}}(L)$ | Correlation Hole $L - P_{\mathrm{GUE}}(L)$ |
| :---: | ---: | :---: | :---: |
| `1/4` | 0.2500 | `[0.0163152176, 0.0163152176]` | `[0.2336847824, 0.2336847824]` |
| `1/2` | 0.5000 | `[0.1131524950, 0.1131524950]` | `[0.3868475050, 0.3868475050]` |
| `1` | 1.0000 | `[0.5485883332, 0.5485883332]` | `[0.4514116668, 0.4514116668]` |
| `2` | 2.0000 | `[1.5250303301, 1.5250303301]` | `[0.4749696699, 0.4749696699]` |
| `5` | 5.0000 | `[4.5101118288, 4.5101118288]` | `[0.4898881712, 0.4898881712]` |
| `10` | 10.0000 | `[9.5050635004, 9.5050635004]` | `[0.4949364996, 0.4949364996]` |

## 4. Empirical Prime-Gap & Pair-Correlation Audit up to $x = 200,000$

- **Primes sieved**: `17,984` (`17,958` gaps with $p_n \ge 100$)
- **Minimum normalized gap**: `0.163857` (at $p = 199,931$, twin prime gap $2$)
- **Mean / Max normalized gap**: `1.002693` / `7.192377`
- **Short-interval variance ($X = 100,000, H = 200$)**: $V_\psi = 1004.18$, $V_\psi / V_{\mathrm{GM}} = 0.7584$ vs $V_\psi / V_{\mathrm{Cramer}} = 0.4213$ (confirms Montgomery zero-repulsion variance reduction!).

### 4.1 Empirical Normalized Gap Tail vs Gallagher (1976) Exponential Law $1 - e^{-\lambda}$

| Threshold $\lambda$ | Milestone | Empirical $P(\tilde{g}_n < \lambda)$ | Gallagher $1 - e^{-\lambda}$ |
| ---: | :--- | ---: | ---: |
| 1.0000 | Erdős (1940) | 0.60419 | 0.63212 |
| 0.4665 | Bombieri–Davenport (1966) | 0.23171 | 0.37281 |
| 0.4425 | Huxley (1977) | 0.22881 | 0.35757 |
| 0.2484 | Maier (1988) | 0.11566 | 0.21999 |

### 4.2 Empirical Prime Pair-Correlation $N(x; 2h)$ vs Hardy–Littlewood $\mathfrak{S}(2h) \cdot \mathrm{li}_2(x)$

| Shift $2h$ | Empirical $N(x; 2h)$ | Singular Series $\mathfrak{S}(2h)$ | HL Prediction | Ratio $N / \mathrm{HL}$ |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2,160 | 1.320325 | 2182.0 | 0.9899 |
| 4 | 2,135 | 1.320325 | 2182.0 | 0.9785 |
| 6 | 4,295 | 2.640649 | 4364.0 | 0.9842 |
| 8 | 2,194 | 1.320325 | 2182.0 | 1.0055 |
| 10 | 2,863 | 1.760433 | 2909.3 | 0.9841 |
| 12 | 4,274 | 2.640649 | 4364.0 | 0.9794 |
| 14 | 2,638 | 1.584390 | 2618.4 | 1.0075 |
| 16 | 2,138 | 1.320325 | 2182.0 | 0.9798 |
| 18 | 4,354 | 2.640649 | 4364.0 | 0.9977 |
| 20 | 2,879 | 1.760433 | 2909.3 | 0.9896 |
