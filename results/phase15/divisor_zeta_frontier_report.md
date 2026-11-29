# Phase 15 Track D3: Higher-Dimensional Exponent-Tuple & Divisor/Zeta ANTEDB+ Frontier Report

## 1. Executive Summary (Exact Rational Provenance & Z3 Verification)

- **1D Exponent-Pair BFS Depth**: `5` (`94` distinct pairs discovered, `12` Pareto-hull vertices, replay-verified: `PASS`, Z3 extremality: `PASS`)
- **2D Exponent-Tuple BFS Depth**: `5` (`1170` distinct 2D tuples discovered, `15` symmetric Pareto-hull vertices, replay-verified: `PASS`, Z3 extremality: `PASS`)
- **Riemann Zeta Growth $\mu(1/2)$**: `13/84` (0.15476190) from `Bourgain_2017` $(13/84, 55/84)$ (Z3 LP verified: `True`)
- **Dirichlet Divisor Problem $\Delta = \Delta_2$**:
  - Rigorous unconditional 2D benchmark (**Huxley_2003_div**): `131/416` (0.31490385)
  - Automated 1D Pareto-hull optimum (Graham-Kolesnik Thm 4.2, Z3 Charnes-Cooper verified: `True`): `93/283` (0.32862191) from `BAA(Bourgain_2017)` $(76/207, 110/207)$
  - **Provenance Hygiene Note**: Bourgain–Watt (2017, `517/1648 = 0.31371359...`, arXiv:1709.04340) was **withdrawn by Nigel Watt in July 2023** due to a gap in bounding (3.9) by (3.11); it is explicitly tagged `status='withdrawn_2023'` and **excluded** from all unconditional frontiers.
- **3-Fold Piltz Divisor Problem $\Delta_3$**:
  - Automated 2D non-degenerate exponent-tuple hull optimum on $f(m,n) = x/(mn)$ ($\det \mathrm{Hess}(f) = 3 x^2 m^{-4} n^{-4} \ne 0$, Z3 Charnes-Cooper verified: `True`): `1691/3453` (0.48971908) from `conv(1/2; B1(B2(A1(A1(B2(L2_0(Bourgain_2017)))))), P(1, 0)(B1(B2(A1(A1(B2(L2_0(Bourgain_2017))))))))` — strictly breaks Landau's `1/2` barrier!
  - Unconditional literature benchmark (**Kolesnik_1981_Piltz3**): `43/96` (0.44791667)
- **Zero-Density Bridge (`Modern_Unconditional`)**: $A_{\max} = 30/13$ (2.307692) at $\sigma^* = 7/10$, $\theta_{\mathrm{ZD}} = 17/30$ (0.566667)
- **Z3 Cross-Problem Consistency Audit**: `SAT`

## 2. 1D Exponent-Pair Pareto Convex Hull (Extended Axiom Base)

| Derivation Word | $k$ | $\ell$ | Depth | $\mu(1/2) \le$ | $\Delta_{\mathrm{1D}} \le$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `trivial` | `0` | `1` | 0 | `1/4` (0.250000) | `1/2` (0.500000) |
| `AAAAA(Bourgain_2017)` | `13/3494` | `1700/1747` | 5 | `833/3494` (0.238409) | `3413/7014` (0.486598) |
| `AAAA(Bourgain_2017)` | `13/1734` | `551/578` | 4 | `47/204` (0.230392) | `833/1747` (0.476817) |
| `AAA(Bourgain_2017)` | `13/854` | `393/427` | 3 | `93/427` (0.217799) | `47/102` (0.460784) |
| `AA(Bourgain_2017)` | `13/414` | `359/414` | 2 | `55/276` (0.199275) | `186/427` (0.435597) |
| `A(Bourgain_2017)` | `13/194` | `76/97` | 1 | `17/97` (0.175258) | `55/138` (0.398551) |
| `Bourgain_2017` | `13/84` | `55/84` | 0 | `13/84` (0.154762) | `34/97` (0.350515) |
| `BA(Bourgain_2017)` | `55/194` | `55/97` | 2 | `17/97` (0.175258) | `55/166` (0.331325) |
| `BAA(Bourgain_2017)` | `76/207` | `110/207` | 3 | `55/276` (0.199275) | `93/283` (0.328622) |
| `BAAA(Bourgain_2017)` | `359/854` | `220/427` | 4 | `93/427` (0.217799) | `799/2426` (0.329349) |
| `BAAAA(Bourgain_2017)` | `131/289` | `440/867` | 5 | `47/204` (0.230392) | `119/360` (0.330556) |
| `van_der_corput_B` | `1/2` | `1/2` | 0 | `1/4` (0.250000) | `1/3` (0.333333) |

## 3. 2D Exponent-Tuple Pareto Convex Hull (Non-Degenerate $f(m,n) = x/(mn)$)

| Derivation Word | $p$ | $(q_1, q_2)$ | $\bar{q}$ | Depth | $\Delta_3 \le (p+2\bar{q})/(3p+3)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `trivial_2d` | `0` | `(1, 1)` | `1` | 0 | `2/3` (0.666667) |
| `conv(1/2; A1(A1(A1(A1(A1(L2_0(Bourgain_2017)))))), P(1, 0)(A1(A1(A1(A1(A1(L2_0(Bourgain_2017))))))))` | `13/3494` | `(6907/6988, 6907/6988)` | `6907/6988` | 7 | `6920/10521` (0.657732) |
| `conv(1/2; A1(A1(A1(A1(L2_0(Bourgain_2017))))), P(1, 0)(A1(A1(A1(A1(L2_0(Bourgain_2017)))))))` | `13/1734` | `(50/51, 50/51)` | `50/51` | 6 | `3413/5241` (0.651212) |
| `conv(1/2; A1(A1(A1(A1(B2(L2_0(Bourgain_2017)))))), P(1, 0)(A1(A1(A1(A1(B2(L2_0(Bourgain_2017))))))))` | `55/2994` | `(1438/1497, 1438/1497)` | `1438/1497` | 7 | `5807/9147` (0.634853) |
| `conv(1/2; A1(A1(A1(B2(L2_0(Bourgain_2017))))), P(1, 0)(A1(A1(A1(B2(L2_0(Bourgain_2017)))))))` | `55/1442` | `(2703/2884, 2703/2884)` | `2703/2884` | 6 | `2758/4491` (0.614117) |
| `conv(1/2; A1(A1(B1(A2(B2(L2_0(Bourgain_2017)))))), P(1, 0)(A1(A1(B1(A2(B2(L2_0(Bourgain_2017))))))))` | `19/253` | `(3673/4048, 3673/4048)` | `3673/4048` | 7 | `75/128` (0.585938) |
| `conv(1/2; A1(A1(B1(B2(A1(L2_0(Bourgain_2017)))))), P(1, 0)(A1(A1(B1(B2(A1(L2_0(Bourgain_2017))))))))` | `19/211` | `(3043/3376, 3043/3376)` | `3043/3376` | 7 | `213/368` (0.578804) |
| `conv(1/2; A1(B1(A2(B2(L2_0(Bourgain_2017))))), P(1, 0)(A1(B1(A2(B2(L2_0(Bourgain_2017)))))))` | `38/215` | `(1497/1720, 1497/1720)` | `1497/1720` | 6 | `1649/3036` (0.543149) |
| `conv(1/2; A1(B1(B2(A1(L2_0(Bourgain_2017))))), P(1, 0)(A1(B1(B2(A1(L2_0(Bourgain_2017)))))))` | `38/173` | `(1203/1384, 1203/1384)` | `1203/1384` | 6 | `1355/2532` (0.535150) |
| `conv(1/2; B1(A2(B1(B2(A1(L2_0(Bourgain_2017)))))), P(1, 0)(B1(A2(B1(B2(A1(L2_0(Bourgain_2017))))))))` | `359/692` | `(1203/1384, 1203/1384)` | `1203/1384` | 7 | `1562/3153` (0.495401) |
| `conv(1/2; B1(A2(B2(L2_0(Bourgain_2017)))), P(1, 0)(B1(A2(B2(L2_0(Bourgain_2017))))))` | `76/139` | `(485/556, 485/556)` | `485/556` | 5 | `637/1290` (0.493798) |
| `conv(1/2; B1(B2(A1(A1(B2(L2_0(Bourgain_2017)))))), P(1, 0)(B1(B2(A1(A1(B2(L2_0(Bourgain_2017))))))))` | `485/666` | `(67/74, 67/74)` | `67/74` | 7 | `1691/3453` (0.489719) |
| `conv(1/2; B1(B2(A1(A1(L2_0(Bourgain_2017))))), P(1, 0)(B1(B2(A1(A1(L2_0(Bourgain_2017)))))))` | `359/414` | `(131/138, 131/138)` | `131/138` | 6 | `1145/2319` (0.493747) |
| `conv(1/2; B1(B2(A1(A1(A1(L2_0(Bourgain_2017)))))), P(1, 0)(B1(B2(A1(A1(A1(L2_0(Bourgain_2017))))))))` | `393/427` | `(1653/1708, 1653/1708)` | `1653/1708` | 7 | `813/1640` (0.495732) |
| `B1(B2(trivial_2d))` | `1` | `(1, 1)` | `1` | 2 | `1/2` (0.500000) |

## 4. Dirichlet Divisor Problem $\Delta$ Milestone Audit

| Milestone | Year | Exact $\Delta$ | Decimal | Status | Method |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Dirichlet_1849` | 1849 | `1/2` | 0.50000000 | `unconditional` | Hyperbola method |
| `Voronoi_1903` | 1903 | `1/3` | 0.33333333 | `unconditional` | Voronoi summation / 1D B(0,1) |
| `van_der_Corput_1922` | 1922 | `33/100` | 0.33000000 | `unconditional` | Weyl-van der Corput exponential sums |
| `van_der_Corput_1928` | 1928 | `27/82` | 0.32926829 | `unconditional` | Higher-order van der Corput |
| `Kolesnik_1969` | 1969 | `12/37` | 0.32432432 | `unconditional` | 2D exponential sums |
| `Kolesnik_1982` | 1982 | `35/108` | 0.32407407 | `unconditional` | 2D exponential sums (Heath-Brown-Kolesnik) |
| `Kolesnik_1985` | 1985 | `139/429` | 0.32400932 | `unconditional` | 2D exponential sums |
| `Iwaniec_Mozzochi_1988` | 1988 | `7/22` | 0.31818182 | `unconditional` | Bombieri-Iwaniec 2D double large sieve |
| `Huxley_1993_div` | 1993 | `23/73` | 0.31506849 | `unconditional` | Huxley discrete Hardy-Littlewood method |
| `Huxley_2003_div` | 2003 | `131/416` | 0.31490385 | `unconditional` | Huxley exponential sums & lattice points III (unconditional record) |
| `Bourgain_Watt_2017_withdrawn` | 2017 | `517/1648` | 0.31371359 | `withdrawn_2023` | Decoupling + Bombieri-Iwaniec (WITHDRAWN July 2023 due to gap in (3.9)->(3.11)) |
| `Hardy_Conjecture` | 1916 | `1/4` | 0.25000000 | `conjectural` | Conjectural lower bound Omega(x^{1/4}) |

## 5. Piltz Divisor Problem $\Delta_k$ Frontier ($k = 2 \dots 16$)

| $k$ | Conjectural $(k-1)/(2k)$ | Landau $(k-1)/(k+1)$ | Best Proved $\Delta_k$ | Decimal | Lindelöf $\Delta_k$ | Provenance |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2 | `1/4` (0.2500) | `1/3` | `131/416` | 0.314904 | `1/4` | Huxley_2003_div (2D benchmark; 1D hull gives 93/283) |
| 3 | `1/3` (0.3333) | `1/2` | `43/96` | 0.447917 | `1/3` | Kolesnik_1981_Piltz3 (2D tuple hull gives 1691/3453) |
| 4 | `3/8` (0.3750) | `3/5` | `1/2` | 0.500000 | `1/2` | Hardy_Littlewood_1922 |
| 5 | `2/5` (0.4000) | `2/3` | `5/9` | 0.555556 | `1/2` | Perron_Holder_4th_12th_moments |
| 6 | `5/12` (0.4167) | `5/7` | `3/5` | 0.600000 | `1/2` | Perron_Holder_4th_12th_moments |
| 7 | `3/7` (0.4286) | `3/4` | `7/11` | 0.636364 | `1/2` | Perron_Holder_4th_12th_moments |
| 8 | `7/16` (0.4375) | `7/9` | `2/3` | 0.666667 | `1/2` | Perron_Holder_4th_12th_moments |
| 9 | `4/9` (0.4444) | `4/5` | `9/13` | 0.692308 | `1/2` | Perron_Holder_4th_12th_moments |
| 10 | `9/20` (0.4500) | `9/11` | `5/7` | 0.714286 | `1/2` | Perron_Holder_4th_12th_moments |
| 11 | `5/11` (0.4545) | `5/6` | `11/15` | 0.733333 | `1/2` | Perron_Holder_4th_12th_moments |
| 12 | `11/24` (0.4583) | `11/13` | `3/4` | 0.750000 | `1/2` | Perron_Holder_4th_12th_moments |
| 13 | `6/13` (0.4615) | `6/7` | `139/181` | 0.767956 | `1/2` | Perron_12th_moment+mu(13/84) |
| 14 | `13/28` (0.4643) | `13/15` | `76/97` | 0.783505 | `1/2` | Perron_12th_moment+mu(13/84) |
| 15 | `7/15` (0.4667) | `7/8` | `55/69` | 0.797101 | `1/2` | Perron_12th_moment+mu(13/84) |
| 16 | `15/32` (0.4688) | `15/17` | `89/110` | 0.809091 | `1/2` | Perron_12th_moment+mu(13/84) |
