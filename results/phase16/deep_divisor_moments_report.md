# Phase 16 Track 12: Deep Higher-Dimensional Divisor & Zeta Moments Report

## 1. Executive Summary (Exact Rational Provenance & Z3 Verification)

- **1D Exponent-Pair Hull (depth 8)**: `408` distinct pairs, `18` Pareto vertices, replay: `PASS`, Z3 extremality: `PASS`
- **2D Exponent-Tuple Hull (depth 6)**: `3196` canonical tuples, `19` lower-hull vertices, replay: `PASS`, Z3 extremality: `PASS`
- **3D Exponent-Tuple Hull (depth 6)**: `10739` canonical tuples, `17` lower-hull vertices, replay: `PASS`, Z3 extremality: `PASS`
- **Riemann Zeta Critical-Line Growth $\mu(1/2)$**: `13/84` (0.15476190) from `Bourgain_2017` (Z3 LP verified: `True`)
- **Dirichlet Divisor $\Delta_2$**:
  - Rigorous unconditional 2D benchmark (**Huxley_2003_div**): `131/416` (0.31490385) — Bourgain–Watt (2017, `517/1648`) remains strictly excluded as `withdrawn_2023`.
  - Depth-8 1D Pareto-hull optimum (Z3 Charnes-Cooper: `True`): `93/283` (0.32862191) from `BAA(Bourgain_2017)`
- **3-Fold Piltz Divisor $\Delta_3$**:
  - Depth-6 2D non-degenerate tuple optimum on $f(m,n) = x/(mn)$ (Z3 Charnes-Cooper: `True`): `1691/3453` (0.48971908) from `conv(1/2; B1(B2(A1(A1(B2(L2_0(Bourgain_2017)))))), P(1, 0)(B1(B2(A1(A1(B2(L2_0(Bourgain_2017))))))))` (strictly breaks Landau `1/2`!)
  - Unconditional benchmark (**Kolesnik_1981_Piltz3**): `43/96` (0.44791667)
- **4-Fold Piltz Divisor $\Delta_4$**:
  - Depth-6 3D non-degenerate tuple optimum on $f(n_1,n_2,n_3) = x/(n_1 n_2 n_3)$ (Z3 Charnes-Cooper: `True`): `4481/7604` (0.58929511) from `conv(2/3; conv(1/2; B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017)))))))))` (strictly breaks Landau `3/5 = 0.6` purely via 3D A/B processes!)
  - Perron + Ingham 4th-moment benchmark: `1/2` (0.50000000)
- **Zeta Power Moments $M(A)$**: Z3 continuity & convexity audit `PASS` (Ingham $M(4)=1$, Heath-Brown $M(12)=2$, Ivić $M(178/13)=29/13$, Bourgain slope $13/84$).

## 2. Exact Rational Piecewise-Convex Zeta Moment Envelope $M(A)$

| Range of $A$ | Slope | Intercept | Source |
| :---: | :---: | :---: | :--- |
| $[0, 4]$ | `0` (0.000000) | `1` | `Ingham_1926_4th_moment` |
| $[4, 12]$ | `1/8` (0.125000) | `1/2` | `HeathBrown_1978_12th_Holder` |
| $[12, 178/13]$ | `3/22` (0.136364) | `4/11` | `Ivic_1980_Thm8_3` |
| $[178/13, \infty]$ | `13/84` (0.154762) | `61/546` | `Ivic_1980+Bourgain_mu(13/84)` |

## 3. Unified $k$-th Zeta Moment $M(k)$ & Piltz Divisor $\Delta_k$ Frontier ($k = 2 \dots 20$)

| $k$ | $M(k)$ | $M(k)$ Decimal | Conjectural $\Delta_k$ | Landau $(k-1)/(k+1)$ | Best Proved $\Delta_k$ | Decimal | Lindelöf | Provenance |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2 | `1` | 1.000000 | `1/4` | `1/3` | `131/416` | 0.314904 | `1/4` | Huxley_2003_div (1D depth-8: 93/283) |
| 3 | `1` | 1.000000 | `1/3` | `1/2` | `43/96` | 0.447917 | `1/3` | Kolesnik_1981_Piltz3 (2D depth-6: 1691/3453) |
| 4 | `1` | 1.000000 | `3/8` | `3/5` | `1/2` | 0.500000 | `1/2` | Perron(Ingham_1926_4th_moment) (3D depth-6: 4481/7604) |
| 5 | `9/8` | 1.125000 | `2/5` | `2/3` | `5/9` | 0.555556 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 6 | `5/4` | 1.250000 | `5/12` | `5/7` | `3/5` | 0.600000 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 7 | `11/8` | 1.375000 | `3/7` | `3/4` | `7/11` | 0.636364 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 8 | `3/2` | 1.500000 | `7/16` | `7/9` | `2/3` | 0.666667 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 9 | `13/8` | 1.625000 | `4/9` | `4/5` | `9/13` | 0.692308 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 10 | `7/4` | 1.750000 | `9/20` | `9/11` | `5/7` | 0.714286 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 11 | `15/8` | 1.875000 | `5/11` | `5/6` | `11/15` | 0.733333 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 12 | `2` | 2.000000 | `11/24` | `11/13` | `3/4` | 0.750000 | `1/2` | Perron(HeathBrown_1978_12th_Holder) |
| 13 | `47/22` | 2.136364 | `6/13` | `6/7` | `36/47` | 0.765957 | `1/2` | Perron(Ivic_1980_Thm8_3) |
| 14 | `622/273` | 2.278388 | `13/28` | `13/15` | `971/1244` | 0.780547 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 15 | `2657/1092` | 2.433150 | `7/15` | `7/8` | `2111/2657` | 0.794505 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 16 | `471/182` | 2.587912 | `15/32` | `15/17` | `380/471` | 0.806794 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 17 | `2995/1092` | 2.742674 | `8/17` | `8/9` | `2449/2995` | 0.817696 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 18 | `113/39` | 2.897436 | `17/36` | `17/19` | `187/226` | 0.827434 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 19 | `1111/364` | 3.052198 | `9/19` | `9/10` | `929/1111` | 0.836184 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |
| 20 | `1751/546` | 3.206960 | `19/40` | `19/21` | `1478/1751` | 0.844089 | `1/2` | Perron(Ivic_1980+Bourgain_mu(13/84)) |

## 4. Deep 3D Exponent-Tuple Lower Convex Hull (Depth 6, $f = x/(n_1 n_2 n_3)$)

| Derivation Word | $p$ | $\bar{q}$ | Depth | $\Delta_4 \le (p+3\bar{q})/(4p+4)$ |
| :--- | :---: | :---: | :---: | :---: |
| `trivial_3d` | `0` | `1` | 0 | `3/4` (0.750000) |
| `conv(2/3; conv(1/2; A1(A1(A1(A1(A1(A1(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(A1(A1(A1(A1(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(A1(A1(A1(A1(L3_0(Bourgain_2017)))))))))` | `13/7014` | `2329/2338` | 10 | `10487/14054` (0.746193) |
| `conv(2/3; conv(1/2; A1(A1(A1(A1(A1(L3_0(Bourgain_2017)))))), P(1, 2, 0)(A1(A1(A1(A1(A1(L3_0(Bourgain_2017)))))))), P(2, 0, 1)(A1(A1(A1(A1(A1(L3_0(Bourgain_2017))))))))` | `13/3494` | `5207/5241` | 9 | `10427/14028` (0.743299) |
| `conv(2/3; conv(1/2; A1(A1(A1(A1(A1(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(A1(A1(A1(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(A1(A1(A1(B2(L3_0(Bourgain_2017)))))))))` | `55/6098` | `9029/9147` | 10 | `18113/24612` (0.735942) |
| `conv(2/3; conv(1/2; A1(A1(A1(A1(B3(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(A1(A1(B3(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(A1(A1(B3(B2(L3_0(Bourgain_2017)))))))))` | `97/4254` | `12455/12762` | 10 | `3138/4351` (0.721214) |
| `conv(2/3; conv(1/2; A1(A1(A1(B3(A1(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(A1(B3(A1(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(A1(B3(A1(B2(L3_0(Bourgain_2017)))))))))` | `97/2470` | `4787/4940` | 10 | `14555/20536` (0.708755) |
| `conv(2/3; conv(1/2; A1(A1(A1(B3(B2(L3_0(Bourgain_2017)))))), P(1, 2, 0)(A1(A1(A1(B3(B2(L3_0(Bourgain_2017)))))))), P(2, 0, 1)(A1(A1(A1(B3(B2(L3_0(Bourgain_2017))))))))` | `97/2030` | `28/29` | 9 | `5977/8508` (0.702515) |
| `conv(2/3; conv(1/2; A1(A1(B1(A2(B3(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(B1(A2(B3(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(B1(A2(B3(B2(L3_0(Bourgain_2017)))))))))` | `59/716` | `8243/8592` | 10 | `8479/12400` (0.683790) |
| `conv(2/3; conv(1/2; A1(A1(B1(B3(A2(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(A1(B1(B3(A2(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(A1(B1(B3(A2(B2(L3_0(Bourgain_2017)))))))))` | `291/2858` | `4106/4287` | 10 | `8503/12596` (0.675056) |
| `conv(2/3; conv(1/2; A1(B1(B3(A2(B3(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(A1(B1(B3(A2(B3(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(A1(B1(B3(A2(B3(B2(L3_0(Bourgain_2017)))))))))` | `333/1390` | `4057/4170` | 10 | `2195/3446` (0.636970) |
| `conv(2/3; conv(1/2; B2(A1(B1(B3(A2(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(B2(A1(B1(B3(A2(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(B2(A1(B1(B3(A2(B2(L3_0(Bourgain_2017)))))))))` | `721/1138` | `3773/3414` | 10 | `2247/3718` (0.604357) |
| `conv(2/3; conv(1/2; B1(B3(A2(B3(B2(L3_0(Bourgain_2017)))))), P(1, 2, 0)(B1(B3(A2(B3(B2(L3_0(Bourgain_2017)))))))), P(2, 0, 1)(B1(B3(A2(B3(B2(L3_0(Bourgain_2017))))))))` | `333/362` | `653/543` | 9 | `1639/2780` (0.589568) |
| `conv(2/3; conv(1/2; B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(B1(B2(A3(B3(A1(B2(L3_0(Bourgain_2017)))))))))` | `957/944` | `881/708` | 10 | `4481/7604` (0.589295) |
| `conv(2/3; conv(1/2; B1(B2(B3(A1(A1(B2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(B1(B2(B3(A1(A1(B2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(B1(B2(B3(A1(A1(B2(L3_0(Bourgain_2017)))))))))` | `409/333` | `1345/999` | 10 | `877/1484` (0.590970) |
| `conv(2/3; conv(1/2; B1(B2(B3(A1(A2(L3_0(Bourgain_2017)))))), P(1, 2, 0)(B1(B2(B3(A1(A2(L3_0(Bourgain_2017)))))))), P(2, 0, 1)(B1(B2(B3(A1(A2(L3_0(Bourgain_2017))))))))` | `283/207` | `883/621` | 9 | `583/980` (0.594898) |
| `conv(2/3; conv(1/2; B1(B2(B3(A1(A1(A2(L3_0(Bourgain_2017))))))), P(1, 2, 0)(B1(B2(B3(A1(A1(A2(L3_0(Bourgain_2017))))))))), P(2, 0, 1)(B1(B2(B3(A1(A1(A2(L3_0(Bourgain_2017)))))))))` | `1213/854` | `620/427` | 10 | `4933/8268` (0.596638) |
| `B3(B2(B1(trivial_3d)))` | `3/2` | `3/2` | 3 | `3/5` (0.600000) |
