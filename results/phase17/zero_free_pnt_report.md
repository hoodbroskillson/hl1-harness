# Phase 17 Track 27: Zero-Free Region & Explicit PNT Error ANTEDB+ Cascade Report

## 1. Exact Rational Literature Zero-Free Region Axiom Base

| Axiom | Family | Exact Constant | Decimal | Year | Conditional | Citation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Rosser_Schoenfeld_1962_VP` | `VP` | `9645908801/1000000000` | 9.645909 | 1962 | `False` | J. B. Rosser & L. Schoenfeld (1962), Illinois J. Math. 6, 64-94 (R = 9.645908801) |
| `Kadiri_2005_VP` | `VP` | `569693/100000` | 5.696930 | 2005 | `False` | H. Kadiri (2005), Acta Arith. 117, 303-339 (R = 5.69693) |
| `Mossinghoff_Trudgian_2015_VP` | `VP` | `1393353/250000` | 5.573412 | 2015 | `False` | M. J. Mossinghoff & T. S. Trudgian (2015), J. Number Theory 157, 329-349 (R = 5.573412) |
| `Mossinghoff_Trudgian_Yang_2024_VP` | `VP` | `5558691/1000000` | 5.558691 | 2024 | `False` | M. J. Mossinghoff, T. S. Trudgian & A. Yang (2024), arXiv:2212.06867 (R = 5.558691) |
| `Littlewood_1922` | `Littlewood` | `1/100` | 0.010000 | 1922 | `False` | J. E. Littlewood (1922), Bull. Soc. Math. France 50, 99-108 (asymptotic c log log t / log t) |
| `Ford_2002_KV` | `KV` | `2877/50` | 57.540000 | 2002 | `False` | K. Ford (2002), Proc. London Math. Soc. (3) 85, 565-633 (C_KV = 57.54) |
| `Ford_2022_KV` | `KV` | `55241/1000` | 55.241000 | 2022 | `False` | K. Ford (2022), J. Number Theory 232, 336-352 (C_KV = 55.241) |
| `Riemann_Hypothesis` | `RH` | `1/2` | 0.500000 | 1859 | `True` | B. Riemann (1859), conditional zero-free region sigma > 1/2 |

## 2. Outward-Rounded `mpmath.iv` (50-dps) KV vs VP Crossover Heights $T^*$

Solving $\eta_{\mathrm{KV}}(T^*) = \eta_{\mathrm{VP}}(T^*) \iff \frac{\log T^*}{\log \log T^*} = (C_{\mathrm{KV}} / R)^3$:

| VP Axiom | KV Axiom | $(C_{\mathrm{KV}}/R)^3$ | $\log T^*$ Interval | $\log_{10} T^*$ Interval | PNT $\log_{10} x^*$ | Below/Above |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Mossinghoff_Trudgian_Yang_2024_VP` | `Ford_2022_KV` | 981.4473 | `[8928.196606, 8928.196606]` | `[3877.4665, 3877.4665]` | `1.9244e+08` | `True` / `True` |
| `Mossinghoff_Trudgian_Yang_2024_VP` | `Ford_2002_KV` | 1109.1543 | `[10242.236273, 10242.236273]` | `[4448.1467, 4448.1467]` | `2.5325e+08` | `True` / `True` |
| `Mossinghoff_Trudgian_2015_VP` | `Ford_2002_KV` | 1100.3887 | `[10151.500528, 10151.500528]` | `[4408.7407, 4408.7407]` | `2.4944e+08` | `True` / `True` |
| `Rosser_Schoenfeld_1962_VP` | `Ford_2022_KV` | 187.8258 | `[1354.438188, 1354.438188]` | `[588.2250, 588.2250]` | `7.6850e+06` | `True` / `True` |

## 3. Outward-Rounded `mpmath.iv` Explicit PNT Error Envelopes $|\psi(x) - x| / x$

Using world-record VP (`Mossinghoff_Trudgian_Yang_2024_VP`, $R = 5.558691$), KV (`Ford_2022_KV`, $C_{\mathrm{KV}} = 55.241$), and RH (`Schoenfeld 1976`):

| $\log_{10} x$ | VP Decay $E_{\mathrm{VP}}$ | KV Decay $E_{\mathrm{KV}}$ | VP $\log_{10}(\text{err}) \le$ | KV $\log_{10}(\text{err}) \le$ | RH $\log_{10}(\text{err}) \le$ | Best Uncond. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^{10}$ | `[2.0353, 2.0353]` | `[1.0565, 1.0565]` | `1.0067` | `2.5492` | `-3.6758` | `VP` |
| $10^{20}$ | `[2.8783, 2.8783]` | `[1.2293, 1.2293]` | `1.0921` | `2.9257` | `-8.0737` | `VP` |
| $10^{30}$ | `[3.5252, 3.5252]` | `[1.4137, 1.4137]` | `1.0753` | `3.1098` | `-12.7216` | `VP` |
| $10^{50}$ | `[4.5510, 4.5510]` | `[1.7463, 1.7463]` | `0.9626` | `3.2981` | `-22.2779` | `VP` |
| $10^{75}$ | `[5.5738, 5.5738]` | `[2.1027, 2.1027]` | `0.7825` | `3.4075` | `-34.4257` | `VP` |
| $10^{100}$ | `[6.4361, 6.4361]` | `[2.4150, 2.4150]` | `0.5955` | `3.4593` | `-46.6758` | `VP` |
| $10^{1000}$ | `[20.3527, 20.3527]` | `[8.0895, 8.0895]` | `-3.9485` | `2.4949` | `-494.6758` | `VP` |
| $10^{10000}$ | `[64.3608, 64.3608]` | `[29.2608, 29.2608]` | `-21.5609` | `-5.1997` | `-4992.6758` | `VP` |
| $10^{100000}$ | `[203.5268, 203.5268]` | `[109.0690, 109.0690]` | `-80.5000` | `-38.3600` | `-49990.6758` | `VP` |
| $10^{250000000}$ | `[10176.3394, 10176.3394]` | `[10411.2323, 10411.2323]` | `-4406.5405` | `-4507.4358` | `-124999983.8799` | `KV` |

## 4. Z3 Exact Rational Monotonicity & Optimality Audit

- **VP Universal Monotonicity ($R_1 < R_2 \implies \eta_1 > \eta_2$)**: `PASS`
- **KV Universal Monotonicity ($C_1 < C_2 \implies \eta_1 > \eta_2$)**: `PASS`
- **Unique Minimal Unconditional VP Record**: `Mossinghoff_Trudgian_Yang_2024_VP` (`PASS`)
- **Unique Minimal Unconditional KV Record**: `Ford_2022_KV` (`PASS`)
- **Impossible $R \le 0$ Refuted (UNSAT)**: `PASS`
- **Impossible $\eta > 1/2$ Refuted (UNSAT)**: `PASS`
- **Sub-Crossover KV > VP Claim Refuted (UNSAT)**: `PASS`
