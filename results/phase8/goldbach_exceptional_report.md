# Phase 8 Workstream 4: Goldbach Exceptional Set $E(X) \ll X^\Delta$ Lab Report

## 1. Z3 Zero-Density $\to$ Goldbach Exceptional Set Regimes

Formal Z3 `Optimize` minimization of the Goldbach exceptional-set exponent $\Delta^*$ in $E(X) \ll X^\Delta$ across historical and conditional zero-density regimes:

| Regime | Optimal $\Delta^*$ | Zero-Density $A$ | Feasible | Binding Constraints |
| --- | ---: | ---: | :---: | --- |
| `Montgomery_Vaughan_1975` | `0.9900` | `3.00` | `True` | [axiom] major_theta <= 1/100; [axiom] minor_saving <= major_theta; [axiom] Delta >= 1 - minor_saving (+1 more) |
| `Li_2000` | `0.9140` | `2.40` | `True` | [axiom] major_theta <= 7/125; [axiom] sieve_gain <= 3/100; [axiom] minor_saving <= major_theta + sieve_gain (+1 more) |
| `Lu_2010` | `0.8790` | `2.40` | `True` | [axiom] major_theta <= 81/1000; [axiom] sieve_gain <= 1/25; [axiom] minor_saving <= major_theta + sieve_gain (+1 more) |
| `Pintz_2018_2023` | `0.7200` | `2.40` | `True` | [axiom] A >= 12/5; [axiom] major_theta <= 1/5; [axiom] dh_repulsion <= 2/25 (+2 more) |
| `Density_Hypothesis` | `0.5000` | `2.00` | `True` | [axiom] major_theta <= 1/2; [axiom] minor_saving <= major_theta; [axiom] Delta >= 1 - minor_saving |
| `GRH` | `0.0000` | `2.00` | `True` | [axiom] Delta >= 0; [axiom] major_theta <= 1; [axiom] minor_saving <= major_theta (+1 more) |

### Sensitivity & UNSAT Core Diagnostics (`Pintz_2018_2023`)

- **Without Deuring–Heilbronn repulsion (`dh_repulsion == 0`)**: feasible=`True`, minimal $\Delta^*$ degrades from `0.7200` to `0.8000`.
- **Claiming $\Delta \le 0.70$ under Pintz axioms**: feasible=`False`, UNSAT core (6 constraints): `[claim] Delta <= 7/10 ; [axiom] minor_saving <= major_theta + dh_repulsion - (A - 12/5) * (1/4) ; [axiom] A >= 12/5 ; [axiom] Delta >= 1 - minor_saving ; [axiom] major_theta <= 1/5 ; [axiom] dh_repulsion <= 2/25`.

## 2. Exact Zero-Padded FFT Binary Goldbach Circle-Method Lab

- **Horizon**: $X = 16,384$, FFT size $N = 65,536$ ($N = 2^{\lceil \log_2(2X+2) \rceil}$, zero circular wrap-around).
- **Major Arcs**: $\mathfrak{M}(Q=12, \Delta=8.0)$, frequency measure = `0.7568%`.
- **Hardy–Littlewood Twin-Prime Constant**: $2 C_2 = 1.3203246909$.
- **Roughness cutoff for Selberg parity models**: $z = 11$.

| Model | Primes in Support | Max Parseval Error | Exceptional $2n \in [4,X]$ | Bulk Exceptional $[X/2,X]$ | Mean-Sq Minor Error | RMS Minor Error | Major / HL Ratio | Total / HL Ratio | Corr($R_{2,\mathfrak{M}}$, HL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `von_mangoldt` | `1,900` | `1.82e-11` | `0` | `0` | `2,246,613.9` | `1,498.9` | `0.9984` | `0.9985` | `0.9847` |
| `parity_even` | `0` | `2.18e-11` | `241` | `0` | `2,267,841.0` | `1,505.9` | `0.9614` | `0.9613` | `0.9807` |
| `parity_odd` | `1,896` | `2.55e-11` | `9` | `0` | `1,973,144.1` | `1,404.7` | `1.0293` | `1.0298` | `0.9812` |
| `pretentious_chi` | `962` | `1.09e-11` | `579` | `330` | `2,761,254.8` | `1,661.7` | `0.2500` | `0.2501` | `0.5867` |

### Key Findings

- EXACT PARSEVAL MATCH: max |R_2^FFT(2n) - R_2^direct(2n)| = 1.819e-11 on FFT size N=65536 (X=16384).
- ZERO EMPIRICAL EXCEPTIONS: von_mangoldt has 0 exceptional even integers in [4, 16384] (total/HL ratio = 0.9985).
- MAJOR-ARC DOMINANCE (Q=12, delta=8.0, measure=0.7568%): von_mangoldt major/HL ratio = 0.9984, Pearson corr(R_2,M, S_Goldbach*2n) = 0.9847.
- MEAN-SQUARE MINOR-ARC ERROR: (1/(X/2)) sum |R_2,m(2n)|^2 = 2246613.86 (RMS = 1498.87 vs mean HL main term 16387.12).
- PARITY-EVEN GOLDBACH ILLUSION: zero-prime parity_even (z=11, primes=0) achieves major/HL ratio = 0.9614 (0.963x of von_mangoldt) with major-arc Pearson corr = 0.9807, proving Goldbach major arcs cannot distinguish true primes from 1 + lambda(n).
- PRETENTIOUS SIEGEL-ZERO TWIST (mod 5): major/HL ratio = 0.2500, total/HL ratio = 0.2501, exceptional count = 579.
