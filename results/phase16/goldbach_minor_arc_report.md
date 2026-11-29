# Phase 16 Track 13: Unified Goldbach Minor-Arc + Exact Large-Value Report

Couples `zero_density_antedb.py` (exact `Fraction` + Z3 zero-density bridge), `bhp_exact_large_values.py` (exact piecewise large-value exponents `HUX` / `GM` / `LVC`), and `circle_method.py` (zero-padded FFT major/minor-arc Parseval energy + `1 +/- lambda` parity audits).

---

## 1. Exact Rational Goldbach Exceptional-Set Exponents ($E(X) \ll X^{\delta_G}$)

| Regime | $A_{\max}$ | Peak $\sigma^*$ | $\theta_{\mathrm{ZD}}$ | Minor Saving | $\delta_G$ (Exact) | $\delta_G$ (Float) | Z3 Verified | Unconditional for Goldbach? |
|:---|:---:|:---:|:---:|:---:|:---:|---:|:---:|:---:|
| `Huxley (1972) / Pintz (2018-2023)` | `12/5` | `3/4` | `7/12` | `7/25` | **`18/25`** | `0.720000` | `True` | YES |
| `Guth-Maynard (2024) [Conditional on L-function Transfer]` | `30/13` | `7/10` | `17/30` | `43/130` | **`87/130`** | `0.669231` | `True` | **NO (Conditional on $L$-function transfer)** |
| `Density Hypothesis (Conditional Ceiling)` | `2` | `1/2` | `1/2` | `1/2` | **`1/2`** | `0.500000` | `True` | NO (Conditional on DH) |

- **Huxley/Pintz $\to$ Guth–Maynard exact drop:** `18/25` $\to$ `87/130` (exact $\Delta\delta_G = -33/650 \approx -0.050769$, **explicitly flagged conditional on transferring Guth–Maynard's $A_{\max} = 30/13$ from $\zeta(s)$ to hybrid Dirichlet $L$-functions $N^*(\sigma, Q, T)$**).
- **Guth–Maynard $\to$ Density Hypothesis remaining gap:** `87/130` $\to$ `1/2` (exact $\Delta\delta_G = -11/65 \approx -0.169231$).

---

## 2. Exact Piecewise Large-Value Minor-Arc Exponent Grid (`bhp_exact_large_values.py`)

Exact rational $E(\sigma, \eta) = \log_T(R)$ for Dirichlet polynomials of length $N = T^\eta$ at value $V = N^\sigma$:

| $(\sigma, \eta)$ | $E_{\mathrm{HUX}}$ | $E_{\mathrm{GM}}$ | $E_{\mathrm{LVC}}$ | GM Saving ($E_{\mathrm{HUX}} - E_{\mathrm{GM}}$) | LVC Saving ($E_{\mathrm{GM}} - E_{\mathrm{LVC}}$) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `(7/10, 1)` | `3/5` | `3/5` | `3/5` | `0` | `0` |
| `(3/4, 2/3)` | `2/3` | `3/5` | `1/3` | `1/15` | `4/15` |
| `(3/4, 3/4)` | `5/8` | `11/20` | `3/8` | `3/40` | `7/40` |
| `(4/5, 1/2)` | `3/5` | `3/5` | `2/5` | `0` | `1/5` |
| `(4/5, 2/3)` | `7/15` | `7/15` | `4/15` | `0` | `1/5` |
| `(5/6, 1/2)` | `1/2` | `1/2` | `1/3` | `0` | `1/6` |

---

## 3. Binary Goldbach Major-Arc vs Minor-Arc Parseval Energy Decomposition (`circle_method.py`)

- **Horizon:** $X = 8,192$, zero-padded FFT size $N = 32,768$ (zero wrap-around).
- **Major Arcs:** $\mathfrak{M}(Q=12, \Delta=8.0)$, frequency measure = `1.5137%`.
- **Adversarial parameters:** rough cutoff $z = 9$, pretentious character modulus $q = 5$.

| Model | Primes | $L^2$ Minor Frac | $L^4$ Major Frac | $L^4$ Minor Frac | $L^4$ Parseval Err | Bulk Exc $[X/2,X]$ | RMS Minor | Major / HL | Corr($R_{2,\mathfrak{M}}$, HL) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `von_mangoldt` | `1,028` | `54.84%` | `99.24%` | `0.76%` | `0.00e+00` | `0` | `763.5` | `0.9954` | `0.9929` |
| `parity_even` | `0` | `64.80%` | `98.94%` | `1.06%` | `2.79e-16` | `0` | `939.9` | `0.8640` | `0.9867` |
| `parity_odd` | `1,024` | `52.85%` | `99.35%` | `0.65%` | `4.45e-16` | `0` | `769.5` | `1.0840` | `0.9891` |
| `pretentious_chi` | `522` | `63.01%` | `93.89%` | `6.11%` | `4.72e-16` | `138` | `833.7` | `0.2498` | `0.6678` |

---

## 4. Adversarial `1 +/- lambda` Parity Audit & Diagnostics

- **`parity_even` ($1 + \lambda$) zero-prime major-arc illusion confirmed:** `True` (primes=`0`, bulk exceptions=`0`, major/HL=`0.8640`, corr=`0.9867`, $L^4$ major-arc energy ratio vs primes=`1.0433`).
- **`parity_odd` ($1 - \lambda$) comparison:** major/HL=`1.0840`, $L^4$ major-arc energy ratio vs primes=`0.9854`.
- **Pretentious Siegel-zero twist ($\chi_{5}$) collapse confirmed:** `True` (major/HL=`0.2498`, bulk exceptions=`138`).

### Diagnostic Log

- EXACT PARSEVAL ENERGY CONSERVATION (X=8192, N=32768): von_mangoldt L2 err=4.47e-16, L4 err=0.00e+00, max pointwise err=2.18e-11.
- MAJOR vs MINOR ARC L4 ENERGY SPLIT (M(Q=12, delta=8.0), measure=1.514%): von_mangoldt major=99.24%, minor=0.76% (RMS minor=763.5 vs HL mean=8196.8).
- ADVERSARIAL 1+lambda PARITY ILLUSION: parity_even has 0 primes, 0 bulk exceptions, major/HL=0.8640, corr(R_2,M, HL)=0.9867, L4 major ratio vs primes=1.0433.
- ADVERSARIAL 1-lambda & PRETENTIOUS chi_5: parity_odd major/HL=1.0840 (L4 major ratio=0.9854); pretentious_chi collapses major/HL=0.2498 with 138 bulk exceptions.
