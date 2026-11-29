# Phase 17 Track 33: Thin-Set Primes Asymptotic Sieve & Bilinear Polytope Verifier

## 1. Z3 Asymptotic-Sieve & Parity-Breaking Audit

Vaughan / Heath-Brown identity coverage (`u + v <= theta_I`, `u >= alpha_min`, `1 - v <= alpha_max`) plus parity-breaking bilinear Type II (`alpha_min < 1/2 < alpha_max`):

| Regime | Polynomial | Density | $\theta_{\mathrm{I}}$ | Type II $[\alpha_{\min}, \alpha_{\max}]$ | Z3 Verdict | Slack / UNSAT Core |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `Friedlander_Iwaniec_1998` | $a^2 + b^4$ | $X^{3/4}$ | `3/4` | `[1/3, 2/3]` | **SAT (Parity Broken)** | slack = `1/12`, witness `(u=1/3, v=1/3)` |
| `Heath_Brown_2001` | $x^3 + 2y^3$ | $X^{2/3}$ | `2/3` | `[1/3, 2/3]` | **SAT (Parity Broken)** | slack = `0`, witness `(u=1/3, v=1/3)` |
| `Landau_n2_plus_1` | $n^2 + 1$ | $X^{1/2}$ | `1/2` | `[1/2, 1/2]` | **UNSAT (Parity Blocked)** | UNSAT core: `param_alpha_min, parity_break_lower` |

## 2. Deterministic Empirical Prime Counts vs Exact Asymptotics ($X = 200{,}000$)

- Outward-rounded 50-dps `mpmath.iv` Friedlander–Iwaniec constant: $\kappa_{\mathrm{FI}} = \frac{4}{\pi} \frac{\Gamma(1/4)^2}{6\sqrt{2\pi}} \in [1.112835788899, 1.112835788899]$.

| Thin Set | Polynomial | Density | Exact Prime Count ($\le 200{,}000$) | $\kappa$ | Asymptotic $\kappa X^{\eta}/\log X$ | Ratio (`Actual / Asymp`) |
| :--- | :-: | :-: | --: | --: | --: | --: |
| `Friedlander_Iwaniec_1998` | $a^2 + b^4$ | $X^{3/4}$ | **984** | `1.112836` | `862.2` | `1.1412` |
| `Heath_Brown_2001` | $x^3 + 2y^3$ | $X^{2/3}$ | **294** | `0.885314` | `248.1` | `1.1852` |
| `Landau_n2_plus_1` | $n^2 + 1$ | $X^{1/2}$ | **64** | `1.371597` | `50.3` | `1.2735` |

## 3. Z3 Formal Verification Summary

- `fi_1998_breaks_parity_sat`: **PASS**
- `hb_2001_breaks_parity_sat`: **PASS**
- `landau_n2_plus_1_unsat_barrier`: **PASS**
- `universal_zero_type_ii_parity_barrier`: **PASS**
- `all_verified`: **PASS**
