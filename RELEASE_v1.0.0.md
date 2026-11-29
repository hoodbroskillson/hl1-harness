# `hl1-harness` v1.0.0 Release Notes & Publication Package

**Release Date:** 2026-11-29  
**License:** MIT (`LICENSE`)  
**Citation Metadata:** `CITATION.cff` (CFF 1.2.0 — ready for GitHub "Cite this repository", Zenodo DOI minting, and arXiv ancillary archival)  
**Architecture Index:** `ARCHITECTURE.md` (all modules across Phases 1–15 indexed by mathematical layer)

---

## Highlights of `v1.0.0`

`hl1-harness v1.0.0` consolidates 15 phases of computer-verified analytic number theory infrastructure into a single reproducible, CI-verified release spanning four verification tiers: **zero-Mathlib Core Lean 4** (`Init`-only, zero `sorry`/`axiom`/`native_decide`), **outward-rounded FLINT/Arb & `mpmath.iv` interval arithmetic**, **exact rational `Fraction` primal/dual LP certification**, and **Z3 formal SMT checking**.

### 1. Unconditional Classical Bombieri–Vinogradov ($\theta < 1/2$) Multi-Prime Gap Records
Using Polymath8b Theorem 26(i) on an $\varepsilon$-enlarged simplex with 2D $(\max t_i, \sum t_i)$ periodized-DFT outward-rounded enclosures and bit-packed asymmetric Sutherland residue-avoidance sieving:

- **$H_2 \le 30{,}628$** ($k = 3{,}408$, $M_{3408, 9/2048} \ge 8.00000874 > 8$) — tightening our flagship standalone FLINT/Arb + Core Lean 4 certificate **$H_2 \le 30{,}634$** ($k = 3{,}409$, $M_{3409, 9/2048} \ge 8.0000705745 > 8$).
- **$H_3 \le 2{,}652{,}034$** ($k = 198{,}500$, $M_{k,\varepsilon} \ge 12.000992 > 12$; **9.35x smaller** than Polymath8b's `24,797,814`).
- **$H_4 \le 218{,}198{,}956$** ($k = 11{,}150{,}000$, $M_{k,\varepsilon} \ge 16.001460 > 16$; **6.56x smaller** than Polymath8b).
- **$H_5 \le 14{,}732{,}257{,}215$** ($k = 620{,}000{,}000$, $M_{k,\varepsilon} \ge 20.001219 > 20$; **~6x smaller** than Polymath8b).

### 2. Formal Standard-Simplex Barriers & Conditional Frontier
- **$H_2 \le 20{,}232$ & $H_2 \le 10{,}000$ Barriers:** Proved that any standard-simplex full-tuple deduction for $H_2$ requires $k \ge 2{,}973$ ($\text{diam} \ge 20{,}232$), and that crossing $10{,}000$ forces $k_{\max}(10{,}000) = 1{,}498$ and $\theta_{\min}^{\text{std}}(10{,}000) \ge 0.546689$ (ruling out standard-simplex full-tuple proofs under both classical BV `0.50` and Stadlmann `0.525`).
- **Certified $H_2 < 10{,}000$ Crossing:** $H_2 \le 9{,}996$ ($k = 1{,}223$) at $\theta^* = 0.571444$.
- **Elliott–Halberstam ($\theta < 1$) Frontier:** $H_2 \le 276$ ($k = 54$), plus standard-simplex tilted Berry–Esseen layer-cake bounds for $H_2 \dots H_5$.

### 3. Guth–Maynard (2024) Zero-Density Cascade & 4D/5D Certified Harman LP
- **Exact Rational Zero-Density ANTEDB+ (`zero_density_antedb.py`):** Encodes Ingham (1940), Huxley (1972), Bourgain (2000), Heath-Brown (1979), and Guth–Maynard (2024, `arXiv:2405.20552`) in exact `Fraction` arithmetic, proving $A_{\max}: 12/5 \to 30/13$, $\theta_{\text{ZD}}: 7/12 \to 17/30$, and almost-all short intervals $\theta_{\text{aa}}: 1/6 \to 2/15$.
- **5D Adaptive Buchstab Octree (`harman_5d_adaptive.py`):** Achieves $1.34 \times 10^{-7}$ recursion accuracy with **774x cell savings** over uniform 5D grids.
- **Dual-Guided Column-Generation Harman LP (`harman_colgen_lp.py`, `certified_harman_lp.py`):** Exact `Fraction` Farkas primal/dual verification for Baker–Harman–Pintz (`0.525`), Chen's $p + 2 = P_2$, and Twin Primes parity-barrier honesty (`certified_net_hi < 0`).

### 4. Zero-Mathlib Core Lean 4 Formalization Suite
All standalone `.lean` certificates compile cleanly with stock `leanprover/lean4:stable` (`Init`-only) in CI:
- `results/phase12/lean_3409/admissible_k3409_d30634.lean` (admissibility of flagship $k = 3{,}409, d = 30{,}634$ tuple)
- `results/phase12/lean_3409/lp_dual_certificate.lean` (`lp_weak_duality` and `farkas_primal_infeasible`)
- `results/phase13/lean_h2_barrier/long_pair_lemma.lean` (`long_pair_indicator_bound`)
- `results/phase14/lean_harman/buchstab_packing_soundness.lean` (inductive Buchstab packing soundness)
- `results/phase6/lean_tuples/*.lean` and `results/phase6/lean_gaps/*.lean` (20+ admissible tuple & gap certificates)

---

## Reproducibility Matrix

Every claim in `paper/main.tex` and this release can be independently re-verified from a clean checkout using the commands below:

| Claim / Component | Verification Engine | Reproduction Command | Approx. Runtime | Primary Artifact |
| :--- | :--- | :--- | :---: | :--- |
| Flagship $H_2 \le 30{,}634$ ($k=3{,}409$) | FLINT/Arb (`python-flint==0.8.0`) | `uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py` | ~15 s | `results/classical-bv-30634/witness.json` |
| FLINT/Arb self-tests & `20,232` barrier | FLINT/Arb (`python-flint==0.8.0`) | `uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/selftest.py && uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/barrier.py` | ~10 s | `results/classical-bv-30634/PROOF.md` |
| $H_2 \le 30{,}628$, $H_2 < 10{,}000$ barrier, $H_3 \le 2{,}652{,}034$, EH $H_2 \le 276$ | `mpmath.iv` + `uint64` Sutherland | `uv run pytest -k "phase13" -v` | ~45 s | `results/phase13/h2_kaioken_push_report.md` |
| $H_3, H_4, H_5$ 2D enlarged-simplex & 4D Harman LP | `mpmath.iv` + `Fraction` LP | `uv run pytest -k "phase12" -v` | ~30 s | `results/phase12/arb_h3_h4_h5_certificates.md` |
| Guth–Maynard `30/13 -> 17/30`, 5D octree, ColGen LP, Buchstab Lean audit | `Fraction` + `mpmath.iv` + Z3 | `uv run pytest -k "phase14" -v` | ~25 s | `results/phase14/bhp_0525_assault_report.md` |
| Full Python, `mpmath.iv`, and Z3 regression suite | `pytest` (Phases 1–15) | `uv run pytest -v` | ~3–5 min | `tests/` |
| Core Lean 4 certificates (all standalone `.lean` files) | `leanprover/lean4:stable` | `find results -name "*.lean" -print0 \| xargs -0 -n 1 -P "$(nproc)" lean` | ~60 s | `results/**/lean_*/*.lean` |
| Release package & architecture index check | `pytest` | `uv run pytest tests/test_phase15_release_pkg.py -v` | < 2 s | `ARCHITECTURE.md`, `CITATION.cff` |
| Preprint PDF build (`paper/main.tex`) | `pdflatex` / `latexmk` | `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=paper/build paper/main.tex` | ~5 s | `paper/main.tex` |

---

## LaTeX Paper Build Snippet for CI

Add the following job to `.github/workflows/verify.yml` to compile `paper/main.tex` in CI on every push/PR and publish the compiled PDF as a workflow artifact:

```yaml
  paper-latex-build:
    name: Build arXiv Preprint PDF (paper/main.tex)
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Compile paper/main.tex with latexmk
        uses: xu-cheng/latex-action@v3
        with:
          root_file: paper/main.tex
          working_directory: .
          args: -pdf -interaction=nonstopmode -halt-on-error -outdir=paper/build

      - name: Verify PDF output exists and is non-empty
        run: test -s paper/build/main.pdf

      - name: Upload compiled preprint PDF artifact
        uses: actions/upload-artifact@v4
        with:
          name: hl1-harness-preprint-pdf
          path: paper/build/main.pdf
          retention-days: 30
```

---

## Zenodo & arXiv Archival Checklist

1. Tag release `v1.0.0` on `main` once all CI jobs (`python-verify`, `lean4-verify`, `flint-arb-verify`, `paper-latex-build`) pass.
2. Enable GitHub–Zenodo integration to mint a persistent DOI directly from `CITATION.cff`.
3. Upload `paper/main.tex` together with `results/classical-bv-30634/` ancillary files (`certificate.py`, `tuple-3409.txt`, `witness.json`) to arXiv (`math.NT`).
