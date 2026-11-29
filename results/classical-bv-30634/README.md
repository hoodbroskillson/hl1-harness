# Three primes within 30,634 using classical Bombieri–Vinogradov

The explicit trial at \(k=3409\) gives the computer-assisted bound \(H_2\le30{,}634\). This means infinitely many intervals of that span contain three consecutive primes. The previous local certificate gave 33,810. The new span is 3,176 smaller and remains 10,790 above the 19,844 target. Optimality and priority are open in this assessment.

## Run the certificate

From the repository root, run the following command. Python 3.12 and python-flint 0.8.0 were used for verification.

~~~sh
uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py
~~~

The script recomputes the sieve integrals with outward enclosures and checks that the supplied offsets are distinct, ordered and admissible. The expected final lines include a quotient lower bound above **8.0000705745** and **Verified H_2 <= 30634**. The checker, exact parameters and offsets are local files. Only the setup of the Python environment requires package access. [Checker](certificate.py) · [Witness](witness.json) · [Offsets](tuple-3409.txt)

## What changed

The trial allocates different weights according to the sum of the sieve coordinates and the size of the largest coordinate. It uses 146 radial bins and 24 bins for the maximum. Its support extends to \(1+9/2048\), and the numerator is integrated only where the other coordinates sum to at most \(1-9/2048\). Part (i) of Polymath8b's Theorem 26 applies with prime distribution at levels strictly below \(1/2\), available from classical Bombieri–Vinogradov. The strict numerical margin is ample for taking such a level sufficiently close to \(1/2\). [Derivation and numerical error accounting](PROOF.md) · [Polymath8b](https://link.springer.com/article/10.1186/s40687-014-0012-7)

The tuple was contributed to the MIT table under the name **xfxie** in 2016. Its first offset is zero and its last is 30,634. The proof uses the tuple's verified admissibility and span. The numerical witness and checker were developed in this experiment. [Original tuple](https://math.mit.edu/~primegaps/tuples/admissible_3409_30634.txt) · [MIT catalogue](https://math.mit.edu/~primegaps/)

## Cross-checks and the benchmark

* A separate nonperiodic lattice convolution on mesh \(2^{-16}\) estimated the winning quotient at **8.0000793862**. It computes maximum-category masses by tracking whether a coordinate enters each new band. This floating-point calculation serves as a diagnostic. The lower bound comes from the Arb certificate.
* Two exactly integrable small-dimensional trials test the signed height differences and both sides of the box transitions. Run them with the same FLINT environment using `python selftest.py`.
* In the original standard-simplex, full-tuple method, Polymath's upper bound on the sieve score and known exact small-tuple diameters force any certificate of this type to have span **at least 20,232**. The short calculation in the proof uses three externally established optimal diameters. Run `python barrier.py` to reproduce the numerical comparison. The argument leaves enlarged-support and pair-penalty methods open.
* At the benchmark's 2,305 offsets, the scaled-simplex upper bound for the winning enlargement is **7.78024** (rounded upwards), below the required 8. Any enlargement that could reach 8 at that dimension must exceed 0.0327649. I searched larger enlargements, including \(1/16,\ 1/8,\ 1/4,\ 1/2,\ 3/4\). None gave a certified crossing. At \(1/16\) some floating-point eigenvalue estimates even exceeded the analytic upper bound. A separate positive convolution showed the apparent gains vanished. The claimed 19,844 result uses a stronger distribution estimate and a penalty for seven long pairs. [Benchmark preprint, §§11–12](https://hexagonmath.org/pdf/2610.00419v2)

The certificate is a computer-assisted calculation with a written reduction to a published theorem. Independent mathematical review remains open.

## Repeat the search or the separate check

Run the optional scripts from this certificate directory. They use NumPy and SciPy. The versions used here were NumPy 2.5.5 and SciPy 1.18.1. The optional residue search also uses SymPy 1.14.0.

~~~sh
python make_trial.py 3409 candidate.json
python certificate.py candidate.json
python crosscheck.py witness.json --bits 16
~~~

The search solves a finite generalized eigenvalue problem in floating point and rounds the trial heights to integers. The distributed witness fixes all heights. Verification is independent of eigensolver behavior.
