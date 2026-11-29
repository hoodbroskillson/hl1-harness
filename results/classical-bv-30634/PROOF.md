# A classical Bombieri–Vinogradov certificate for three primes

## Sieve theorem

Write \(H_2=\liminf_{n\to\infty}(p_{n+2}-p_n)\). The proof uses part (i) of Polymath8b's epsilon-enlarged simplex theorem. Put \(R=1+\epsilon,\ r=1-\epsilon\). For a real symmetric trial \(F\) supported on \(t_i\ge0,\ \sum t_i\le R\), define

\[
I=\int F^2,\qquad J=\int_{\sum_{i<k}t_i\le r}
       \left(\int_0^\infty F(t_1,\ldots,t_{k-1},t)\,dt\right)^2 dt_1\cdots dt_{k-1}.
\]

If \(kJ/I>8\), take \(\theta<1/2\) sufficiently close to \(1/2\) that \(kJ/I>4/\theta\). Classical Bombieri–Vinogradov supplies the distribution hypothesis at this \(\theta\), and \(1+\epsilon<1/\theta\) since \(\epsilon<1\). The theorem gives infinitely many translates of each admissible \(k\)-tuple containing at least three primes. The span of one such tuple therefore bounds \(H_2\). [Polymath8b, Theorem 26(i) in the journal version](https://link.springer.com/article/10.1186/s40687-014-0012-7)

## Trial function

Let \(g(t)=1/(1+At)+d/A\) on the interval from zero to the largest box cutoff \(B_*\). Multiply \(\prod_i g(t_i)\) by the nonnegative height specified for the cell containing \((\max t_i,\sum t_i)\). Outside the tabulated cells the height is zero. All cutoffs in the witness are exact rationals and all heights are integers. A common scaling of the heights cancels in the quotient. Endpoints of bins have measure zero.

For a cutoff \(b\) let \(C_b=\int_0^b g^2\), and write \(C=C_{B_*}\). For \(j\) coordinates the sum, restricted to all coordinates at most \(b\), has unnormalized measure

\[
\mu_{j,b}=(C_b/C)^j\,{\rm Law}(X_1+\cdots+X_j),\qquad
{\rm density}(X_i)=g^2\mathbf1_{[0,b]}/C_b .
\]

Subtracting the measure for the preceding cutoff isolates one maximum-coordinate category \(m\). Write this positive measure as \(\nu_{j,m}\). Its total mass can be less than one.

* For \(I/C^k\), integrate the squared cell height against \(\nu_{k,m}\) and sum over categories.
* For \(J/C^{k-1}\), fix the category of the remaining \(k-1\) coordinates and their sum \(s\). The inner coordinate integral times \(A\) is a nonnegative function \(V_m(s)\). Integrate \(V_m(s)^2\) against \(\nu_{k-1,m}\) on \(0\le s\le r\), sum, and divide by \(A^2\).

To compute \(V_m\), take mixed backward-from-the-upper-edge differences of the height table. Equivalently express the table as a linear combination of indicators \(\mathbf1_{\max t_i\le b}\mathbf1_{\sum t_i\le a}\), with coefficients \(c_{ba}\). Each indicator with \(b\) at least the upper limit of category \(m\) contributes

\[
c_{ba} U\big(\min(b,(a-s)_+)\big),\qquad U(x)=\log(1+Ax)+dx .
\]

This follows by integrating \(Ag(t)\) over exactly the allowed values of the last coordinate. Coefficients can be signed. The implementation propagates coefficient signs when forming interval bounds.

## Transform and error bounds

The checker periodizes the sum variables with period \(L\) from the witness. On a uniform cell of width \(h=L/N\), the Fourier coefficient at \(z=2\pi i n/L\) for the first cell is \((1-e^{-zh})/(zL)\). Multiplying by the transform of the sum and using a forward DFT gives all cell masses. The constant term is the measure's mass divided by \(N\). Conjugate modes give a real result. Integration for a single summand uses \(s=\log(1+At)\). The integrand for its normalized transform is entire:

\[
\phi_b(z)=\frac1{A C_b}\int_0^{\log(1+Ab)}
   [e^{-s}+2d/A+(d/A)^2e^s]\exp[(z/A)(e^s-1)]\,ds .
\]

The proof of the omitted-mode bounds uses monotonicity of \(g^2\), which holds for these nonnegative parameters. Write \(f=g^2/C_b\) on \([0,b]\). It is a mixture of uniforms on \([0,u]\) with mixing measure \(-uf'(u)\,du\) plus an atom of mass \(bf(b)\) at \(u=b\). This reproduces \(f(x)\) by integrating \(1/u\) over \(u\ge x\). On a block \(M<n\le2M\) put \(a=L/(\pi M)<b\). The modulus of each uniform transform is at most \(\min(1,a/u)\). Integrating this bound against the mixing measure gives exactly \(\rho=\int_0^a f(x)\,dx\), because \(\min(1,a/u)\) is the fraction of the interval \([0,u]\) lying below \(a\). Thus \(|\phi_b|\le\rho\) throughout the block. Upper bounds on the two sums \(\sum|\phi_b|^j/n\) and \(\sum n|\phi_b|^j\) for the block are \(\rho^j\) and \(2M^2\rho^j\). Integration by parts also gives \(|\phi_b(2\pi i n/L)|\le Lg(0)^2/(\pi C_b n)\). Once \(a=Lg(0)^2/(\pi C_b M)<1/2\), integrating the decreasing power functions bounds the infinite remainders by \(a^j/j\) and \(M^2a^j/(j-2)\). All applications have \(j>2\).

The first sum times \((2/\pi)(C_b/C)^j\) bounds the cell-mass truncation error. The second sum, including the explicitly computed modes, times \(4\pi(C_b/C)^j/L^2\) bounds the Lipschitz constant of the periodic density. Absolute convergence also justifies the Fourier operations. For the difference of two cutoff measures, the sum of their Lipschitz bounds is valid.

## Turning cell masses into a one-sided proof

Let \(f\) be the periodic density of a maximum category in the numerator, \(m_i\) its mass on cell \(i\), and \(K\) its Lipschitz bound. Write \(v_i\) for the unweighted cell average of \(V\) and \(\Delta_i\) for an upper bound on its oscillation. The pointwise inequality \(V^2\ge 2v_iV-v_i^2\) and the covariance bound for bounded random variables give

\[
\int_i f V^2 \ \ge\ m_i v_i^2 -\tfrac12 K h^2 |v_i|\Delta_i .
\]

Indeed, for a uniform point in the cell, \(|{\rm Cov}(f,V)|\le {\rm osc}(f){\rm osc}(V)/4\) by Cauchy–Schwarz and the range bound on variance. Here \({\rm osc}(f)\le Kh\). To enclose \(v_i\) use the antiderivative
\((x+1/A)\log(1+Ax)-x+dx^2/2\) of \(U\), and continue its integral linearly after each cutoff. Bound \(\Delta_i\) by summing the variations of the monotone clipped primitives times the absolute coefficients. The cutoffs are grid-aligned.

For the denominator, positive periodic masses directly give an upper bound on the unperiodized integral. For the numerator, the contribution from wrapped copies is at most \((\sup V_m)^2 (C_b/C)^j\mathbb E[e^{t S_j}]e^{-tL}\) for the chosen positive tilt \(t\), using the cumulative box \(b\) that contains category \(m\). This is Markov's inequality, since a nonnegative sum in any wrapped copy is at least \(L\). One may bound \(\sup V_m\) by the greatest accessible height times \(U(B_*)\).

Finally the code divides the lower numerator by the upper denominator and multiplies by \(k/(A^2 C)\) under the above normalizations. All transform integrations, transcendental operations and FFTs use FLINT/Arb balls. The cell sums use arbitrary-size integers after rounding endpoints outwards to a grid with denominator \(2^{68}\). The tuple check uses exact integer arithmetic and regenerates the primes up to \(k\). Primes larger than \(k\) automatically have an unused residue class.

## A limit of the original standard-simplex argument

Polymath8b's Corollary 37 gives \(M_k\le k\log(k)/(k-1)\) for the standard simplex. The right side increases since \(k-1>\log k\), and is below 8 at \(k=2972\). Any certificate using this criterion for three primes needs \(k\ge2973\). [Polymath8b, Corollary 37](https://link.springer.com/article/10.1186/s40687-014-0012-7)

The exact optimal admissible diameters for 251, 341, and 342 offsets are 1,644, 2,322, and 2,328. These are external optimality inputs. The MIT table marks them optimal, and Polymath8b records the known exact range through 342 in §10.2. A subset of an admissible set is admissible. In a sorted 2,973-tuple, chain six 341-point blocks, two 342-point blocks and one 251-point block, with adjacent blocks sharing their endpoint. They use \(6(340)+2(341)+250=2972\) consecutive differences. Their diameters sum to at least \(6(2322)+2(2328)+1644=20{,}232\). This obstructs a 19,844 certificate by the **standard-simplex full-tuple** deduction. Enlarged support and short subclusters of a wider tuple fall outside that argument. [MIT optimality table](https://math.mit.edu/~primegaps/) · [Polymath8b, §10.2](https://link.springer.com/article/10.1186/s40687-014-0012-7)

Scaling the outer simplex and dropping the inner restriction gives the further upper bound \(M_{k,\epsilon}\le(1+\epsilon)M_k\). At the benchmark preprint's \(k=2305\), attaining 8 therefore requires \(\epsilon>0.0327649\). The benchmark's own quoted lower endpoint is approximately 7.61992, coupled there to a prime-distribution factor larger than the classical \(1/4\) and a penalty for seven long pairs. Classical BV alone does not give that factor. [Kapila, §§11–12](https://hexagonmath.org/pdf/2610.00419v2)
