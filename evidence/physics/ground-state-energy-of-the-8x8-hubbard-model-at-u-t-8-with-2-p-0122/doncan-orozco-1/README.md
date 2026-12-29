# Certified upper bound for the 8x8 Hubbard model (U/t = 8, 28 + 28 electrons)

**Result.** `eps_0 <= -0.7137` per site (the program prints about -0.71383; the claim leaves room for the dependence of the search on the machine). The lower end, -1.58211, is the elementary bound granted by the
problem; nothing new is claimed about it. This is a one-sided improvement. It does not settle the problem (target width 1e-3).

The best upper end in the pull requests open on 2026-12-28 was -0.713435 (#377839). The best open lower end is also there (-0.803493).

`run.py` has two parts. An untrusted search (density matrix renormalisation group, DMRG) produces a matrix product state in
floating point. The function `certify` then bounds the energy of an exactly defined trial state near that output. Only
`certify`, the functions it calls and the last lines of `main` matter for the proof.

## 1. Trial state

Sites are `(y, x)`, `0 <= y, x < 8`. The *near half* is rows 0..3, with site `(y, x)` numbered `k = 8y + x`, `0 <= k < 32`. The *far half* is
rows 7..4: its site `k' = 32 + k` is `(7 - y, x)`. The reflection `R` exchanges `k` and `k'`. It maps the torus to itself. The middle bonds
join `(3, x)` and `(4, x)`, the *seam* bonds join `(0, x)` and `(7, x)`; both kinds join a site to its reflection.

Fermions are ordered `0..31, 32..63` (Jordan-Wigner). `|0>, |s> = c+_s|0>, |2> = c+_up c+_dn|0>` are the local states, with (particle number,
spin) = (0,0), (1,1/2), (2,0). The Clebsch-Gordan coefficients are `C(j m, k q | j' m')`.

*Near half.* A sector is `r = (N, J)`. Given an orthonormal family `|l a m>` for the first `k` sites (`a` a multiplet index), put

    |r b M> = sum_{l,s,a,m,m_s} A_k[l,s,r]_{ab} C(l m, s m_s | r M) |l a m> |s m_s>.

It is again orthonormal if the matrix `A_k[.,.,r]`, stacked over `(l, s)`, has orthonormal columns for every `r`. The program holds floating-point
matrices that are almost isometric. **The trial state uses their exact polar factors** (`A (A^T A)^(-1/2)` in each sector `r`). The same
tensors, in the far half's own order, give the family `|r b M>'` there.

*Middle.* With real matrices `C_r` and `rbar = (56 - N, J)`,

    |psi> = sum_r sum_{b,b',M} (C_r)_{bb'} C(J M, J -M | 0 0) |r b M> |rbar b' -M>'.

This is a spin singlet with 56 electrons, so it lies in the sector `N_up = N_dn = 28`. Its squared norm is exactly `sum_r |C_r|_F^2`.
The program makes `C_rbar = C_r^T` hold exactly in floating point.

**Lemma 1.** `R|psi> = |psi>`. *Proof.* Exchanging the halves permutes two groups of `N` and `56 - N` creation operators, which gives
`(-1)^(N(56-N)) = (-1)^N`. Exchanging the two spins in `C(J M, J -M|0 0)` gives `(-1)^(2J)`. Since `2J = N mod 2`, the product is 1, and
the coefficient matrix goes to its transpose, `C_r^T = C_rbar`. QED

*Gates.* For `x` in `{0, 2, 4, 6}` let `h_x = -sum_s (c+_{(0,x)s} c_{(7,x)s} + h.c.)`, `u_x` = the sum of the two double occupancies of these two sites,
`K_x = [h_x, u_x]/2` and `G_x = exp(theta K_x)`, `theta = 0.178` (the double). `K_x` is real antisymmetric with half-integer entries, and `K_x^3 = -K_x`
is checked exactly, so `G_x = 1 + sin(theta) K_x + (1 - cos(theta)) K_x^2` is orthogonal. It is spin-rotation invariant, conserves the
particle number and commutes with `R`. The trial state is `|Psi> = G|psi>`, `G = G_0 G_2 G_4 G_6`. It has the norm of `|psi>`, so

    64 eps_0 <= E := <psi|G^T H G|psi> / <psi|psi>.      (variational principle in the 28 + 28 sector)

## 2. Splitting the energy

The terms of `H` that touch no dressed site commute with `G` and are taken in `|psi>`. No two dressed columns are neighbours, so each of the
other terms meets one gate only. By Lemma 1 and `RG = GR`, a term inside the far half has the same expectation as its mirror image. Hence `E <psi|psi>` is
the sum of

1. twice the expectation of `H_near`: hopping on near-half bonds and `8 n_up n_dn` on near-half sites, without dressed sites;
2. the 8 middle bonds, and the seam bonds of columns 1, 3, 5, 7;
3. for each dressed `x`: `G_x^T (8 u_x + h_x) G_x`, and `2 G_x^T h_{x,j} G_x` for `j = (0, x+1), (0, x-1), (1, x)`, where `h_{x,j}` is the hopping
   between `(0, x)` and `j`.

## 3. Operators on a half

*Unit operators.* For local states `s, s'` of spins `j, j'`, the unit tensor operator of rank `K` has the matrix elements
`<s' m'|t_q|s m> = C(j m, K q | j' m')`. There are ten of them (`B1` in the program) and together they span the 16 matrices of a site. An
operator that changes `N` by an odd number carries the parity of its own site and of all later sites ("string form").
On a half, a tensor operator is stored by its reduced blocks: `<r' b' M'|T_Q|r b M> = C(J M, K Q|J' M') T[r', r]_{b'b}`.

*Adding a site.* `[T x t]^K_Q = sum C(K1 q1, k q2|K Q) T_{q1} t_{q2}` has the reduced blocks

    T'[r', r] = sum_{l,s,l',s'} c A[l',s',r']^T T[l',l] A[l,s,r],

where the number `c` (`gco`) is the finite sum of products of five Clebsch-Gordan coefficients obtained by inserting the definitions,
times the parity sign. By the Wigner-Eckart theorem it does not depend on the magnetic quantum numbers at which it is evaluated.

*Joining the halves.* With `B_Q` a string-form operator of the far half, the far factor of an odd term is (parity of the far half) `B_Q^T`, and of an even term `B_Q^T`.
(A near odd operator in string form contains the near parity that the Jordan-Wigner order requires.) Then

    <psi| sum_Q W_Q x B_Q^(T) |psi> = sum_{r,r'} (+-) b(J',J,K) tr( C_{r'}^T W[r',r] C_r B[rbar, rbar'] ),

with `b` (`bco`) again a finite sum of Clebsch-Gordan coefficients and the sign `(-1)^(N of rbar')` for odd terms.
Hopping between `i` and its mirror image is `-(X + X^T)` with `X = sum_s S_i,s x (parity) S_i',s^T`, where `S = c+ x parity`.

*Dressed terms.* The operators of item 3 act on two or three sites, that is, on 16- or 64-dimensional spaces, and are written down as explicit
matrices. `dec` expands them in the products (near unit operator, or coupled pair of near unit operators) x (far unit operator). These
products are mutually orthogonal, so the coefficients are quotients of trace inner products. **The Frobenius norm of the remainder
is computed and added to the error**, so the expansion need not be believed to be complete. Terms that lower `N` in the near half are the
transposes of those that raise it (the matrix is real symmetric). They are not computed: the raising terms count twice.
Near operators that belong to the same far operator are added up before they are carried to the middle. The far projector on `n = 0` is written as
`1 - E_1 - E_2`, and the part with the far identity is one scalar operator `Z` of the near half for all columns.

## 4. Error propagation

Floating point is IEEE double with unit roundoff `u = 2^-53` and `gam(k) = k u/(1 - k u)`. The matrix products are assumed to satisfy the standard bound for
conventional multiplication (any order of summation, with or without fused operations): `|fl(XY) - XY| <= gam(n) |X||Y|` entrywise (Higham, *Accuracy and Stability of
Numerical Algorithms*, ch. 3). Consequently a triple product errs by at most `gam(n + n' + few) |X|_F |Y|_F |Z|_F` in Frobenius norm. The program uses 500 for "few", which
also covers the additions of the blocks and the scalar factors.

*Norm.* For a tensor operator let `|T|^2 = || sum_Q T_Q T_Q^+ ||`, the squared norm of the row `(T_Q)_Q`. Four facts are used.

- (a) `|T|^2 <= sum over blocks of |T[r',r]|_F^2`, because `sum_{Q,M} C(J M, K Q|J' M')C(J M, K Q|J'' M'') = delta`. A scalar operator is block diagonal, so the maximum over the blocks is enough.
- (b) Compression by an isometry `V` does not increase it: the row of `V^T T_Q V` is `V^T (T_Q)_Q (1 x V)`. For the same reason, replacing `V` by `V~` with
  `|V~ - V| <= d` changes the compressed operator by at most `(2d + d^2)|T|`.
- (c) `|[T x t]^K| <= |T||t|`, by unitarity of the Clebsch-Gordan matrix, and `|t| = 1` for a unit operator. `|S_i| <= sqrt 2`, since `sum_s c+_s c_s <= 2`.
- (d) `|<psi| sum_Q W_Q x B_Q^T |psi>| <= |W||B||psi|^2`, by the Cauchy-Schwarz inequality.

*Isometries.* If `f` is the Frobenius norm of `A^T A - 1` in a sector, the singular values of `A` satisfy `|s - 1| <= |s^2 - 1| <= f`, so `A` is within `f` of its polar
factor. `polish` returns the largest `f` over the sectors, including rounding, as `d`.

*Recursion.* Every operator has a bound `bd` for its exact norm and a bound `er` for the norm of (computed - exact). Adding a site gives

    er' = er + (2d + d^2)(bd + er) + (rounding of this step, from (a)),

and coupling to another site adds the errors of the summands times the moduli of the coefficients, by (c). Errors are therefore added, not multiplied, from site to site: this is where the exact isometries matter.
`H_near` is treated in the same way in operator norm, with `|H_near| <= 8 (sites) + 2 (bonds)` and `|sum_s (Q_s c_s + h.c.)| <= 2 sqrt 2 |Q|`.

*Recoupling numbers.* Every Clebsch-Gordan coefficient is the square root of a rational number computed exactly, so its relative error is at most `2^-52`. For each sum of products,
`checked` verifies `(number of terms + 20) 2^-52 (sum of moduli) (factor) < 1e-12`; `CERR = 1e-12` enters every step, multiplied by the norms.

*Small matrices.* The explicit 16x16 and 64x64 matrices have entries of modulus at most 32 and are obtained with fewer than ten products. `1e-10` is allowed for each of the 16 dressed terms;
their rounding errors, of the order of 1e-15 per entry, are far below it (measured: remainder below 1e-15, asymmetry about 1e-16).

*Middle.* Rounding of the traces is bounded with the Frobenius norms of the factors, and the operator errors enter through (d). The norm of `|psi>` is a sum of squares, with `gam` of the number of entries.
The Frobenius norms inside the error terms are themselves computed in floating point; their relative errors (below 1e-10) are covered by the allowance of 500 in `gam`, by the factors 1.01 and by `CERR`.
The program stops if any bound is not finite.

In the runs made, the total error bound was 1.4e-6 to 4.7e-6 per site; it is computed in every run and included in the printed bound. The final sum is converted to an exact fraction and rounded up to a multiple of 1e-6.

## 5. The search (not part of the proof)

One-site DMRG with full spin symmetry for the open cylinder (periodic in x, without the seam bonds), with reflection symmetry between the halves, up to
2200 multiplets on a bond. New directions come from a random sample of the image of the state under the hopping operators. The start is a state with 90 multiplets, stored with 8 bits per number.
It came from the same code: several random starts were compared and the best was kept. On ARM Linux the program selects an OpenBLAS kernel (`CORTEXA53`), for speed only.
The size is limited by the 600 s allowed: the program took 479 s in the official container on an Apple M1 laptop, and about 50 s of CPU time outside it.
If the machine is slower still, sweeps are skipped; the bound printed is then still proved but weaker, possibly weaker than the claim.

## 6. Checks

- Small lattices, compared with explicit state vectors in the full Fock space (`G` applied with a sparse exponential, `H` as a sparse matrix; code independent of the reduced
  operators): 3x2, 4x2 and 2x4 sites, with up to two dressed columns. The difference was at most 1e-14, below the certified error in every case.
- The DMRG energies agree with exact diagonalisation for 3x2, 4x2 and 2x4 sites.
- A separate program, written by a reviewing model (Claude Fable), builds the state vector of section 1, the gates and the Hamiltonian with its own Clebsch-Gordan coefficients and without use of the reflection symmetry
  (it takes the tensors and the site labels from `run.py`). It
  agreed with `certify` to about 1e-14 on lattices up to 6x4, 4x6 and 3x6, and on the 8x8 torus with 2 + 2 electrons and all four gates. The error bound also held when the orthonormalisation in `polish` was weakened on purpose (defects 3e-7 to 7e-3).
- Plausibility only: the upper end is above the simulation value of about -0.767 for larger lattices at this doping (arXiv:1701.00054) and above the best open lower bound, -0.803493.

## 7. Prior work and credit

- The layout of the trial state, a reflection-symmetric matrix product state on the width-8 cylinder with gates `exp(theta [h, u]/2)` across the one remaining seam, is that of
  pull request #377839 (laurilehtinen), which used two gates and proved -0.713435. That work in turn builds on #356371 (jjoshua2) and #371140 (chelindos-eng). Their README files were read;
  none of their code or numerical data is used here. New here: four gates, the operator bookkeeping of sections 3 and 4, and a better converged state.
- S. R. White, Phys. Rev. Lett. 69, 2863 (1992), DMRG. I. P. McCulloch and M. Gulacsi, Europhys. Lett. 57, 852 (2002), non-abelian symmetries.
- J. P. F. LeBlanc et al., arXiv:1505.02290; B.-X. Zheng et al., arXiv:1701.00054, reference energies.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, SIAM, 2002.

## 8. Not claimed

No new lower bound, no estimate of the ground-state energy, no statement about its order (stripes or pairing), and no claim that the DMRG has converged.

Made with Claude (Claude Code, model claude-opus-5-6).
