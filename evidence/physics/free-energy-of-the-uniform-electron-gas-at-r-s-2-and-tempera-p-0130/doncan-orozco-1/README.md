# A lower bound for the thermal electron gas from a Gaussian Hölder inequality on four scales

**Claim.** For the unpolarised electron gas at $r_s=2$, $T=T_F$, in the thermodynamic limit (Hartree per electron)

$$-0.8138\ \le\ f\ \le\ -0.5306 .$$

Only the lower end is a contribution. The upper end is the elementary bound that the problem statement allows for
one-sided claims. The relative width is far above 1%, so **the problem stays open**.

The best lower end proposed before, in the open pull request #392395, is $-0.81604325$. The gain is 0.0022 Ha.
(Better upper ends are proposed in other open pull requests, for example $-0.695925$ in #379442. They are not used here.)

**What is new.** All earlier lower bounds of this type integrate the auxiliary Gaussian field in one or two steps.
Here the step is written as a recursion that maps a periodic function of an angle to another one (section 3), so it can
be repeated any number of times. Four scales are used. Two facts make the recursion easy to certify: it preserves a lower
bound on the second derivative (Lemma 3), so node values on an angular grid control the whole function without any
Fourier or strip estimate; and it is convex in the variance (Lemma 4), so node values in space control whole cells.

**Prior work.** The plan of the proof (two time slices, imaginary fields, the determinant bounded by the distance of two
projections, the Gaussian Hölder inequality) is due to detochenko, #351723. The tangent argument with rank cutoffs is from
jjoshua2, #348678, and the retained cross term in it from green87945, #371637. Averaging chords and the use of Jensen's
inequality on shells follow Alex-Bouchet, #379790, and the graded charge profile follows flash631, #392395. These are open,
unreviewed proposals, so every step used is proved again below, and none of their numbers is an input. `run.py` was written
from scratch for this submission. It does not contain or call their code.

Made with Claude Code (model claude-opus-5-6).

## 1. Setting and reduction to a determinant

$k_B=1$, $n=3/(32\pi)$, $T=\frac12(3\pi^2n)^{2/3}$, $\beta=1/T$, torus of side $L$, $V=L^3=N/n$,
$\int_q=\int d^3q/(2\pi)^3$, $\hat a(q)=\int a(z)\cos(q\cdot z)\,d^3z$ for radial $a$. $o(V)$ is for $L\to\infty$.

**Charge profile.** Replace every point charge by an independent radial distribution: radius $Rt$ with distribution function
$F(t)=(1-\eta)t^3+\eta t^5$ on $[0,1]$. Its Fourier transform is $j(R|q|)$ with
$$j(x)=(1-\eta)\frac{3(\sin x-x\cos x)}{x^3}+\eta\,\frac{5((3x^2-6)\sin x+(6x-x^3)\cos x)}{x^5},$$
its mean square radius is $m_2=R^2(\frac35(1-\eta)+\frac57\eta)$, and by Newton's theorem the interaction of two concentric
copies is $J_0=\frac1R\int_0^1 t^{-1}d(F^2)=\frac1R(1+\int_0^1F^2t^{-2}dt)=\frac1R(1+\frac{(1-\eta)^2}5+\frac{2\eta(1-\eta)}7+\frac{\eta^2}9)$.
Let $D(z)$ be $1/|z|$ minus the interaction of two smeared charges at distance $|z|$. Newton's theorem gives $D\ge0$, with $D=0$
for $|z|\ge2R$, and $\hat D(q)=4\pi(1-j^2)/q^2$, so $\int D=4\pi m_2/3$.

The mean-zero periodic Coulomb potential is $\varphi=\varphi_1+\varphi_2$, where $\varphi_1$ has the Fourier coefficients
$4\pi j(Rq)^2/q^2$, $q\ne0$, and $\varphi_2=\sum_l D(\cdot+Ll)-4\pi m_2/(3V)$. With the Ewald constant
$\xi_L=\lim(\varphi(x)-1/|x|)$ we have $\varphi_1(0)=J_0+\xi_L+4\pi m_2/(3V)$. Dropping $\sum_lD\ge0$ in every pair and completing
the square in $\varphi_1$, the terms with $\xi_L$ cancel against the Ewald self energy $N\xi_L/2$ and
$$U\ \ge\ N E_R+V_1,\qquad E_R=-\frac{J_0}2-\frac{2\pi}3n\,m_2,\qquad
V_1=\frac1{2V}\sum_{0<|q|\le45}\frac{4\pi j(Rq)^2}{q^2}|\rho_q|^2,\quad \rho_q=\sum_je^{iq\cdot x_j}.$$
(Modes with $|q|>45$ are nonnegative and were dropped.)

**Two time slices.** For positive $X,Y$ and integer $m\ge1$, $\mathrm{Tr}(XY)^{2m}\le\mathrm{Tr}(X^2Y^2)^m$ (Lieb–Thirring, Araki).
So $\mathrm{Tr}(e^{-\beta\mathcal T/2^i}e^{-\beta V_1/2^i})^{2^i}$ does not increase in $i\ge1$, and by Trotter's formula
$\mathrm{Tr}\,e^{-\beta(\mathcal T+V_1)}\le\mathrm{Tr}(e^{-\beta\mathcal T/2}e^{-\beta V_1/2})^2=\iint|\mathcal E(x,x')|^2e^{-\frac\beta2(V_1(x)+V_1(x'))}dx\,dx'$.
This is nonnegative for every pair of spin numbers, so for $\mathfrak z=e^{\beta\mu}$ it is at most $\mathfrak z^{-N}$ times the grand
canonical sum with weights $\mathfrak z^{M_\uparrow+M_\downarrow}$.

**Fields.** Put $u_R(q)=2\pi\beta j(Rq)^2/q^2$ and $\rho^\pm=(\rho(x)\pm\rho(x'))/\sqrt2$. Then
$\frac\beta2(V_1(x)+V_1(x'))=\frac1{2V}\sum_qu_R(|\rho_q^+|^2+|\rho_q^-|^2)$. For any $0\le u_\pm\le u_R$ (zero for $|q|>45$) the exponential of
minus this is at most $\mathbb E\exp(i\sum_j\phi_1(x_j)+i\sum_j\phi_2(x_j'))$, where $\phi_{1,2}=(\phi_+\pm\phi_-)/\sqrt2$ and $\phi_\pm$ are independent
centred Gaussian fields with covariance $V^{-1}\sum_{q\ne0}u_\pm(q)\cos q\cdot(x-y)$. The sum over the particle number of each spin is a
Fredholm determinant $\mathcal D=\det(1+\mathfrak z\,e^{i\phi_1}Ee^{i\phi_2}E)$, $E=e^{\beta\Delta/4}$ (Cauchy–Binet; absolute convergence because $E$ is Hilbert–Schmidt). Both
spins give the same factor, and $|\mathbb E\mathcal D^2|\le\mathbb E|\mathcal D|^2$. Hence
$$\frac{F_N}N\ \ge\ E_R+\mu-\frac TN\log\mathbb E|\mathcal D|^2.\tag{1}$$

## 2. The determinant

$H=\sqrt{\mathfrak z}E$ is multiplication by $e^{-\beta(k^2/2-\mu)/2}$ in momentum space. Let $f=H^2/(1+H^2)$, $g=H/(1+H^2)=\sqrt{f(1-f)}$, with position kernels
$K_L,s_L$ on the torus and $K,s$ in the limit. For a radius $d$ let $g_d=g\,1_{|k|>d}$ with kernels $s_{d,L},s_d$. All these kernels are real and even. Write
$\alpha=\phi_1(y)+\phi_2(y+z)$ and $\alpha_i=\phi_i(y)-\phi_i(y+z)$.

**Lemma 1.** $|\mathcal D|^2=\det(1+H^2)^2\det(1-Q)$ with an operator $0\le Q\le1$ that satisfies
$$\mathrm{Tr}\,Q=W:=\iint\Big[2s_L(z)^2(1-\cos\alpha)+K_L(z)^2\sum_{i=1,2}(1-\cos\alpha_i)\Big]dy\,dz,$$
and whose decreasing eigenvalues $x_j$ satisfy, with $r_d=2\,\#\{|k|\le d\}$,
$$\sum_{j>r_d}x_j\ \le\ \sum_{|k|>d}(4f-2f^2)\ -\ 2\iint s_{d,L}(z)^2(1+\cos\alpha)\,dy\,dz.\tag{2}$$

*Proof.* Let $U_i=e^{i\phi_i/2}$, $A=U_2HU_1$; the transpose is $A^\top=\bar A^*=U_1HU_2$. By cyclicity $\mathcal D=\det(1+AA^\top)$. Put
$\mathcal R=(1+AA^*)^{-1/2}$, $J=(1+\bar A^*\bar A)^{-1/2}$. The isometry $V_A=\binom1{A^*}\mathcal R$ has as range the graph of $A^*$, and
$\binom{-\bar A}1J$ is an isometry onto the orthogonal complement of the graph of $\bar A^*$. Their overlap is
$\mathcal O=J(A^*-\bar A^*)\mathcal R$. Set $Q=\mathcal O^*\mathcal O$. Then $1-Q=V_A^*P_{\bar A}V_A$ with $P_{\bar A}=V_{\bar A}V_{\bar A}^*$, and
$V_A^*V_{\bar A}=\mathcal R(1+AA^\top)\bar{\mathcal R}$. Since $AA^*=U_2H^2U_2^*$, $\det\mathcal R^{2}=\det\bar{\mathcal R}^2=\det(1+H^2)^{-1}$, which gives the
determinant formula. $\mathrm{Tr}\,Q=\mathrm{Tr}P_A(1-P_{\bar A})$ is real and $P_{\bar A}=\bar P_A$, so it equals $\mathrm{Tr}P_{\bar A}(1-P_A)$, and the sum of the two is $\|P_A-\bar P_A\|_{HS}^2$. Hence $\mathrm{Tr}\,Q=\frac12\|P_A-\bar P_A\|_{HS}^2$, and the blocks of $P_A=V_AV_A^*$ are $U_2(1-f)U_2^*$, $U_2gU_1$, its adjoint, and
$U_1^*fU_1$. With $|e^{i\alpha/2}-e^{-i\alpha/2}|^2=2(1-\cos\alpha)$ this is $W$.

For (2) let $A_d=U_2H_dU_1$ with $H_d=H1_{|k|>d}$ and $\mathcal O_d=J(A_d^*-\bar A_d^*)\mathcal R$. $\mathcal O-\mathcal O_d$ has rank at most $r_d$, so
$\sum_{j>r_d}x_j\le\|\mathcal O_d\|_{HS}^2$. Here $\|JA_d^*\mathcal R\|_{HS}^2\le\mathrm{Tr}A_d^*\mathcal R^2A_d=\sum_{|k|>d}f$, and likewise for the conjugate term. Since
$\mathcal R^2A_d=U_2g_dU_1$ and $J^2\bar A_d^*=U_1g_dU_2$, the cross term is
$-2\Re\mathrm{Tr}(U_2^2g_dU_1^2g_d)=-2\iint s_{d,L}^2\cos\alpha$. Finally $V\int s_{d,L}^2=\sum_{|k|>d}f(1-f)$. ∎

**Tangents.** Take radii $d_1<\dots<d_m$, $r_i=r_{d_i}$, and slopes $1>t_1\ge\dots\ge t_m\ge t_{m+1}=0$. In $-\log\det(1-Q)=\sum_{p\ge1}\sum_jx_j^p/p$ keep $p\le10$. For $p\ge2$ use
$x^p/p\ge t^{p-1}x-\frac{p-1}pt^p$ with $t=t_i$ for $r_{i-1}<j\le r_i$ ($r_0=0$) and $t=0$ for $j>r_m$. Summation by parts and (2) give, with
$$\lambda=1+\sum_{p=2}^{10}t_1^{p-1},\quad \Delta_i=\sum_{p=2}^{10}(t_i^{p-1}-t_{i+1}^{p-1}),\quad
c=\sum_i\Big[\Delta_i\!\int_{|k|>d_i}\!\!(4f-2f^2)+\sum_{p=2}^{10}\tfrac{p-1}p(t_i^p-t_{i+1}^p)\frac{d_i^3}{3\pi^2}\Big]$$
(integrals $\int_k$),
$$-\log\det(1-Q)\ \ge\ \lambda W-cV+2\sum_i\Delta_i\iint s_{d_i,L}^2(1+\cos\alpha)-o(V).\tag{3}$$
$\lambda$ may be rounded down, and the $\Delta_i$ in the last term may be rounded down, because $W$ and the last integrals are nonnegative.

**Weights.** Let $a_s,a_K,w\ge0$ be bounded radial functions of $z$ with bounded support, $a_K=0$ for $|z|<0.05$, and
$$w\le\sum_i\Delta_is_{d_i}^2,\qquad a_s+w\le\lambda s^2,\qquad a_K\le\lambda K^2 .$$
On the supports $s_L,K_L,s_{d_i,L}$ converge uniformly to $s,K,s_{d_i}$ and $0\le1\pm\cos\le2$, so replacing the kernels costs $o(V)$ uniformly in the fields.
As $2w(1-\cos\alpha)+2w(1+\cos\alpha)=4w$,
$$-\log\det(1-Q)\ge\iint\Big[2a_s(z)(1-\cos\alpha)+a_K(z)\sum_i(1-\cos\alpha_i)\Big]dy\,dz-V\Big(c-4\!\int\!w\Big)-o(V).\tag{4}$$

## 3. The Gaussian average on several scales

There are three families of linear forms of the field, $X_s=\alpha$ and $X_{K,i}=\alpha_i$, indexed by $(y,z)$. For radial $b=(b_s,b_K)\ge0$ put
$$B_\pm(q)=2(\hat b_s(0)\pm\hat b_s(q))+2(\hat b_K(0)-\hat b_K(q)).$$
In the orthonormal Fourier modes $\hat\phi_\pm(q)$ one has
$\frac12\iint(2b_sX_s^2+b_K\sum_iX_{K,i}^2)=\frac12\sum_{q,\pm}B_\pm(q)|\hat\phi_\pm(q)|^2$. If $\phi_\pm$ has the covariance multiplier $C_\pm(q)$, and
$c_\pm(z)=\int_qC_\pm\cos q\cdot z$, the variances of $X_s,X_K$ are (in the limit $L\to\infty$)
$$v_s(z)=c_+(0)+c_-(0)+c_+(z)-c_-(z),\qquad v_K(z)=c_+(0)+c_-(0)-c_+(z)-c_-(z).$$

**Lemma 2** (Gaussian Hölder inequality; detochenko #351723, compare Chen–Dafnis–Paouris, Adv. Math. 280 (2015)). *Let $\phi$ be a centred Gaussian vector with invertible covariance $C$,
$X_i=\ell_i\cdot\phi$ with variances $v_i$, $c_i\ge0$ weights on a finite measure space, $g_i$ continuous and bounded below, uniformly in $i$; $v_i,1/v_i,c_i$ bounded. If $\int c_i(\ell_i\cdot x)^2/v_i\le x\cdot C^{-1}x$ for all $x$, then
$\mathbb E\exp\int c_ig_i(X_i)\le\exp\int c_i\log\mathbb Ee^{g_i(X_i)}$.*

*Proof.* By monotone convergence we may replace $g_i$ by $\min(g_i,m)$, so let the $g_i$ be bounded. Let $\phi_\tau=C^{1/2}B_\tau$ with Brownian motion $B$, $\mathcal U_i(\tau,x)=\mathbb Ee^{g_i(x+\sqrt{(1-\tau)v_i}\,\xi)}$, $\theta_i=\partial_x\log\mathcal U_i(\tau,\ell_i\cdot\phi_\tau)$. By Itô's formula the drift of
$\exp\int c_i\log\mathcal U_i(\tau,\ell_i\cdot\phi_\tau)$, divided by its value, is $\frac12(\ell\cdot C\ell-\int c_iv_i\theta_i^2)$ with $\ell=\int c_i\theta_i\ell_i$. By Cauchy–Schwarz and the hypothesis at $x=C\ell$,
$\ell\cdot C\ell=\int c_i\theta_i\,\ell_i\cdot C\ell\le(\int c_iv_i\theta_i^2)^{1/2}(\ell\cdot C\ell)^{1/2}$. So the drift is not positive, the process is a bounded supermartingale, and $\tau\to1$ gives the claim. ∎

**One step.** Suppose that the integrand is $\exp\iint[2\Phi_s(z,X_s)+\sum_i\Phi_K(z,X_{K,i})]$ with $\Phi_s,\Phi_K$ continuous, bounded, even and $2\pi$-periodic in the angle. Split off from the field an
independent part $\zeta$ with covariance multipliers $u_\pm=C_\pm/(1-C_\pm B_\pm)$, where $b\ge0$, $0<\delta<1$ and
$$C_\pm B_\pm\le1-\delta .\tag{5}$$
Multiplying the Gaussian weight of $\zeta$ by $\exp(-\frac12\sum B_\pm|\hat\zeta_\pm|^2)$ changes its covariance to $C_\pm$ and gives the factor
$\exp\frac12\sum_{q,\pm}\log(1-C_\pm B_\pm)$. The compensating factor $\exp(+\frac12\sum B|\hat\zeta|^2)$ is distributed over the forms. Lemma 2 is applied with $C$ and the weights
$2b_sv_s/(1-\delta)$ and $b_Kv_K/(1-\delta)$; its hypothesis is exactly (5). With $\Phi$ evaluated at the form of $\zeta$ plus the angle $t$ given by the remaining field, the result is again of the
same type, with $\Phi$ replaced by
$$\Phi^{\rm new}(z,t)=\frac{b\,v}{1-\delta}\log\int_{\mathbb R}\exp\Big\{-\frac{\delta\xi^2}2+\frac{1-\delta}{b\,v}\,\Phi(z,t+\sqrt v\,\xi)\Big\}\frac{d\xi}{\sqrt{2\pi}},\qquad b=b(z),\ v=v(z).\tag{6}$$
Where $b(z)=0$ use $\Phi^{\rm new}=\max_t\Phi$ instead (the form is estimated before the average). $\Phi^{\rm new}$ is again continuous, bounded, even and periodic.

Start with $\Phi_s^{(0)}=-a_s(1-\cos t)$, $\Phi_K^{(0)}=-a_K(1-\cos t)$ and do $\mathcal L$ steps with data $(\delta_\ell,b^{(\ell)},C^{(\ell)}_\pm)$ such that (5) holds for each $\ell$ and
$$\sum_{\ell=1}^{\mathcal L}\frac{C_\pm^{(\ell)}}{1-C_\pm^{(\ell)}B_\pm^{(\ell)}}\le u_R .\tag{7}$$
This left-hand side is the choice of $u_\pm$ in section 1. After the last step no field is left and $t=0$. So:

**Theorem.** With $P_0=\int_k\log(1+e^{-\beta(k^2/2-\mu)})$,
$$f\ \ge\ E_R+\mu-\frac{2T}nP_0-\frac Tn\Big[c-4\!\int\!w+\frac12\sum_\ell\int_q\sum_\pm\log(1-C^{(\ell)}_\pm B^{(\ell)}_\pm)+2\int\big(\Phi_s^{(\mathcal L)}(z,0)+\Phi_K^{(\mathcal L)}(z,0)\big)d^3z\Big].$$

*Limit.* All data are piecewise continuous, of bounded support, and independent of $L$, and $1-CB\ge\delta_\ell$, so the momentum sums divided by $V$ converge to the integrals. (Modes with $C=0$ are left out of the Gaussian vector.)
At each step $C$ is positive on an open shell, hence $v_s>0$ on the support, and $v_K>0$ on the support because $|z|\ge0.05$ there; the finite-volume variances converge uniformly on the support. (6) is
continuous in $v>0$ and in $\Phi$ (uniform norm), so the finite-volume exponents divided by $V$ converge. With (1), (4) and $\log\det(1+H^2)^2/V\to2P_0$ this proves the theorem. ∎

## 4. Bounds for the recursion

On a cell $r_j\le|z|\le r_{j+1}$ let $a$ be affine and $b=\bar b\,a$ with a constant $\bar b$. Then $\Phi^{(\ell)}=a(z)\,\varphi^{(\ell)}(z,t)$, and (6) reads
$\varphi^{\rm new}(t)=\frac{\bar bv}{1-\delta}\log\int e^{-\delta\xi^2/2+\frac{1-\delta}{\bar bv}\varphi(t+\sqrt v\xi)}\frac{d\xi}{\sqrt{2\pi}}$: the value $a(z)$ drops out. The map $\varphi\mapsto\varphi^{\rm new}$ is monotone and commutes with adding a constant.

**Lemma 3.** $\partial_t^2\varphi^{(\ell)}\ge-1$ for all $\ell$. *Proof.* True for $-(1-\cos t)$ and for constants. If $G''\ge-m$ then $\log\int e^{G(t+x)}\nu(dx)$ has the second derivative $\langle G''\rangle+\mathrm{Var}(G')\ge-m$, averages being taken with the
tilted measure. The factors $\frac{1-\delta}{\bar bv}$ and its inverse cancel. ∎

So if $\varphi(t_i)\le N_i$ on the angular grid $t_i=ih$, $h=2\pi/512$, then $\varphi\le\mathrm{PL}(N)+h^2/8$ everywhere, PL being the piecewise linear interpolation. Since the map commutes with constants, the terms $h^2/8$ simply add up: one per step, and one more because the program
finally takes a maximum over $t$ in place of $t=0$.

**Upper bound at the nodes.** $e^{\kappa\,\mathrm{PL}(N)}$, $\kappa=\frac{1-\delta}{\bar bv}$, is convex between nodes, hence at most $\mathrm{PL}(E)$ with $E_i=e^{\kappa N_i}$. $\int e^{-\delta\xi^2/2}G(t+\sqrt v\xi)\frac{d\xi}{\sqrt{2\pi}}$ is
$\delta^{-1/2}$ times the average of $G$ under a Gaussian shift of variance $\sigma=v/\delta$. The Fourier coefficients of $\mathrm{PL}(E)$ are $\mathrm{sinc}^2(ph/2)\,\tilde E_{p\bmod512}$, $\tilde E_p=\frac1{512}\sum_iE_i\cos pt_i$, and the shift multiplies them by $e^{-p^2\sigma/2}$. The program sums $|p|\le256$. It checks
$256^2\sigma>80$, so the rest is below $2e^{-40}\sum_{m\ge1}e^{-256\sigma m}\max E<10^{-15}\max E$, which is added.

**Lemma 4.** *For fixed $\varphi$ and $t$, $S(v)=v\log\int e^{-\delta\xi^2/2+\frac{1-\delta}{\bar bv}\varphi(t+\sqrt v\xi)}\frac{d\xi}{\sqrt{2\pi}}$ satisfies: $S(v)+\frac v2\log v$ is convex.* *Proof.* Substituting $x=\sqrt v\xi$ it equals $v\log\int e^{-\mathcal H(x)/v}\frac{dx}{\sqrt{2\pi}}$ with $\mathcal H$ independent of $v$;
this is the perspective of the convex function $y\mapsto\log\int e^{-y\mathcal H}$. ∎
As $(\frac v2\log v)''=\frac1{2v}$, on $[l,u]$ the function $S$ is at most the chord of its end values plus $(u-l)^2/(16l)$.

**Constants and angles.** On a cell the program keeps a bound $\varphi^{(\ell)}(z,t_i)\le\kappa_\ell(z)+N_i$ with $N_0=0$. (For the next step, $\varphi$ is replaced by the function $\kappa_\ell(z)+\mathrm{PL}(N)$; $\mathrm{PL}(N)$ is the same on the whole cell, so Lemma 4 applies.) Let $S_l(t_i),S_u(t_i)$ be upper bounds at the ends of an
interval $[l,u]$ that contains $v(z)$ on the cell. The chord is the chord of $S_l(0),S_u(0)$ plus the chord of the differences $S(t_i)-S(0)$. The first one, with the chord error, is added to $\kappa$; the second one is at most the larger difference and gives the new $N_i$. $\kappa$ is affine in $v(z)$, so its integral
with the weight $a(z)$ over the cell is the mass $\int a$ times its value at the mean of $v$. If $l\le0.0045$ the angle is dropped: $\varphi^{\rm new}\le\max\varphi-\frac{\bar bv}{2(1-\delta)}\log\delta$, also affine in $v$.

## 5. Discretisation and rounding

*Arithmetic.* All quantities are intervals with double end points, moved outward by one unit after every elementwise operation. Tables come from `mpmath.iv` and are converted exactly. $e^x$ is computed from $x=i/64+r$ with a certified table and a Taylor polynomial of degree 7 (remainder below $10^{-21}$). For $\log y$, NumPy's value $\ell$ is only a
guess; $\log y\le\ell+(ye^{-\ell}-1)$ and $\log y\ge\ell-(e^\ell/y-1)$ are evaluated with the certified exponential. Dot products of length $m$ carry the error $2mu\sum|x_i||y_i|$, $u=2^{-53}$, valid for any order of summation and with fused operations, plus the entry errors of the matrix. The smoothing step of section 4 is a product of three such sums and carries the error $4\cdot10^{-13}$ times a bound of the sum of the absolute values. (Products that underflow contribute less than $10^{-300}$ and are covered by these allowances.) So the trusted base is IEEE addition, multiplication and division in NumPy, matrix products computed as sums of products in any order, `mpmath.iv` and Python integers.

*Matrices.* All products $qz$ and $kz$ are integers times $1/3200000$. Sine and cosine come from two certified tables and one angle addition: four table errors of $2.3\cdot10^{-16}$ and three roundings, below $1.5\cdot10^{-15}$. The matrices are $\psi(x)=3(\sin x-x\cos x)/x^3$ and $\chi(x)=\int_0^1t^3\frac{\sin xt}{xt}dt=(2x\sin x+(2-x^2)\cos x-2)/x^4$, with
Taylor series for $x<0.5$ and $x<0.75$. At these points the errors of the closed forms are largest, below $7\cdot10^{-14}$ and $3\cdot10^{-14}$; the omitted series terms are below $10^{-14}$. The program uses $10^{-13}$. For $\mathrm{sinc}$ it uses $2\cdot10^{-14}$ (series for $x<0.1$).

*Momentum integrals.* Let $|\Im k|\le\frac12$, $x=\Re k$, $\omega=\beta(k^2/2-\mu)$; then $\Re\omega\ge\frac\beta2x^2-\beta(\frac18+\mu)$. If $\cos\Im\omega\ge0$ then $|1+e^\omega|\ge\max(1,e^{\Re\omega})$. Otherwise $|x|>\pi T$, so $\Re\omega>1.5$ and $|1+e^\omega|\ge0.77e^{\Re\omega}$. The program checks
$\beta/2>1.06$, $e^{\beta(1/8+\mu)}<2$ and $\Re\omega>1.5$. Hence $|f|\le3e^{-1.06x^2}$ and $|g|\le2e^{-0.53x^2}$ in the strip. The integrals over all $k$ are trapezoidal sums with step $0.01$ of even analytic functions; their error is at most $2m_0/(e^{100\pi}-1)$ with a line norm $m_0<10^{6}$, and the part beyond $k=14$ is below $10^{-40}$; $10^{-30}$ is allowed. The integrals over $[d_i,14]$ are Simpson sums.
By Cauchy's formula on discs of radius $\frac12$ the fourth derivative of $\frac{k^2}{2\pi^2}g\,\mathrm{sinc}(kz)$ on a panel $[k,k+2h]$ is at most $24\cdot16\cdot\frac{(k+0.53)^2}{2\pi^2}\,2e^{-0.53(k-1/2)^2}e^{z/2}$, and similarly for $f$ and (with three times the bound of $f$) $f^2$. The error per panel is $h^5/90$ times this.

*Space cells.* 1100 cells up to $|z|=10$. The Fourier transform of a radial density $p(k)$ has a radial second derivative of modulus at most $\frac13\int k^2p$. So the linear interpolation of node values, minus $\Delta^2/8$ times this, is an affine minorant $p(r)$ of $|s|$, $|K|$, $|s_{d_i}|$ where the sign is constant (zero is used otherwise). For affine $p$, $p^2$ is at least its chord minus
$(p_1-p_0)^2/4$. This gives the affine functions $a_s,a_K,w$; $w$ is the minimum of the two bounds at both ends of each cell. For $a=\alpha+\beta r$ on the cells, $\hat a(q)=\sum_e\big([\alpha]_e\frac{4\pi}3e^3\psi(qe)+[\beta]_e4\pi e^4\chi(qe)\big)$ over the edges $e$, $[\cdot]_e$ being the value on the left minus the value on the right.

*Momentum cells.* 13900 cells up to $|q|=45$. $C_\pm$ are constant on the cells. $\hat b$ is enclosed by linear interpolation with the error $\Delta^2/8\cdot\frac13\int z^2b$. $u_R$ is bounded below by the same argument for $j$ (second derivative at most $m_2/3$) and the largest $q$ of the cell. (5) and (7) are checked with the upper bounds of $B_\pm$. In the logarithm Jensen's inequality
$\langle\log(1-CB)\rangle\le\log(1-C\langle B\rangle)$ for the measure $q^2dq$ on the cell is used with a lower bound of $\langle B\rangle$. $c_\pm(z)$ is obtained in the same way, with $\frac13\int_qq^2(C_++C_-)$ for the second derivative.

The numbers $\bar b$, $C_\pm$, $t_i$ and the parameters were chosen by a floating-point search. They only have to satisfy the hypotheses, and these are checked.

## 6. Result and checks

Parameters: $\mu=0.165$, $R=1.265$, $\eta=0.515$, $(\delta_\ell)=(0.961,0.830,0.352,0.039)$; radii $d_i\in\{1.20,1.36,\dots,3.44\}$.

| part | Ha per electron |
|---|---|
| $E_R$ | $-0.519602$ |
| $\mu-2TP_0/n$ | $-0.559182$ |
| $-\frac Tn(c-4\int w)$ | $-0.007344$ |
| $-\frac Tn$ times the logarithmic terms (four scales, two signs) | $+0.221717$ |
| $-\frac Tn$ times the last integral | $+0.050658$ |
| **sum** | $-0.813753$ (claimed: $-0.8138$) |

Checks made with separate programs. They are not part of the proof.

* *Whole chain against exact diagonalisation.* 1500 random systems of electrons with spin on rings of 3 or 4 sites with random repulsion: the logarithm of the exact grand canonical partition function (Fock space up to dimension 256), the exact two-slice trace, and the right-hand side of the theorem written with finite sums, with 1 to 4 scales and one random cutoff. Every inequality held; the
  smallest margins were $4\cdot10^{-6}$ (two slices) and $7\cdot10^{-4}$ (final bound). As a control, a covariance that is too large by 20% was detected as a violation for every number of scales.
* *Recursion alone.* 3750 random two-dimensional Gaussian vectors with 2 to 5 cosine terms and 1 to 4 scales, compared with direct quadrature: no violation.
* *Independent evaluation.* A separate double precision program without cells (continuous weights, other grids, a different smoothing routine) gives $-0.81351$ for nearly the same parameters. The certified value lies below it, as it should, and rises towards it when the grids are refined. The same program tuned separately for each number of scales gives $-0.81603$, $-0.81407$, $-0.81372$, $-0.81359$ for 2, 3, 4, 5 scales with 60 cutoffs, so the gain comes from the additional scales, and more than four bring little.
* *Review.* A separate model (Claude Fable) was asked to find an error in this text and in `run.py`. It reported none that affects the bound, and its own quadrature of the right-hand side with the parameters of `run.py` gives $-0.813609$.
* *Known value.* The parametrisation of Groth et al. (PRL 119, 135001) of simulation data gives $f_{xc}\approx -0.2279$, that is $f\approx -0.7586$, inside the claimed interval.

**Not claimed:** any improvement of the upper end, a width near 1%, or optimality of the parameters. The remaining gap at the lower end comes from the dropped short-range repulsion $D$, the two time slices, and Lemma 2.

**Running.** `python3 run.py`: NumPy and mpmath, one core, about one minute, below 0.5 GB. It stops with an error if any check fails. The last line is the interval.
