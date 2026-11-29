# DFG formulation and pressure-outlet consistency

## Continuous problem and weak form

On the archived polygonal fluid domain Ω, the DFG case uses kinematic
pressure $p$, density one, viscosity $\nu=0.001$ and zero body force.
It solves $u_t+(u\cdot\nabla)u-\nu\Delta u+\nabla p=0$, $\nabla\cdot u=0$
with zero initial velocity. The stationary cylinder and top and bottom
walls are no-slip. The inlet has the prescribed time-varying parabolic
trace. The FEATFLOW outflow is the natural Laplacian conormal
$\nu\partial_n u-pn=0$, with $n$ outward from the fluid.
This is one traction condition on the velocity-pressure pair.
[FEATFLOW DFG 2D-3](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark3_re100.html)

For P2 velocity tests $v$ vanishing on the essential boundary and
continuous P1 pressure tests $q$, the mixed weak form is

$$
(D_t u,v)+((w\cdot\nabla)u,v)+\nu(\nabla u,\nabla v)
 -(p,\nabla\cdot v)=(f,v)+(t_N,v)_{\Gamma_o},
\qquad -(q,\nabla\cdot u)=0 .
$$

Here $t_N=0$. The variational constraint uses all P1 tests in the
natural model. Define $M$ as the P2 mass, $K$ as the P2 stiffness,
$C(w)u=((w\cdot\nabla)u,v)$ and $Bu=-(q,\nabla\cdot u)$.
The pressure block is $B^T$. It includes the effect of the boundary
through the weak conormal convention. Since test velocities have free
outlet-normal flux, $B^T 1$ is generally nonzero on free rows. The
declared traction fixes the pressure datum. An arbitrary shift changes
the outlet load. A closed cylinder force integral nevertheless cancels
a constant pressure shift because the vector integral of its normal is
zero.

## Monolithic archive and prepared scalar Oseen

Let $s=\Delta t/\alpha$, with $\alpha=1$ for backward Euler startup and
$\alpha=3/2$ thereafter. Let $h=u^n$ at startup and
$h=(4u^n-u^{n-1})/3$ thereafter. Monolithic BE/BDF2 solves

$$
s^{-1}M(u^{n+1}-h)+\nu K u^{n+1}+C(u^{n+1})u^{n+1}+B^T p^{n+1}=f_h,
\qquad Bu^{n+1}=0 .
$$

The archive solver uses Newton with Dirichlet velocity lifting and
algebraic reactions from the uneliminated momentum residual. Its
pressure space is the full P1 space with natural outlet traction. There is
no initial solved pressure frame and no pressure staggering. The archive
configuration declares $t^n=0.005n$ s, velocity from zero and pressure
from the first positive step. The wake diagnostic verifies these grids
and the native P2 ordering before reading fields.
[Archived equations](../../src/physgraph/fem/navier_stokes.py#L222) ·
[Prepared Newton control](../../src/physgraph/fem/prepared_bdf2.py)

The historical split Oseen solver replaces the nonlinear convecting
velocity by $w=u^n$ at startup and $w=2u^n-u^{n-1}$ thereafter. Its
single incremental correction is

$$
\begin{aligned}
[M+s(\nu K+C(w))]u^*&=Mh+s f_h-s B^T p^n,\\
L_0\phi&= Bu^*/s && \text{on }Q_0=\{q\in Q:q|_{\Gamma_o}=0\},\\
p^{n+1}&=p^n+\phi,\\
M u^{n+1}&=M u^*-s G\phi,
\qquad (G\phi,v)=(\nabla\phi,v).
\end{aligned}
$$

$L_0$ is the P1 Laplacian with homogeneous Dirichlet increment at the
outlet and natural homogeneous Neumann increment elsewhere. The first
and fourth lines impose the exact new velocity trace, with lifting before
the solve. $G=B^T$ for increments in $Q_0$ on the free velocity rows
by integration by parts. $L_0$ is an approximation to the discrete
pressure Schur complement. The discrete mass-based operator on the
free velocity rows would use $B M_{ff}^{-1}B^T$. The corrected velocity feeds the next history. The
separate consistent-mass output projection can enforce weak continuity
on the emitted field while preserving its trace. It neither changes
the internal trajectory nor corrects pressure. The stored pressure is
labelled at the solved endpoint. Its zero startup value is internal
initialization only. Strong $p=0$ follows from $p^0=0$ and $\phi=0$
on the outlet. This differs from the natural archive condition, even
with identical mesh, inlet and timestep.

Velocity coefficients are assembled on the current extrapolated field
at each step. The 0.08 s factor cadence only changes the lagged LU used
as preconditioner. Current-operator residuals are checked after each
solve. The every-step refresh control measures this distinction.
[Split equations and constraints](../../src/physgraph/fem/split_flow.py) ·
[Scalar Oseen operator and residual](../../src/physgraph/fem/oseen_projection.py)

The DOLFINx cylinder example uses a different Crank–Nicolson/
Adams–Bashforth scheme and a half-step pressure formulation. Its
equations do not supply a drop-in correction for this endpoint
BE/BDF2 solver. [DOLFINx cylinder weak form](https://jsdokken.com/dolfinx-tutorial/v0.10/chapter2/ns_code2.html#variational-form)

## Separate, controlled comparisons

The discrepancy is material. Historical split-versus-BDF2 results
remain useful cross-formulation diagnostics at common times, with each
native pressure convention disclosed. They do not measure time
discretization in isolation. A natural-history split restart requires
an explicitly declared restriction to $Q_0$. This study uses the
consistent P1 mass projection with the outlet constraint in the trial
space. Even this projection does not yield same-formulation
state provenance and its restarts are diagnostic only.

Two short mixed Oseen controls keep the exact same extrapolated $w$,
$\Delta t$, BE/BDF2 coefficients and velocity trace. They solve the
constrained system

$$
\begin{bmatrix}s^{-1}M+\nu K+C(w)&B^T\\ B&0\end{bmatrix}
\begin{bmatrix}u^{n+1}\\p^{n+1}\end{bmatrix}
=\begin{bmatrix}s^{-1}Mh+f_h\\0\end{bmatrix}
$$

after Dirichlet lifting. The first uses $Q_0$ for both pressure trial
and test to isolate the exact coupled correction under the split
pressure constraint. The second uses full $Q$ to isolate restoration
of the natural outlet within the same coupled operator. The mixed
linear system represents the converged algebraic pressure correction
for this Oseen linearization. It is solved with residual-controlled
Krylov iteration and a lagged factor. The residual stopping criterion applies to the
current mixed operator. The archive's implicit nonlinear convection
remains a distinct difference from either Oseen variant. The selected
coupled control must pass local gates before any new autonomous
trajectory is launched. A rotational split or a new convective time
scheme would require its own controlled validation.
[Aoussou, Lin and Lermusiaux, §3–4](https://mseas.mit.edu/publications/PDF/Aoussou_et_al_JCP2018.pdf) ·
[PETSc block Schur factorization](https://petsc.org/release/manual/ksp/#solving-block-matrices-with-pcfieldsplit)

## Force and reference conventions

The locked evaluator computes the body load $F_b=\int_{\Gamma_c}(pn-\nu\nabla u\,n)\,ds$ with the **fluid** outward normal pointing into
the hole. It evaluates P1 pressure and P2 velocity gradients on the same
straight-sided archived polygon with interval quadrature, and uses the
DFG coefficient scale $U_m^2 D/2$. The native FE surface routine uses
the same conormal definition with higher quadrature. The independently
reconstructed weak reaction uses a cylinder FE lift and can differ from
surface conormal on a finite mesh. It is kept separate in the audit.
[Locked surface evaluator](../../src/physgraph/evaluation/flow_model_screen.py) ·
[Native FE stress quadrature](../../src/physgraph/evaluation/stokes.py) ·
[Archive force history](../../src/physgraph/evaluation/cylinder_flow.py)

The level-8, 5 ms independent monolithic archive is the same-mesh
reference used here, not an exact solution. Earlier refinement and
higher-resolution work estimates separate discretization differences.
Published FEATFLOW forces apply to its complete 8 s benchmark and its
own discretizations and force reporting conventions. A truncated 6.16 s
run under the same-mesh accuracy gates cannot qualify the published
summary. [Research review](18_research_review_20261128.md)

Regression coverage includes exact conormal forces on an affine pressure,
constant shifts and obstacle normal orientation, native-force agreement,
timed history and pressure-space constraints, and a manufactured mixed
flow with nonzero physical outlet pressure. The benchmark report records
actual deviations, costs and executed tests.
