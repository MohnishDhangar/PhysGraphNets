# Manufactured Taylor–Hood verification

[Problem definitions](../../src/physgraph/general/manufactured.py) · [operator and solve checks](../../src/physgraph/general/verification.py) · [DOF adapter](../../src/physgraph/general/numbering.py) · [raw errors](evidence/meshes.json)

## Exact boundary value problems

Use stationary incompressible Stokes on the **actual polygonal fluid region**. The controls have unit density, kinematic pressure and $\nu=0.2$. For each polynomial pair,

$$
-\nu\Delta u+\nabla p=f,\quad \nabla\cdot u=0 .
$$

| Test | Velocity | Pressure | Body source f |
|---|---|---|---|
| Constant | $(1, 0.5)$ | $1$ | $(0,0)$ |
| Linear | $(1+x+2y,0.5+3x-y)$ | $1+2x-3y$ | $(2,-3)$ |
| Quadratic | $(1+x^2+2y^2,0.5-2xy+x^2)$ | $1+2x-3y$ | $(0.8,-3.4)$ |

For the quadratic field $\Delta u=(6,2)$ and the divergence is $2x-2x=0$. There is no advection or time derivative. Applying these source terms to an unsteady Navier–Stokes problem would be incorrect.

On every layout insert the exact nonzero trace on **all** boundaries. For homogeneous velocity tests, check the free entries of $Ku+B^Tp-F$ with B the negative divergence matrix. All pressure test functions are retained. The constant in pressure is arbitrary for this full-Dirichlet residual test. Choose the stated representative without solving a singular system. Separately solve the quadratic mixed problem with the specified trace on inlet, walls and obstacle, and the exact natural right-boundary traction $\nu\nabla u\,n-pn$, using [solve_stokes](../../src/physgraph/fem/stokes.py). The right boundary determines the datum, so no gauge shift is permitted. Four of the smaller layouts exercised this solve. All other solve statuses remain `NOT_TESTED`.

## Independent expected loads

With the fluid on the left of an oriented edge, the fluid-outward unit normal n points into the obstacle. The force on the solid is the integral of $pn-\nu\nabla u\,n$. Integrating the polynomial continuation over the solid of area A and centroid c gives

$$
F_p=-A\nabla p,\qquad F_v=\nu A\Delta u,
$$

$$
M_o=(c-o)\times(F_p+F_v)+\nu A(\partial_x u_y-\partial_y u_x)(c) .
$$

The additional moment term comes from differentiating the lever arm for the Laplacian conormal. These checks use unit force and moment normalizations. Three-point facet quadrature in [the historical evaluator](../../src/physgraph/teacher/diagnostics.py) is compared against solid area and centroid from signed polygon sums, using the placement anchor and a second origin offset by (0.11, −0.07) m. A unit square gives pressure force (−2, 3), viscous force (1.2, 0.4) and centroid moment −1.2 for the quadratic case. Constant pressure integrates to zero on any closed admissible outline. No pointwise value is required at a corner.

## Verification matrix

P2 reconstruction uses the six Cartesian monomials through degree two. P1 uses three independent interior barycentric stencils. The trace integrates each edge with weights 1/6, 1/6, 2/3 at endpoints and midpoint. The diagnostic weak norm is $\sqrt{\sum_i (Bu)_i^2/m_i}$ with $m_i=\int\phi_i$. The mixed solver reports the unscaled Euclidean residual of the continuity block separately.

A fixed permutation changes vertex and pressure numbering, triangle and boundary order, cyclic local vertex order and independent P2 numbering. The adapter reconstructs one bijective local-to-native velocity map from all cells and checks coordinates and boundary masks. Reversed triangles and an inconsistent local midpoint permutation fail. Native pressure always follows the numbered vertex array.

| Worst absolute diagnostic over 43 native and 43 permuted checks | Value |
|---|---:|
| P2 reconstruction | 4.44×10⁻¹⁵ |
| P1 reconstruction | 1.11×10⁻¹⁶ |
| Free momentum entry | 4.69×10⁻¹⁵ |
| Pressure force component | 2.15×10⁻¹⁶ |
| Viscous force component | 6.12×10⁻¹⁵ |
| Moment about either origin | 4.74×10⁻¹⁶ |
| Prescribed coefficient defect | 0 |
| Absolute net flux | 8.84×10⁻¹⁵ |
| Weighted weak continuity | 3.89×10⁻¹⁴ |

| Mixed solve, recipe A | Max velocity error | Max pressure error | Relative linear residual |
|---|---:|---:|---:|
| Ellipse | 2.13×10⁻¹⁴ | 4.47×10⁻¹³ | 6.29×10⁻¹⁵ |
| Square | 2.44×10⁻¹⁴ | 2.94×10⁻¹³ | 6.66×10⁻¹⁵ |
| Concave | 2.65×10⁻¹⁴ | 7.52×10⁻¹³ | 6.72×10⁻¹⁵ |
| NACA 0012 | 2.31×10⁻¹⁴ | 3.64×10⁻¹² | 6.66×10⁻¹⁵ |

All four solves reproduced the prescribed trace exactly, with absolute flux ≤ 2.01×10⁻¹⁵ and weak block norm ≤ 2.32×10⁻¹⁵. Engineering failure limits of 10⁻¹⁰ for polynomial checks and 10⁻⁸ for the small direct solve accommodate FP64 accumulation and conditioning on these scales. They do not set CFD tolerances. Smooth polynomial data on polygons test implementation consistency. Actual corner singularities, wake timing, discretization error and nonlinear evolution require separate evidence.

## Time-dependent analytical export control

The [additional test](../../tests/general/test_pipeline.py) recreates all twelve A meshes and inserts two exact time samples into the native dataset at each of two integration steps, 0.0025 s and 0.003125 s. These clocks only test representation. Each pair shares one static mesh and gets two distinct trajectory identities. The regenerated mesh hashes matched those of the original A layouts. [The receipt and error record](evidence/analytical.json) covers all 24 combinations.

Let v and q denote the quadratic velocity and affine pressure in the table above. The [analytical definition](../../src/physgraph/general/temporal.py) sets $u(t)=t v$, $p(t)=t q$. These fields satisfy the forced incompressible Navier–Stokes equation
$$
\partial_t u+(\nabla u)u-\nu\Delta u+\nabla p
= v + t(\nabla q-\nu\Delta v)+t^2(\nabla v)v .
$$
The velocity starts from rest. Prescribe $tv$ on the inlet, walls and obstacle, and $t(\nu\nabla v\,n-qn)$ on the outlet. This is deliberately nonzero test data on solid traces. A finite-difference cross-check tests the source independently. Order-four Duffy quadrature is exact for the degree-five products up to rounding.

After bytewise recovery compute the BE derivative at the first sample and BDF2 at the second using the known zero initial state. Both differences are exact on a linear time function. Evaluate the full mass, convection, Laplacian, pressure, forcing and outlet load terms on free rows. Use unit reference speed and density and the specified 0.1 m length for load coefficients. The maximum momentum entry was 2.78×10⁻¹⁷, weak continuity 1.06×10⁻¹⁶, signed flux magnitude 2.10×10⁻¹⁷ or less and prescribed defect zero. The largest pressure, viscous or moment coefficient error was 3.14×10⁻¹⁶ or less. There was no time advancement or solution of a nonlinear system. This control cannot qualify either timestep.
