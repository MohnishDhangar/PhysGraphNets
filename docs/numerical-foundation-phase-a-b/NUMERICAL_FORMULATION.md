# Discrete teacher for the transient channel

A fixed obstacle permits an unsteady flow. The domain is the 2.2 × 0.41 m rectangle minus a straight 32-chord polygon through equally spaced parameter angles on an ellipse centered at (0.20, 0.20) m with semiaxes (0.072, 0.05) m. The center is 5 mm below the midline. Density is 1 kg/m³, kinematic viscosity 0.001 m²/s, scales U = 1 m/s and L = 0.1 m. Nominal peak bulk Reynolds number is 100.

For outward fluid normal n, velocity u and **kinematic** pressure p,

$$
\partial_t u+(u\cdot\nabla)u-\nu\Delta u+\nabla p=0,\qquad \nabla\cdot u=0 .
$$

Start at rest with pressure unavailable. For 0 ≤ t ≤ 8 s let η = y / 0.41. The inlet has velocity (6 η(1−η) sin(πt/8), 0) m/s at every prescribed vertex and midpoint. Body and horizontal walls are stationary. The outlet satisfies ν∂ₙu − pn = 0 as a natural condition. It fixes the datum. There is no pressure pin, zero-mean shift, specified pressure trace or extra backflow stabilizer.

Use continuous affine-cell Taylor–Hood spaces, vector P2 with prescribed trace and scalar P1 without a pressure constraint. For each homogeneous velocity test v and full pressure test q, solve the discrete residual equation

$$
(D_t u,v)+((\nabla u)u,v)+\nu(\nabla u,\nabla v)
 -(p,\nabla\cdot v)-(q,\nabla\cdot u)=0 .
$$

The first term uses backward Euler (u₁−u₀)/h, then BDF2 (3uₖ−4uₖ₋₁+uₖ₋₂)/(2h). The coupled form uses quadrature degree five. Its matrix blocks contain mass times 1/h or 3/(2h), Laplacian stiffness, both convection derivatives (∇δu)u + (∇u)δu, and negative divergence and transpose with a zero pressure block. Fixed rows receive the current analytic trace and homogeneous corrections. The accepted state and two chronological velocities advance only after the checks pass.

**N1 performs one damped Newton correction.** The initial velocity is the previous one on startup and 2uₖ₋₁−uₖ₋₂ subsequently, with previous pressure and current trace. Subtract the Jacobian solve for the assembled residual. Try fractions 2⁻ʲ for j = 0,…,12. Accept if the free residual norm reaches 10⁻¹² + 10⁻¹¹ times the initial norm or decreases by at least 10⁻⁴ times the fraction times the current norm. Nstar instead iterates to that tolerance with up to 15 corrections. O0 uses extrapolated Oseen, P1 adds a Picard update and P1_to_Nstar initializes iterative Newton with the Picard path. P1 here is also an arm name, distinct from pressure degree.

GMRES is right preconditioned by a MUMPS LU of a copied operator, restart length 45, 150 iterations, relative 10⁻¹⁰ and absolute 10⁻¹⁴. Refresh at steps 1 mod 4 and the BE to BDF2 transition. Retry a failed linear trial once with refactorization. Require positive convergence reason and independently checked residual ≤ 1.1×10⁻¹⁴ + 2×10⁻¹⁰ ‖rhs‖. The internal finite-state gate includes trace ≤ 10⁻¹² and weak norm ≤ 0.02. The separate saved-state screen is much tighter. A small linear residual does not imply fully converged nonlinear evolution.

## Loads and diagnostics

Use the fluid-outward normal pointing into the solid. Body traction for this formulation is ρ(pn − ν∂ₙu). Integrate both parts separately on native facets with three Gauss points. Divide force by ρU²L/2 = 0.05 N/m and project onto +x and +y. Divide the integrated counterclockwise scalar cross product (x − center) × traction by ρU²L²/2. The affine pressure, linear normal derivative and quadratic moment integrand are integrated exactly up to floating-point arithmetic. A symmetric-gradient stress changes the boundary operator. It is not interchangeable here.

At each returned time compute the maximum absolute prescribed coefficient defect. Integrate each signed normal trace by endpoint weights 1/6 and midpoint weight 2/3, then sum all groups before taking the absolute value. For pressure hat functions φᵢ use dᵢ = ∫φᵢ div u, mᵢ = ∫φᵢ and the norm √Σᵢ(dᵢ²/mᵢ). Its sign convention is immaterial to the norm. The three limits are respectively 10⁻¹² m/s, 10⁻¹⁰ m²/s and 10⁻⁹ m/s. They do not imply pointwise zero divergence. Reverse flux uses −∫min(u·n,0) at six outlet Gauss points and energy transport ∫|u|²(u·n)/2. These have no newly invented threshold.
