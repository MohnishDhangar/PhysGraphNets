# CPU Boussinesq reference

The first coupled increment is a manufactured verification on tagged 2D triangular meshes. The public solver takes velocity and thermal initial/boundary data, an acceleration callback, kinematic viscosity, and a constant buoyancy coefficient and reference temperature. Prescribed velocity covers the domain boundary. Temperature supports the existing mixed Dirichlet and outward conductive flux contract.

With positive kinematic viscosity \(\nu\), conductivity \(k\), volumetric capacity \(C\), and upward unit vector \(e_y\), the solved equations are

```text
(u_new − u_old)/dt + (u_new · ∇)u_new − ∇·(2ν ε(u_new)) + ∇p
  = f + b (T_new − T_ref) e_y
∇·u_new = 0
C ((T_new − T_old)/dt + u_new · ∇T_new) − ∇·(k∇T_new) = Q
```

Here \(p\) is kinematic pressure, \(b=g\beta\) in dimensional use, and the outward heat flux is \(-k\nabla T\cdot n\). The older one-way flow and heat APIs keep their own existing definitions. The coupled scheme uses P2 velocity, P1 pressure and P1 temperature, with backward Euler on both fields. A zero-mean pressure constraint and a constrained initial projection use the existing mixed FEM operators. Physical pressure starts at the first advanced step.

The monolithic sparse Newton system reuses local mass, diffusion, convection and divergence assembly. Its two off-diagonal blocks are the negative buoyancy derivative in momentum and the derivative of \(C(u\cdot\nabla T)\) with respect to velocity in the heat equation. Both are tested through directional finite differences. The solver applies time-dependent Dirichlet traces before each solve and rejects incompatible net boundary velocity or an unconverged nonlinear step. The force and heat diagnostic closures use free residuals and Dirichlet reactions. Weak divergence and actual gradient divergence are recorded separately. The time integrator and mixed formulation were reviewed against NeuralConvection. The independent verification writes the manufactured expressions and residuals in UFL, uses PETSc Newton with its own pressure pin and initial projection, and subtracts the integrated pressure mean before comparison. [NeuralConvection, §§3.1 and 4](https://arxiv.org/html/2606.25259)

## Manufactured verification

The velocity is the existing translated vortex with exponential time amplitude. Its streamfunction part is \(32x^2(1-x)^2y^2(1-y)^2\). Kinematic pressure is \(e^t(x^2+y^2-2/3)\). The exact temperature is \(T_{ref}+e^t[x+\tfrac14\sin(\pi x)\sin(\pi y)]\). Velocity is prescribed on all sides, temperature on the left and right, and the horizontal walls carry the manufactured conductive flux. The mechanical source subtracts the analytical buoyancy term because the coupled solver adds it to momentum using the computed temperature. Temperature sources include the exact advective derivative. The transverse temperature variation exercises real velocity feedback and does more than change hydrostatic pressure.

Regression coverage includes an explicit hydrostatic pressure-sign patch, shifting temperature and its reference together, changing only the heat forcing and checking velocity feedback, zero-buoyancy agreement with separate existing flow and thermal integrators, and a fully independent evolved comparison.

The checksummed config fixes three mesh levels at one timestep. The separate time ladder compares final velocities, pressures and temperatures against a finer timestep on the same mesh. This estimates temporal convergence without conflating it with continuum spatial error. All output goes under ignored `outputs/`. The low-Rayleigh cavity uses a separate protocol with published heat-transfer and centerline quantities. [Existing thermal verification and cavity scaling notes](thermal_transport.md)
