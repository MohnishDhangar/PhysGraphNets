# Technical decisions — scalar weak-form increment

## Independent residual

`losses/weak_form.py` evaluates triangle quadrature coefficient samples and
constructs batched local tensors independently of the SciPy assembler:

\[
R_i=\sum_{e\ni i}(A_e u_e-F_e)_i-F_{N,i},\quad
(A_e)_{ij}=|e|\sum_qw_q[k_q\nabla\phi_i\cdot\nabla\phi_j+c_q\phi_i(q)\phi_j(q)].
\]

Triangles must be strictly CCW. Exterior oriented edges give outward normals
`(dy,-dx)/length`, including hole boundaries. The source and prescribed conormal
flux enter with negative signs in the residual. Geometry, boundary partitioning
and quadrature conventions are shared; algebraic assembly and solve are separate.
The free set contains unconstrained Neumann boundary nodes. Every connected
component needs Dirichlet support. Pure Neumann problems remain unsupported.

Prescribed nodal values use `where(mask,g,prediction)` before assembly. Thus
Dirichlet errors are exactly zero and raw predictions on those nodes have zero
gradient. No penalty weight or FEM solution is required.

## Residual norms and physical scaling

The default squared norm is `R_I^T A_II^-1 R_I`. Since `R_I=A_II e_I`, this is
exactly the discrete energy error `e_I^T A_II e_I`. It is the dual norm induced by
the coercive FEM bilinear form. It avoids a residual magnitude controlled merely
by the number of nodes. Cholesky is cached from the independently constructed
local operators. This is an expensive verification baseline, not an accelerated
solver: dense factorization costs O(N_free^3) and storage O(N_free^2). Allocation
is limited to 1024 free DOFs. Larger graphs can use the mass residual or the
elementwise potential.
No label vector is computed, although applying this exact norm entails linear
solves and therefore offers no intrinsic cost advantage over FEM.

The alternative is `area/mean(k) * sum_i R_i^2/D_i`, where D is the lumped P1
mass. It measures the L2 norm of the lumped Riesz representative, scaled to
energy units; it is not uniformly equivalent to the energy dual norm as the
mesh refines. High-frequency residuals receive different weights. Neither norm
alone establishes continuum accuracy.

Both divide by

`S = (mean(k)+mean(c)*area)*boundary_mean(g^2)
   + area*integral(f^2)/mean(k)
   + sqrt(area)*integral_N(q^2)/mean(k)`.

Means/integrals use physical quadrature, not vertex counts. This dimensional
energy scale is stable under refinement for smooth data, scales quadratically
with solution amplitude, and scales linearly when k,c,f,q are multiplied by a
common positive factor. Exactly homogeneous inputs use S=1 and absolute energy
units. Highly oscillatory coefficients/fluxes still need quadrature sensitivity
studies. This scale is a declared choice, not a proof of universal conditioning.

## Signed finite-element potential

The opt-in `norm=potential` objective computes `2J(u)/S` element by element,
where `J(u) = ½ uᵀAu − uᵀ(F_volume + F_Neumann)` on the constrained nodal
field. This value can be negative. Its free gradient is `2R_I/S`, and the
Dirichlet prediction entries have zero gradient. For the discrete solution
`u_h`, `2[J(u) − J(u_h)]/S = R_Iᵀ A_II⁻¹ R_I/S`. The signed objective has the
same gradient as the dense energy-dual loss without a Cholesky factor, global
assembly, or a reference solution during training. Configurations can select
checkpoints using a shared label-free objective through `validation_norm`.

## Training contract

The new trainer accepts physical samples with optional targets. Physics mode
never accesses or hashes targets and selects checkpoints with validation physics
only. Supervised mode retains area MSE and the existing relative P1 L2/H1 loss;
hybrid uses explicit nonnegative component weights. Unweighted component
gradient norms are logged; weighting is explicit and no universal balance is
claimed. Input statistics use training nodes/edges only, with node/edge weighting;
they are not fit to validation or test solutions. Exact boundary values remain raw.
Physical identities must be disjoint across training and validation, including
all refinements. The smoke driver canonicalizes parameter defaults before hashing.

The first trainer processes graphs independently and averages objectives equally
over samples, retaining all training autograd graphs until the update. It is
intended for bounded datasets; memory-aware minibatching remains pending.
Checkpoint schema 1 is distinct from supervised GNN schema 2 and includes source,
input/normalization checksums, optimizer, RNG and best validation model. Historical
supervised checkpoints and qualification are untouched.
