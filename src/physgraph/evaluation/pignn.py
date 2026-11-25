"""Independent scalar PIGNN evaluation, including flux and continuum diagnostics."""
from time import perf_counter
import numpy as np

from physgraph.fem.elliptic import solve
from physgraph.fem.geometry import element_geometry
from physgraph.fem.boundary import exterior_edges
from physgraph.fem.quadrature import interval_rule, triangle_rule
from physgraph.fem.error import field_errors


def evaluate_prediction(sample, case, values, *, reference=None):
    values = np.asarray(values, dtype=float)
    mesh = sample.mesh
    if values.shape != (len(mesh.nodes),) or not np.isfinite(values).all():
        raise ValueError('require one finite prediction per node')
    start = perf_counter()
    fem = solve(mesh, case.problem) if reference is None else reference
    solve_seconds = perf_counter()-start if reference is None else None
    a = fem.assembly
    e = values-fem.values
    def norm(x, operator):
        return max(float(x @ (operator @ x)), 0.)
    e2, t2 = norm(e, a.mass), norm(fem.values, a.mass)
    eh = th = 0.
    residual = a.stiffness @ values-a.load
    free = sample.operator.free.numpy()
    mask = sample.operator.prescribed.numpy()
    gradients, areas, owners = [], [], {}
    for index, tri in enumerate(mesh.triangles):
        area, basis = element_geometry(mesh.nodes[tri])
        eh += area*float(np.sum((e[tri] @ basis)**2))
        th += area*float(np.sum((fem.values[tri] @ basis)**2))
        gradients.append(values[tri] @ basis); areas.append(area)
        for edge in (tri[[0, 1]], tri[[1, 2]], tri[[2, 0]]):
            owners[tuple(sorted(edge))] = index
    gradients, areas = np.asarray(gradients), np.asarray(areas)
    metrics_h1 = dict(relative_fem_h1=float(np.sqrt(eh/max(th, 1e-24))),
                      absolute_fem_h1=float(np.sqrt(eh)))
    neumann = {tuple(sorted(edge)) for edge in a.boundary.neumann_edges}
    t, w = interval_rule(4)
    shape = np.column_stack((1-t, t))
    flux, q_error = 0., 0.
    for edge in exterior_edges(mesh):
        xy = mesh.nodes[edge]; tangent = xy[1]-xy[0]
        length = np.linalg.norm(tangent)
        normal = np.array([tangent[1], -tangent[0]])/length
        points = shape @ xy
        q = case.problem.diffusion(points)*(gradients[owners[tuple(sorted(edge))]] @ normal)
        flux += length*float(w @ q)
        if tuple(sorted(edge)) in neumann:
            prescribed = case.problem.boundary.neumann(points, np.broadcast_to(normal, points.shape))
            q_error += length*float(w @ (q-prescribed)**2)
    bary, weights = triangle_rule(4)
    volume_balance = 0.
    for area, tri in zip(areas, mesh.triangles):
        points = bary @ mesh.nodes[tri]
        volume_balance += area*float(weights @ (case.problem.reaction(points)*(bary @ values[tri])-case.problem.forcing(points)))
    metrics = dict(relative_fem_l2=float(np.sqrt(e2/max(t2, 1e-24))), **metrics_h1,
                   absolute_fem_l2=float(np.sqrt(e2)),
                   max_dirichlet_error=float(np.max(np.abs(values[mask]-sample.operator.values.numpy()[mask]))),
                   assembled_residual_absolute=float(np.linalg.norm(residual[free])),
                   relative_equation_residual=float(np.linalg.norm(residual[free])/max(np.linalg.norm(fem.reduced.rhs), 1e-12)),
                   neumann_flux_l2=float(np.sqrt(q_error)) if neumann else None,
                   p1_boundary_conormal_integral=flux, p1_conservation_defect=abs(flux-volume_balance),
                   fem_assembly_solve_seconds=solve_seconds,
                   analytical_prediction=field_errors(mesh, values, case.reference),
                   analytical_fem=field_errors(mesh, fem.values, case.reference),
                   nodes=len(mesh.nodes), triangles=len(mesh.triangles))
    # Facet gradients are piecewise constant: these are P1 reconstructed fluxes,
    # not equilibrated fluxes or a continuum convergence certificate.
    return metrics, fem
