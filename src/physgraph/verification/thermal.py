"""Independent UFL/PETSc backward Euler for the thermal verification cases."""
from pathlib import Path

import numpy as np

from physgraph.fem.thermal import FlowVelocity, thermal_times
from physgraph.verification.fenicsx import coordinate_permutation, require_fenicsx


def verify_thermal(mesh, case, *, dt, steps, flow=None,
                   cache_dir='/tmp/physgraph-thermal-fenicsx', supg=False):
    """Return an independently integrated nodal trajectory and boundary quantities."""
    require_fenicsx()
    from mpi4py import MPI
    from petsc4py import PETSc
    import basix.ufl
    import ufl
    from dolfinx import fem, mesh as dxmesh
    from dolfinx.fem.petsc import LinearProblem, assemble_vector

    if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise ValueError('thermal reference requires serial real float64 PETSc')
    if case not in ('diffusion', 'mixed', 'advection', 'temporal', 'channel'):
        raise ValueError(f'unknown reference case {case}')
    if flow is not None and (case != 'channel' or not isinstance(flow, FlowVelocity)):
        raise ValueError('the optional P2 history is supported by the channel verifier')
    times = thermal_times(dt, steps)
    domain = dxmesh.create_mesh(MPI.COMM_SELF, mesh.triangles,
        ufl.Mesh(basix.ufl.element('Lagrange', 'triangle', 1, shape=(2,))), mesh.nodes)
    space = fem.functionspace(domain, ('Lagrange', 1))
    permutation = coordinate_permutation(mesh.nodes, space.tabulate_dof_coordinates()[:, :2])
    inverse = np.argsort(permutation)
    topology = domain.topology
    topology.create_connectivity(1, 2)
    facets = dxmesh.exterior_facet_indices(topology)
    geometry_map = coordinate_permutation(mesh.nodes, domain.geometry.x[:, :2])
    vertices = geometry_map[dxmesh.entities_to_geometry(domain, 1, facets, False)]
    if mesh.boundary_edges is None:
        lookup = {tuple(sorted(edge)): 'boundary' for edge in vertices}
    else:
        lookup = {tuple(sorted(edge)): str(tag)
                  for edge, tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags)}
    names = np.array([lookup[tuple(sorted(edge))] for edge in vertices])
    tags = {tag: i+1 for i, tag in enumerate(sorted(set(names)))}
    marker = dxmesh.meshtags(domain, 1, facets, np.array([tags[tag] for tag in names], dtype=np.int32))
    metadata = {'quadrature_degree': 12}
    dx = ufl.Measure('dx', domain=domain, metadata=metadata)
    ds = ufl.Measure('ds', domain=domain, subdomain_data=marker, metadata=metadata)
    normal = ufl.FacetNormal(domain)
    time = fem.Constant(domain, PETSc.ScalarType(0))
    t = ufl.variable(time)
    x, y = ufl.SpatialCoordinate(domain)
    # Separate symbolic definitions derive the load from the continuum equation.
    k, capacity = .15, 1.5
    zero_velocity = ufl.as_vector((0., 0.))
    exact = 2+x+.2*t+ufl.exp(-.2*np.pi**2*t)*ufl.sin(np.pi*x)*ufl.sin(np.pi*y)
    velocity = ufl.as_vector((.6, 0.)) if case == 'advection' else zero_velocity
    selected = set(tags)
    if case == 'mixed':
        exact = 2+x+2*y+t
        selected = {'left'}
    elif case == 'temporal':
        exact = 1+ufl.exp(t)
        selected = set()
    source = capacity*(ufl.diff(exact, t)+ufl.dot(velocity, ufl.grad(exact)))-k*ufl.div(ufl.grad(exact))
    natural = {tag: -k*ufl.dot(ufl.grad(exact), normal) for tag in set(tags)-selected} if case == 'mixed' else {}
    boundary = {tag: exact for tag in selected}
    if case == 'channel':
        exact, source = ufl.as_ufl(300.), ufl.as_ufl(0.)
        boundary = {'left': exact, 'bottom': 300+5*x*t/(.1+t), 'top': 300+5*x*t/(.1+t)}
        velocity = ufl.as_vector((3.2*(1+.25*ufl.sin(t))*y*(1-y), 0.))
        if flow is not None:
            flow.require_mesh(mesh)
            p2 = fem.functionspace(domain, ('Lagrange', 2))
            mapping = coordinate_permutation(flow.space.points, p2.tabulate_dof_coordinates()[:, :2])
            ux, uy = fem.Function(p2), fem.Function(p2)
            velocity = ufl.as_vector((ux, uy))

    jit = {'cache_dir': str(Path(cache_dir).resolve())}
    previous = fem.Function(space)
    previous.interpolate(fem.Expression(exact, space.element.interpolation_points, comm=domain.comm, jit_options=jit))
    bcs, traces = [], []
    for tag, value in boundary.items():
        g = fem.Function(space)
        dofs = fem.locate_dofs_topological(space, 1, facets[names == tag])
        expr = fem.Expression(value, space.element.interpolation_points, comm=domain.comm, jit_options=jit)
        bcs.append(fem.dirichletbc(g, dofs))
        traces.append((g, expr))
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (capacity*p*v/dt+capacity*ufl.dot(velocity, ufl.grad(p))*v+k*ufl.inner(ufl.grad(p), ufl.grad(v)))*dx
    load = (capacity*previous*v/dt+source*v)*dx
    for tag, value in natural.items():
        load -= value*v*ds(tags[tag])
    if supg:
        h = ufl.CellDiameter(domain)
        tau = 1/ufl.sqrt((2/dt)**2+4*ufl.dot(velocity, velocity)/h**2+(4*k/(capacity*h**2))**2)
        streamline = tau*ufl.dot(velocity, ufl.grad(v))
        a += capacity*(p/dt+ufl.dot(velocity, ufl.grad(p)))*streamline*dx
        load += (capacity*previous/dt+source)*streamline*dx
    solution = fem.Function(space)
    problem = LinearProblem(a, load, bcs=bcs, u=solution, petsc_options_prefix='physgraph_heat_',
        petsc_options={'ksp_type': 'preonly', 'pc_type': 'lu', 'ksp_error_if_not_converged': True}, jit_options=jit)
    conductive = {tag: fem.form(-k*ufl.dot(ufl.grad(solution), normal)*ds(i), jit_options=jit)
                  for tag, i in tags.items()}
    advective = {tag: fem.form(capacity*solution*ufl.dot(velocity, normal)*ds(i), jit_options=jit)
                 for tag, i in tags.items()}
    residual = fem.form(ufl.action(a, solution)-load, jit_options=jit)
    fixed = np.unique(np.concatenate([bc.dof_indices()[0] for bc in bcs])) if bcs else np.empty(0, int)
    result = [previous.x.array[inverse].copy()]
    fluxes = []
    for value in times[1:]:
        time.value = value
        if flow is not None:
            coeff = flow.coefficients(value)[mapping]
            ux.x.array[:], uy.x.array[:] = coeff.T
        for g, expr in traces:
            g.interpolate(expr)
        problem.solve()
        result.append(solution.x.array[inverse].copy())
        vector = assemble_vector(residual)
        try:
            reaction = float(-vector.array[fixed].sum())
        finally:
            vector.destroy()
        fluxes.append(dict(
            outward_conductive_gradient={tag: float(fem.assemble_scalar(form)) for tag, form in conductive.items()},
            outward_advective={tag: float(fem.assemble_scalar(form)) for tag, form in advective.items()},
            total_dirichlet_reaction=reaction))
        previous.x.array[:] = solution.x.array
    return np.asarray(result), fluxes
