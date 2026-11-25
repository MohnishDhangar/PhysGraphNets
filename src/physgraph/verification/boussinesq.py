"""Independent mixed UFL/SNES trajectories for coupled verification cases."""
from pathlib import Path

import numpy as np

from physgraph.physics.cavity import SideHeatedCavity
from physgraph.verification.fenicsx import coordinate_permutation, require_fenicsx


def boussinesq_reference(mesh, case, dt, steps, *, cache_dir='/tmp/physgraph-boussinesq-fenicsx'):
    """Evolve from an independent projected initial velocity and symbolic data."""
    require_fenicsx()
    from mpi4py import MPI
    from petsc4py import PETSc
    import basix.ufl
    import ufl
    from dolfinx import fem, mesh as dxmesh
    from dolfinx.fem.petsc import LinearProblem, NonlinearProblem

    if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise ValueError('Boussinesq reference requires serial real float64 PETSc')
    domain = dxmesh.create_mesh(MPI.COMM_SELF, mesh.triangles,
        ufl.Mesh(basix.ufl.element('Lagrange', 'triangle', 1, shape=(2,))), mesh.nodes)
    p1 = basix.ufl.element('Lagrange', 'triangle', 1)
    p2 = basix.ufl.element('Lagrange', 'triangle', 2)
    proj_space = fem.functionspace(domain, basix.ufl.mixed_element([p2, p2, p1]))
    space = fem.functionspace(domain, basix.ufl.mixed_element([p2, p2, p1, p1]))
    collapsed = [space.sub(i).collapse() for i in range(4)]
    projection_subs = [proj_space.sub(i).collapse() for i in range(3)]

    times = dt*np.arange(steps+1)
    time = fem.Constant(domain, PETSc.ScalarType(0))
    t = ufl.variable(time)
    x, y = ufl.SpatialCoordinate(domain)
    cavity = isinstance(case, SideHeatedCavity)
    if cavity:
        exact_u, exact_t = fem.Constant(domain, np.zeros(2, dtype=PETSc.ScalarType)), 1-x
        tref, viscosity = .5, case.prandtl
        capacity, k = 1., 1.
    else:
        psi = 32*x*x*(1-x)**2*y*y*(1-y)**2
        exact_u = ufl.exp(t)*ufl.as_vector((1+psi.dx(1), -.5-psi.dx(0)))
        exact_p = ufl.exp(t)*(x*x+y*y-2/3)
        tref = case.reference_temperature
        exact_t = tref+ufl.exp(t)*(x+.25*ufl.sin(np.pi*x)*ufl.sin(np.pi*y))
        viscosity = case.flow.viscosity
        capacity, k = case.heat_capacity, case.conductivity

    def stress(velocity):
        return 2*viscosity*ufl.sym(ufl.grad(velocity))

    def gravity(temperature):
        return ufl.as_vector((0., case.buoyancy*(temperature-tref)))

    if cavity:
        force, source = ufl.as_vector((0., 0.)), ufl.as_ufl(0.)
    else:
        force = (ufl.diff(exact_u, t)+ufl.dot(ufl.grad(exact_u), exact_u)
                 -ufl.div(stress(exact_u))+ufl.grad(exact_p)-gravity(exact_t))
        source = capacity*(ufl.diff(exact_t, t)+ufl.dot(exact_u, ufl.grad(exact_t)))-k*ufl.div(ufl.grad(exact_t))

    domain.topology.create_connectivity(1, 2)
    facets = dxmesh.exterior_facet_indices(domain.topology)
    transmitted = dxmesh.entities_to_geometry(domain, 1, facets, False)
    geometry_ids = coordinate_permutation(mesh.nodes, domain.geometry.x[:, :2])
    tagged = {tuple(sorted(edge)): str(tag) for edge, tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags)}
    names = np.array([tagged[tuple(sorted(edge))] for edge in geometry_ids[transmitted]])
    essential_heat = np.isin(names, ('left', 'right'))
    marker = dxmesh.meshtags(domain, 1, facets, np.where(essential_heat, 1, 2).astype(np.int32))
    metadata = {'quadrature_degree': 5 if cavity else 16}
    dx = ufl.Measure('dx', domain=domain, metadata=metadata)
    ds = ufl.Measure('ds', domain=domain, subdomain_data=marker, metadata=metadata)
    flux = ufl.as_ufl(0.) if cavity else -k*ufl.dot(ufl.grad(exact_t), ufl.FacetNormal(domain))
    jit = {'cache_dir': str(Path(cache_dir).resolve())}
    lu = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps',
          'ksp_error_if_not_converged': True}

    def boundary_conditions(mixed, subspaces):
        conditions, traces = [], []
        specifications = [(0, exact_u[0], facets), (1, exact_u[1], facets)]
        if len(subspaces) == 4:
            specifications.append((3, exact_t, facets[essential_heat]))
        for component, value, edges in specifications:
            subspace = subspaces[component][0]
            g = fem.Function(subspace)
            expression = fem.Expression(value, subspace.element.interpolation_points, comm=domain.comm, jit_options=jit)
            dofs = fem.locate_dofs_topological((mixed.sub(component), subspace), 1, edges)
            conditions.append(fem.dirichletbc(g, dofs, mixed.sub(component)))
            traces.append((g, expression))
        # Pin a pressure DOF independently of the local solver's mean constraint.
        conditions.append(fem.dirichletbc(PETSc.ScalarType(0.),
            np.array([subspaces[2][1][0]], dtype=np.int32), mixed.sub(2)))
        return conditions, traces

    conditions, traces = boundary_conditions(proj_space, projection_subs)
    for g, expression in traces:
        g.interpolate(expression)
    ux, uy, pressure = ufl.TrialFunctions(proj_space)
    vx, vy, q = ufl.TestFunctions(proj_space)
    trial, test = ufl.as_vector((ux, uy)), ufl.as_vector((vx, vy))
    projection = LinearProblem((ufl.dot(trial, test)-pressure*ufl.div(test)-q*ufl.div(trial))*dx,
                               ufl.dot(exact_u, test)*dx, bcs=conditions,
                               petsc_options_prefix='physgraph_boussinesq_init_', petsc_options=lu,
                               jit_options=jit).solve()
    previous, current = fem.Function(space), fem.Function(space)
    for component in (0, 1):
        f = projection.sub(component).collapse()
        coords = collapsed[component][0].tabulate_dof_coordinates()[:, :2]
        mapping = coordinate_permutation(f.function_space.tabulate_dof_coordinates()[:, :2], coords)
        previous.x.array[collapsed[component][1]] = f.x.array[mapping]
    initial_t = fem.Function(collapsed[3][0])
    initial_t.interpolate(fem.Expression(exact_t, initial_t.function_space.element.interpolation_points,
                                         comm=domain.comm, jit_options=jit))
    previous.x.array[collapsed[3][1]] = initial_t.x.array
    current.x.array[:] = previous.x.array

    conditions, traces = boundary_conditions(space, collapsed)
    ux, uy, pressure, temperature = ufl.split(current)
    velocity = ufl.as_vector((ux, uy))
    old = ufl.split(previous)
    vx, vy, q, z = ufl.TestFunctions(space)
    test = ufl.as_vector((vx, vy))
    momentum = (velocity-ufl.as_vector(old[:2]))/dt+ufl.dot(ufl.grad(velocity), velocity)-force-gravity(temperature)
    residual = (ufl.dot(momentum, test)+ufl.inner(stress(velocity), ufl.grad(test))
                -pressure*ufl.div(test)-q*ufl.div(velocity)
                +capacity*((temperature-old[3])/dt+ufl.dot(velocity, ufl.grad(temperature)))*z
                +k*ufl.dot(ufl.grad(temperature), ufl.grad(z))-source*z)*dx+flux*z*ds(2)
    nonlinear = NonlinearProblem(residual, current, bcs=conditions,
        petsc_options_prefix='physgraph_boussinesq_', jit_options=jit,
        petsc_options={**lu, 'snes_type': 'newtonls', 'snes_linesearch_type': 'bt',
                       'snes_rtol': 1e-13, 'snes_atol': 1e-13, 'snes_error_if_not_converged': True})
    area = fem.assemble_scalar(fem.form(ufl.as_ufl(1.)*dx, jit_options=jit))
    integral = fem.form(pressure*dx, jit_options=jit)

    def read(function, component):
        return function.x.array[collapsed[component][1]].copy()

    initial_velocity = [read(previous, i) for i in (0, 1)]
    velocities = [np.column_stack(initial_velocity)]
    pressure_rows, temperature_rows = [], [read(previous, 3)]
    for value in times[1:]:
        time.value = value
        for g, expression in traces:
            g.interpolate(expression)
        nonlinear.solve()
        velocities.append(np.column_stack([read(current, i) for i in (0, 1)]))
        pressure_rows.append(read(current, 2)-fem.assemble_scalar(integral)/area)
        temperature_rows.append(read(current, 3))
        previous.x.array[:] = current.x.array

    p2_coords = [collapsed[i][0].tabulate_dof_coordinates()[:, :2] for i in (0, 1)]
    vertex_mapping = [np.argsort(coordinate_permutation(mesh.nodes,
                       collapsed[i][0].tabulate_dof_coordinates()[:, :2])) for i in (2, 3)]
    return dict(velocity=np.array(velocities), velocity_coordinates=p2_coords,
                pressure=np.array(pressure_rows)[:, vertex_mapping[0]],
                temperature=np.array(temperature_rows)[:, vertex_mapping[1]])


def reference_errors(trajectory, external):
    coords = trajectory.flow.space.points
    pairs = [(trajectory.flow.velocity[:, :, i],
              external['velocity'][:, np.argsort(coordinate_permutation(
                  coords, external['velocity_coordinates'][i])), i]) for i in (0, 1)]
    return dict(velocity=max(float(np.max(np.abs(a-b))) for a, b in pairs),
                pressure=float(np.max(np.abs(trajectory.flow.pressure-external['pressure']))),
                temperature=float(np.max(np.abs(trajectory.thermal.temperature-external['temperature']))))
