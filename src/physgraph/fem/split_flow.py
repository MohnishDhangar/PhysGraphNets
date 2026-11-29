"""Prepared serial P2/P1 incremental pressure correction for open-outlet flow."""
from time import perf_counter

import numpy as np

from physgraph.fem.stokes import taylor_hood_space
from physgraph.verification.fenicsx import coordinate_permutation, require_fenicsx

SCHEME = 'ipcs-imex-bdf2/v1'
OSEEN_SCHEME = 'ipcs-oseen-bdf2/v2'
_JIT = {'cache_dir': '/tmp/physgraph-split-fenicsx-cache'}


class _PreparedSolve:
    """One fixed normalized SPD operator, its lifting matrix, and one KSP."""

    def __init__(self, forms, bcs, dofs, pc):
        from dolfinx.fem import petsc
        from petsc4py import PETSc

        tick = perf_counter()
        self.dofs = dofs
        self.lifting = petsc.assemble_matrix(forms)
        self.lifting.assemble()
        self.matrix = petsc.assemble_matrix(forms, bcs=bcs)
        self.matrix.assemble()
        self.operator_assembly_s = perf_counter()-tick
        tick = perf_counter()
        self.ksp = PETSc.KSP().create(self.matrix.comm)
        self.ksp.setOperators(self.matrix)
        if pc == 'cholesky':
            self.matrix.setOption(PETSc.Mat.Option.SPD, True)
            self.ksp.setType('preonly')
            self.ksp.getPC().setType('cholesky')
            self.ksp.getPC().setFactorSolverType('mumps')
        else:
            self.ksp.setType('cg')
            self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            self.ksp.getPC().setType(pc)
        self.ksp.setTolerances(rtol=1e-10, atol=1e-14, max_it=250)
        self.ksp.setUp()
        self.ksp_setup_s = perf_counter()-tick
        self.rhs = self.matrix.createVecLeft()
        self.scratch = self.rhs.duplicate()
        self.trace = self.matrix.createVecRight()
        self.trace.set(0)

    def solve(self, form, target, values=None):
        from dolfinx.fem import petsc

        tick = perf_counter()
        self.rhs.set(0)
        petsc.assemble_vector(self.rhs, form)
        return self._solve(target, values, tick)

    def solve_vector(self, vector, target, values):
        tick = perf_counter()
        vector.copy(self.rhs)
        return self._solve(target, values, tick)

    def _solve(self, target, values, tick):
        if values is not None:
            self.trace.array[self.dofs] = values[self.dofs]
            self.lifting.mult(self.trace, self.scratch)
            self.rhs.axpy(-1., self.scratch)
            self.rhs.array[self.dofs] = values[self.dofs]
        else:
            self.rhs.array[self.dofs] = 0.
        assembled = perf_counter()
        self.ksp.solve(self.rhs, target)
        solved = perf_counter()
        reason = int(self.ksp.getConvergedReason())
        self.matrix.mult(target, self.scratch)
        self.scratch.axpy(-1., self.rhs)
        residual, norm = self.scratch.norm(), self.rhs.norm()
        if reason <= 0 or not np.isfinite(norm) or not np.isfinite(residual) or residual > 1.1e-14+2e-10*norm:
            raise RuntimeError(f'split solve failed: reason {reason}, true residual {residual}, RHS {norm}')
        return dict(assembly_s=assembled-tick, solve_s=solved-assembled,
                    residual_s=perf_counter()-solved, iterations=self.ksp.getIterationNumber(),
                    reason=reason, residual=residual, rhs_norm=norm)


class SplitFlow:
    """Owns one immutable mesh/dt/viscosity/outlet and its mutable time history.

    Initial velocity must be a caller-verified compatible field. The cylinder
    starts with the exact zero projection. Pressure prior defaults to zero and
    is internal until the first solved pressure at dt.
    """

    def __init__(self, mesh, *, dt, viscosity, boundary_velocity, outlet='right', forcing=None,
                 prepare_operators=True, direct=False, oseen=False, lagged_factor=False, scalar_momentum=False):
        start = perf_counter()
        require_fenicsx()
        from mpi4py import MPI
        from petsc4py import PETSc
        import basix.ufl
        import ufl
        from dolfinx import fem, mesh as dxmesh
        from dolfinx.fem import petsc

        if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise ValueError('split flow requires serial real float64 PETSc')
        if not np.isfinite([dt, viscosity]).all() or min(dt, viscosity) <= 0.:
            raise ValueError('dt and viscosity must be positive and finite')
        if mesh.boundary_edges is None or set(mesh.boundary_edge_tags) != set(boundary_velocity) | {outlet} or outlet in boundary_velocity:
            raise ValueError('split flow requires a single open outlet and exhaustive tagged velocity data')
        self.oseen = None
        self.use_oseen = oseen
        self.dt, self.viscosity = float(dt), float(viscosity)
        self.space = taylor_hood_space(mesh)
        self.step_number = 0
        domain = dxmesh.create_mesh(MPI.COMM_SELF, mesh.triangles, ufl.Mesh(
            basix.ufl.element('Lagrange', 'triangle', 1, shape=(2,))), mesh.nodes)
        self.domain = domain
        V = fem.functionspace(domain, ('Lagrange', 2, (2,)))
        Q = fem.functionspace(domain, ('Lagrange', 1))
        self.velocity_to_native = coordinate_permutation(self.space.points, V.tabulate_dof_coordinates()[:, :2])
        self.pressure_to_native = coordinate_permutation(mesh.nodes, Q.tabulate_dof_coordinates()[:, :2])
        self.velocity_to_canonical = np.argsort(self.velocity_to_native)
        self.pressure_to_canonical = np.argsort(self.pressure_to_native)
        domain.topology.create_connectivity(1, 2)
        facets = dxmesh.exterior_facet_indices(domain.topology)
        geometry = coordinate_permutation(mesh.nodes, domain.geometry.x[:, :2])
        vertices = geometry[dxmesh.entities_to_geometry(domain, 1, facets, False)]
        lookup = {tuple(sorted(e)): str(tag) for e, tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags)}
        facet_names = np.array([lookup[tuple(sorted(e))] for e in vertices])
        self.facet_names = facet_names
        self.tags = {name: i+1 for i, name in enumerate(sorted(set(lookup.values())))}
        tag_values = np.array([self.tags[name] for name in facet_names], dtype=np.int32)
        markers = dxmesh.meshtags(domain, 1, facets, tag_values)
        self.ds = ufl.Measure('ds', domain=domain, subdomain_data=markers)
        self.dx = ufl.Measure('dx', domain=domain, metadata={'quadrature_degree': 5})
        self.normal = ufl.FacetNormal(domain)
        boundary_blocks = fem.locate_dofs_topological(V, 1, facets[facet_names != outlet])
        self.trace_groups = [(fem.locate_dofs_topological(V, 1, facets[facet_names == name]), rule)
                             for name, rule in boundary_velocity.items()]
        self.native_points = self.space.points[self.velocity_to_native]
        self.boundary_blocks = boundary_blocks
        self.velocity_bc = fem.Function(V)
        self.outlet_dofs = fem.locate_dofs_topological(Q, 1, facets[facet_names == outlet])
        velocity_bc = [fem.dirichletbc(self.velocity_bc, boundary_blocks)]
        pressure_bc = [fem.dirichletbc(PETSc.ScalarType(0), self.outlet_dofs, Q)]
        fixed = (2*boundary_blocks[:, None]+np.arange(2)).ravel()
        self.previous, self.older, self.tentative, self.velocity = (fem.Function(V) for _ in range(4))
        self.pressure, self.increment = fem.Function(Q), fem.Function(Q)
        self.scale = fem.Constant(domain, PETSc.ScalarType(dt))
        self.time = fem.Constant(domain, PETSc.ScalarType(0))
        self.history = fem.Constant(domain, np.array([1., 0.], dtype=np.float64))
        self.advection = fem.Constant(domain, np.array([1., 0.], dtype=np.float64))
        self.force = (fem.Constant(domain, np.zeros(2)) if forcing is None
                      else forcing(ufl, domain, self.time))
        v, q = ufl.TestFunction(V), ufl.TestFunction(Q)
        u, p = ufl.TrialFunction(V), ufl.TrialFunction(Q)
        self.test_velocity, self.test_pressure = v, q
        mass = ufl.inner(u, v)*self.dx
        viscous = viscosity*ufl.inner(ufl.grad(u), ufl.grad(v))*self.dx
        self.form = lambda expr: fem.form(expr, jit_options=_JIT)
        history = self.history[0]*self.previous+self.history[1]*self.older
        w = self.advection[0]*self.previous+self.advection[1]*self.older
        self.convecting_velocity = w
        self.advective_load = self.form(ufl.inner(ufl.dot(ufl.grad(w), w), v)*self.dx)
        self.momentum_form = self.form((ufl.inner(history+self.scale*self.force, v)
                                        +self.scale*self.pressure*ufl.div(v))*self.dx)
        self.pressure_form = self.form(-ufl.div(self.tentative)*q/self.scale*self.dx)
        self.correction_form = self.form(ufl.inner(self.tentative-self.scale*ufl.grad(self.increment), v)*self.dx)
        self.divergence_form = self.form(ufl.div(self.velocity)*q*self.dx)
        self.assemble_vector = petsc.assemble_vector
        self.pressure_weights = petsc.assemble_vector(self.form(q*self.dx))
        self.divergence_rhs = self.pressure_weights.duplicate()
        self.data_setup_s = perf_counter()-start
        if not prepare_operators:
            return
        tick = perf_counter()
        momentum_pc = 'jacobi' if lagged_factor else 'cholesky' if direct else 'hypre'
        pressure_pc = 'cholesky' if direct else 'hypre'
        correction_pc = 'cholesky' if direct else 'jacobi'
        self.momentum_be = _PreparedSolve(self.form(mass+dt*viscous), velocity_bc, fixed, momentum_pc)
        self.momentum_bdf2 = _PreparedSolve(self.form(mass+(dt/1.5)*viscous), velocity_bc, fixed, momentum_pc)
        self.poisson = _PreparedSolve(self.form(ufl.inner(ufl.grad(p), ufl.grad(q))*self.dx),
                                      pressure_bc, self.outlet_dofs, pressure_pc)
        self.correction = _PreparedSolve(self.form(mass), velocity_bc, fixed, correction_pc)
        if scalar_momentum:
            from physgraph.fem.oseen_projection import ScalarOseenMomentum

            if not lagged_factor or not oseen:
                raise ValueError('scalar momentum requires the lagged Oseen factorization')
            S = fem.functionspace(domain, ('Lagrange', 2))
            a, b = ufl.TrialFunction(S), ufl.TestFunction(S)
            form = self.form((a*b+self.scale*(viscosity*ufl.inner(ufl.grad(a), ufl.grad(b))
                               +ufl.dot(ufl.grad(a), w)*b))*self.dx)
            scalar_fixed = fem.locate_dofs_topological(S, 1, facets[facet_names != outlet])
            mapping = coordinate_permutation(self.native_points, S.tabulate_dof_coordinates()[:, :2])
            self.oseen = ScalarOseenMomentum(form, scalar_fixed, mapping)
        elif oseen:
            from physgraph.fem.oseen_projection import OseenMomentum

            oseen_form = self.form(mass+self.scale*(viscous+ufl.inner(ufl.dot(ufl.grad(u), w), v)*self.dx))
            self.oseen = OseenMomentum(oseen_form, fixed, lagged_factor=lagged_factor)
        self.operator_setup_s = perf_counter()-tick
        self.momentum_rhs = self.momentum_be.rhs.duplicate()
        self.advection_rhs = self.momentum_rhs.duplicate()

    def prescribe(self, time):
        bc = self.velocity_bc.x.array.reshape(-1, 2)
        for dofs, rule in self.trace_groups:
            bc[dofs] = rule(self.native_points[dofs], time)

    def load_history(self, step, previous, older, pressure, *, enforce_datum=True):
        arrays = (previous, older, pressure)
        shapes = ((len(self.native_points), 2), (len(self.native_points), 2), (len(self.pressure_to_native),))
        if type(step) is not int or step < 0 or any(
                a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all()
                for a, shape in zip(arrays, shapes)):
            raise ValueError('invalid split-flow history')
        native_pressure = pressure[self.pressure_to_native]
        if enforce_datum and np.any(native_pressure[self.outlet_dofs] != 0.):
            raise ValueError('split-flow history violates the pressure outlet datum')
        for field, values in ((self.previous, previous), (self.older, older), (self.velocity, previous)):
            field.x.array[:] = values[self.velocity_to_native].ravel()
        self.pressure.x.array[:] = native_pressure
        self.step_number = step

    def load_timed_history(self, time, previous, older_time, older, pressure, *, pressure_datum):
        """Load same-scheme history with explicit physical times and availability."""
        if not np.isfinite([time, older_time]).all() or min(time, older_time) < 0.:
            raise ValueError("history times must be finite and nonnegative")
        step = round(time/self.dt)
        if (not np.isclose(time, step*self.dt, rtol=0., atol=1e-13)
                or not np.isclose(older_time, max(0, step-1)*self.dt, rtol=0., atol=1e-13)):
            raise ValueError("history intervals must match the prepared integrator timestep")
        if pressure_datum != "zero_outlet":
            raise ValueError("split-flow history requires its native zero-outlet pressure convention")
        if step == 0:
            if pressure is not None or not np.array_equal(previous, older):
                raise ValueError("BE startup requires one velocity state and unavailable initial pressure")
            pressure = np.zeros(len(self.pressure_to_native))
        elif pressure is None:
            raise ValueError("BDF2 continuation requires solved pressure")
        self.load_history(step, previous, older, pressure)

    def fields(self):
        u = self.velocity.x.array.reshape(-1, 2)[self.velocity_to_canonical]
        p = self.pressure.x.array[self.pressure_to_canonical]
        return u, p

    def step(self, closure=None, diagnostics=None, refresh_preconditioner=False):
        """Advance with an optional canonical P2 dual advective load correction."""
        tick = perf_counter()
        time = (self.step_number+1)*self.dt
        self.time.value = time
        startup = self.step_number == 0
        self.scale.value = self.dt if startup else self.dt/1.5
        self.history.value[:] = [1., 0.] if startup else [4./3., -1./3.]
        self.advection.value[:] = [1., 0.] if startup else [2., -1.]
        self.prescribe(time)
        solver = self.momentum_be if startup else self.momentum_bdf2
        self.momentum_rhs.set(0)
        self.advection_rhs.set(0)
        self.assemble_vector(self.momentum_rhs, self.momentum_form)
        if self.oseen is None or closure is not None:
            self.assemble_vector(self.advection_rhs, self.advective_load)
        if self.oseen is None:
            self.momentum_rhs.axpy(-float(self.scale.value), self.advection_rhs)
        before_closure = perf_counter()
        if closure is not None:
            values = np.asarray(closure(self))
            if values.shape != (len(self.native_points), 2) or not np.isfinite(values).all():
                raise ValueError('invalid learned advective load')
            self.momentum_rhs.array[:] -= float(self.scale.value)*values[self.velocity_to_native].ravel()
        before_momentum = perf_counter()
        prescribed = self.velocity_bc.x.array
        if self.oseen is None:
            momentum = solver.solve_vector(self.momentum_rhs, self.tentative.x.petsc_vec, prescribed)
        else:
            momentum = self.oseen.solve(self.momentum_rhs, self.tentative.x.petsc_vec,
                                        prescribed, solver, startup, refresh=refresh_preconditioner)
        pressure = self.poisson.solve(self.pressure_form, self.increment.x.petsc_vec)
        self.pressure.x.array[:] += self.increment.x.array
        correction = self.correction.solve(self.correction_form, self.velocity.x.petsc_vec, prescribed)
        # Replace iterative roundoff on constrained entries with the exact trace.
        velocity = self.velocity.x.array.reshape(-1, 2)
        velocity[self.boundary_blocks] = prescribed.reshape(-1, 2)[self.boundary_blocks]
        self.divergence_rhs.set(0)
        self.assemble_vector(self.divergence_rhs, self.divergence_form)
        weak_div = self.divergence_rhs.array/self.pressure_weights.array
        row = dict(step=self.step_number+1, time=time, pressure_time=time,
                    rhs_s=before_closure-tick, closure_s=before_momentum-before_closure,
                    momentum=momentum, pressure=pressure, correction=correction,
                    boundary_error=float(np.max(np.abs(self.velocity.x.array[solver.dofs]-prescribed[solver.dofs]))),
                    weak_divergence=float(np.sqrt(np.dot(weak_div*weak_div, self.pressure_weights.array))),
                    outlet_pressure=float(np.max(np.abs(self.pressure.x.array[self.outlet_dofs]))),
                    integrator_s=perf_counter()-tick)
        if diagnostics is not None:
            row.update(diagnostics())
        self.older.x.array[:] = self.previous.x.array
        self.previous.x.array[:] = self.velocity.x.array
        self.step_number += 1
        return row
