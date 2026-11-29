"""Compiled persistent Newton–Schur solver for the cylinder BDF2 equations."""
from time import perf_counter

import numpy as np

from physgraph.fem.split_flow import SplitFlow
from physgraph.verification.fenicsx import coordinate_permutation

SCHEME = 'monolithic-bdf2/newton-schur-v1'


class _SchurPC:
    """Stationary block factorization using one AMG cycle per block solve."""

    def __init__(self, matrix, velocity, pressure):
        from petsc4py import PETSc

        self.velocity, self.pressure = velocity, pressure
        f = matrix.createSubMatrix(velocity, velocity)
        self.b = matrix.createSubMatrix(pressure, velocity)
        self.g = matrix.createSubMatrix(velocity, pressure)
        invdiag = f.getDiagonal()
        invdiag.reciprocal()
        scaled = self.g.copy()
        scaled.diagonalScale(invdiag, None)
        schur = self.b.matMult(scaled)
        self.f_pc, self.s_pc = [PETSc.PC().create(matrix.comm) for _ in range(2)]
        for pc, operator in ((self.f_pc, f), (self.s_pc, schur)):
            pc.setType('hypre')
            pc.setOperators(operator)
            pc.setUp()
        self.velocity_rhs = f.createVecLeft()
        self.velocity_correction = f.createVecRight()
        self.pressure_rhs = schur.createVecLeft()

    def apply(self, pc, r, result):
        rv, rp = r.getSubVector(self.velocity), r.getSubVector(self.pressure)
        u, p = result.getSubVector(self.velocity), result.getSubVector(self.pressure)
        self.f_pc.apply(rv, u)
        self.b.mult(u, self.pressure_rhs)
        self.pressure_rhs.axpy(-1., rp)
        self.s_pc.apply(self.pressure_rhs, p)
        self.g.mult(p, self.velocity_rhs)
        self.f_pc.apply(self.velocity_rhs, self.velocity_correction)
        u.axpy(-1., self.velocity_correction)
        result.restoreSubVector(self.pressure, p)
        result.restoreSubVector(self.velocity, u)
        r.restoreSubVector(self.pressure, rp)
        r.restoreSubVector(self.velocity, rv)


def mixed_layout(layout):
    """Mixed P2/P1 space and maps from the prepared split layout."""
    from dolfinx import fem, mesh as dxmesh
    import basix.ufl

    domain = layout.domain
    vel_element = basix.ufl.element('Lagrange', 'triangle', 2, shape=(2,))
    pressure_element = basix.ufl.element('Lagrange', 'triangle', 1)
    space = fem.functionspace(domain, basix.ufl.mixed_element([vel_element, pressure_element]))
    velocity, vi = space.sub(0).collapse()
    pressure, pi = space.sub(1).collapse()
    vmap = coordinate_permutation(layout.native_points, velocity.tabulate_dof_coordinates()[:, :2])
    pmap = coordinate_permutation(layout.space.mesh.nodes[layout.pressure_to_native],
                                  pressure.tabulate_dof_coordinates()[:, :2])
    uindices = np.asarray(vi).reshape(-1, 2)[np.argsort(vmap)].ravel()
    pindices = np.asarray(pi)[np.argsort(pmap)]
    facets = dxmesh.exterior_facet_indices(domain.topology)
    fixed = fem.locate_dofs_topological((space.sub(0), velocity), 1, facets[layout.facet_names != 'right'])
    bc = fem.dirichletbc(fem.Function(velocity), fixed, space.sub(0))
    native_fixed = (2*layout.boundary_blocks[:, None]+np.arange(2)).ravel()
    return space, uindices, pindices, bc, native_fixed


def implicit_flow_residual(layout, state, viscosity):
    """Uneliminated BE/BDF2 form shared by the prepared Newton solvers."""
    import ufl

    velocity, pressure = ufl.split(state)
    v, q = ufl.TestFunctions(state.function_space)
    previous = layout.history[0]*layout.previous + layout.history[1]*layout.older
    rate = (velocity-previous)/layout.scale
    return (ufl.inner(rate+ufl.dot(ufl.grad(velocity), velocity)-layout.force, v)
            + viscosity*ufl.inner(ufl.grad(velocity), ufl.grad(v))
            - pressure*ufl.div(v)-q*ufl.div(velocity))*layout.dx


class PreparedBDF2:
    """Maintains the mixed Jacobian sparsity and the two stationary Schur PCs.

    The current Newton matrix is assembled at every iteration. The PC omits
    convection deliberately; its parameters are tied to mesh, dt, startup
    coefficient and viscosity. Only the zero-traction cylinder is supported.
    """

    def __init__(self, mesh, case, dt, *, lagged_factor_steps=None):
        from dolfinx import fem
        from dolfinx.fem import petsc
        from mpi4py import MPI
        from petsc4py import PETSc
        import ufl

        if lagged_factor_steps is not None and (type(lagged_factor_steps) is not int or lagged_factor_steps<1):
            raise ValueError("lagged factor cadence must be a positive step count")
        self.lagged_factor_steps = lagged_factor_steps
        self.factor = None
        # Reuse tag mapping, field history layout and diagnostic coefficients.
        start = perf_counter()
        layout = SplitFlow(mesh, dt=dt, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                           prepare_operators=False)
        self.layout = layout
        self.space, self.dt = layout.space, dt
        domain = layout.domain
        W, self.uindices, self.pindices, self.bc, self.native_fixed = mixed_layout(layout)
        self.fixed = self.uindices[self.native_fixed]
        v, q = ufl.TestFunctions(W)
        u, p = ufl.TrialFunctions(W)
        self.state = fem.Function(W)
        dx = layout.dx
        transient = implicit_flow_residual(layout, self.state, case.viscosity)
        self.residual_form = layout.form(transient)
        self.jacobian_form = layout.form(ufl.derivative(transient, self.state))
        self.jacobian = petsc.create_matrix(self.jacobian_form)
        self.residual = self.jacobian.createVecLeft()
        self.newton = self.jacobian.createVecRight()
        self.check = self.residual.duplicate()
        self.velocity_is = PETSc.IS().createGeneral(self.uindices, comm=MPI.COMM_SELF)
        self.pressure_is = PETSc.IS().createGeneral(self.pindices, comm=MPI.COMM_SELF)
        self.ksp = PETSc.KSP().create(domain.comm)
        self.ksp.setType('fgmres')
        self.ksp.setTolerances(rtol=1e-9, atol=5e-14, max_it=200)
        pc = self.ksp.getPC()
        pc.setType('python' if lagged_factor_steps is None else 'lu')
        if lagged_factor_steps is not None:
            pc.setFactorSolverType('mumps')
            self.ksp.setPCSide(PETSc.PC.Side.RIGHT)
            self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        self.phase = None
        self.data_setup_s = perf_counter()-start
        tick = perf_counter()
        self.preconditioners = []
        for alpha in ((1., 1.5) if lagged_factor_steps is None else ()):
            approximate = layout.form((alpha/dt*ufl.inner(u, v)
                       +case.viscosity*ufl.inner(ufl.grad(u), ufl.grad(v))-p*ufl.div(v)-q*ufl.div(u))*dx)
            matrix = petsc.assemble_matrix(approximate, bcs=[self.bc])
            matrix.assemble()
            self.preconditioners.append(_SchurPC(matrix, self.velocity_is, self.pressure_is))
        self.operator_setup_s = perf_counter()-tick
        self.residual_assembly = petsc.assemble_vector
        self.jacobian_assembly = petsc.assemble_matrix

    @property
    def step_number(self):
        return self.layout.step_number

    def fields(self):
        return self.layout.fields()

    def load_history(self, step, previous, older, pressure):
        self.layout.load_history(step, previous, older, pressure, enforce_datum=False)

    def step(self, diagnostics=None):
        start = perf_counter()
        layout = self.layout
        time = (self.step_number+1)*self.dt
        startup = self.step_number == 0
        layout.scale.value = self.dt if startup else self.dt/1.5
        layout.history.value[:] = [1., 0.] if startup else [4./3., -1./3.]
        layout.prescribe(time)
        vec = self.state.x.array
        vec[self.uindices] = layout.previous.x.array
        vec[self.pindices] = layout.pressure.x.array
        vec[self.fixed] = layout.velocity_bc.x.array[self.native_fixed]
        phase = int(not startup)
        rebuild = self.phase != phase
        if rebuild:
            if self.lagged_factor_steps is None:
                self.ksp.getPC().setPythonContext(self.preconditioners[phase])
            self.phase = phase
        records = []
        first_norm = None
        if self.lagged_factor_steps is not None:
            rebuild = rebuild or self.step_number%self.lagged_factor_steps==0
        for iteration in range(15):
            tick = perf_counter()
            self.residual.set(0.)
            self.residual_assembly(self.residual, self.residual_form)
            self.residual.array[self.fixed] = 0.
            norm = self.residual.norm()
            if first_norm is None:
                first_norm = norm
            if not np.isfinite(norm):
                raise RuntimeError('nonfinite compiled Newton residual')
            if norm <= 1e-12+1e-11*first_norm:
                break
            self.jacobian.zeroEntries()
            self.jacobian_assembly(self.jacobian, self.jacobian_form, bcs=[self.bc])
            self.jacobian.assemble()
            assembled = perf_counter()
            if self.lagged_factor_steps is None:
                self.ksp.setOperators(self.jacobian)
                prepared = assembled
            else:
                if self.factor is None or (rebuild and iteration==0):
                    self.factor = self.jacobian.copy()
                self.ksp.setOperators(self.jacobian,self.factor)
                self.ksp.setUp()
                prepared = perf_counter()
            self.ksp.solve(self.residual, self.newton)
            solved = perf_counter()
            self.jacobian.mult(self.newton, self.check)
            self.check.axpy(-1., self.residual)
            residual = self.check.norm()
            reason = int(self.ksp.getConvergedReason())
            if reason <= 0 or not np.isfinite(residual) or residual > 2e-13+2e-9*norm:
                raise RuntimeError(f'Newton linear solve failed: reason {reason}, residual {residual}, RHS {norm}')
            vec[:] -= self.newton.array
            vec[self.fixed] = layout.velocity_bc.x.array[self.native_fixed]
            records.append(dict(assembly_s=assembled-tick, pc_setup_s=prepared-assembled, solve_s=solved-prepared,
                                residual_s=perf_counter()-solved, rhs_norm=norm,
                                residual=residual, reason=reason, iterations=self.ksp.getIterationNumber()))
        else:
            raise RuntimeError('compiled Newton did not converge')
        layout.velocity.x.array[:] = vec[self.uindices]
        layout.pressure.x.array[:] = vec[self.pindices]
        layout.divergence_rhs.set(0)
        layout.assemble_vector(layout.divergence_rhs, layout.divergence_form)
        div = layout.divergence_rhs.array/layout.pressure_weights.array
        row = dict(step=self.step_number+1, time=time, pressure_time=time, newton=records,
                   newton_residual=norm, preconditioner_switch=rebuild,
                   boundary_error=float(np.max(np.abs(vec[self.fixed]-layout.velocity_bc.x.array[self.native_fixed]))),
                   weak_divergence=float(np.sqrt(div @ (div*layout.pressure_weights.array))),
                   integrator_s=perf_counter()-start)
        if diagnostics is not None:
            row.update(diagnostics())
        layout.older.x.array[:] = layout.previous.x.array
        layout.previous.x.array[:] = layout.velocity.x.array
        layout.step_number += 1
        return row
