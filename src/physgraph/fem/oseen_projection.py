"""Oseen momentum stage with an immutable Helmholtz preconditioner."""
from time import perf_counter

import numpy as np


class OseenMomentum:
    def __init__(self, form, dofs, *, lagged_factor=False):
        from dolfinx.fem import petsc
        from petsc4py import PETSc

        self.form = form
        self.dofs = np.asarray(dofs, dtype=PETSc.IntType)
        self.assemble_matrix = petsc.assemble_matrix
        self.matrix = petsc.create_matrix(form)
        self.matrix.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)
        self.ksp = PETSc.KSP().create(self.matrix.comm)
        self.ksp.setType('gmres')
        self.ksp.setGMRESRestart(35)
        self.ksp.setTolerances(rtol=1e-10, atol=1e-14, max_it=175)
        self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        self.ksp.setPCSide(PETSc.PC.Side.RIGHT)
        self.rhs = self.matrix.createVecLeft()
        self.trace = self.matrix.createVecRight()
        self.trace.set(0.)
        self.check = self.rhs.duplicate()
        self.phase = None
        self.lagged_factor = lagged_factor
        self.preconditioner = None
        if lagged_factor:
            self.ksp.getPC().setType('lu')
            self.ksp.getPC().setFactorSolverType('mumps')

    def solve(self, rhs, target, boundary, helmholtz, phase, refresh=False):
        start = perf_counter()
        self.matrix.zeroEntries()
        self.assemble_matrix(self.matrix, self.form)
        self.matrix.assemble()
        rhs.copy(self.rhs)
        self.trace.array[self.dofs] = boundary[self.dofs]
        self.matrix.zeroRowsColumns(self.dofs, diag=1., x=self.trace, b=self.rhs)
        assembled = perf_counter()
        rebuilt = phase != self.phase or (self.lagged_factor and refresh)
        if rebuilt:
            if self.lagged_factor:
                # Factor the current Oseen coefficients and reuse this snapshot
                # exclusively as a preconditioner for subsequent true operators.
                self.preconditioner = self.matrix.copy()
            else:
                self.ksp.setPC(helmholtz.ksp.getPC())
                self.preconditioner = helmholtz.matrix
            self.phase = phase
        self.ksp.setOperators(self.matrix, self.preconditioner)
        self.ksp.setUp()
        prepared = perf_counter()
        self.ksp.solve(self.rhs, target)
        solved = perf_counter()
        reason = int(self.ksp.getConvergedReason())
        self.matrix.mult(target, self.check)
        self.check.axpy(-1., self.rhs)
        residual, norm = self.check.norm(), self.rhs.norm()
        if reason <= 0 or not np.isfinite(norm) or not np.isfinite(residual) or residual > 1.1e-14+2e-10*norm:
            raise RuntimeError(f'Oseen momentum solve failed: reason {reason}, residual {residual}, RHS {norm}')
        return dict(assembly_s=assembled-start, pc_setup_s=prepared-assembled, solve_s=solved-prepared,
                    residual_s=perf_counter()-solved, iterations=self.ksp.getIterationNumber(),
                    reason=reason, residual=residual, rhs_norm=norm, preconditioner_switch=rebuilt)


class ScalarOseenMomentum:
    """One scalar Oseen matrix and lagged LU for both velocity components."""

    def __init__(self, form, dofs, component_map):
        from petsc4py import PETSc

        self.linear = OseenMomentum(form, dofs, lagged_factor=True)
        self.component_map = component_map
        self.vectors = [self.linear.rhs.duplicate() for _ in range(2)]
        self.result = self.linear.trace.duplicate()
        self.linear.matrix.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)

    def solve(self, rhs, target, boundary, helmholtz, phase, refresh=False):
        start = perf_counter()
        linear = self.linear
        matrix = linear.matrix
        matrix.zeroEntries()
        linear.assemble_matrix(matrix, linear.form)
        matrix.assemble()
        rhs_values = rhs.array.reshape(-1, 2)
        trace_values = boundary.reshape(-1, 2)
        for i, vector in enumerate(self.vectors):
            vector.array[:] = rhs_values[self.component_map, i]
            values = trace_values[self.component_map[linear.dofs], i]
            linear.trace.array[linear.dofs] = values
            matrix.mult(linear.trace, linear.check)
            vector.axpy(-1., linear.check)
            vector.array[linear.dofs] = values
        matrix.zeroRowsColumns(linear.dofs, diag=1.)
        assembled = perf_counter()
        rebuilt = phase != linear.phase or refresh
        if rebuilt:
            linear.preconditioner = matrix.copy()
            linear.phase = phase
        linear.ksp.setOperators(matrix, linear.preconditioner)
        linear.ksp.setUp()
        prepared = perf_counter()
        stages = []
        target_values = target.array.reshape(-1, 2)
        for i, vector in enumerate(self.vectors):
            tick = perf_counter()
            linear.ksp.solve(vector, self.result)
            solved = perf_counter()
            matrix.mult(self.result, linear.check)
            linear.check.axpy(-1., vector)
            residual, norm = linear.check.norm(), vector.norm()
            reason = int(linear.ksp.getConvergedReason())
            if reason <= 0 or not np.isfinite([residual, norm]).all() or residual > 1.1e-14+2e-10*norm:
                raise RuntimeError(f'Oseen component {i} failed: reason {reason}, residual {residual}, RHS {norm}')
            target_values[self.component_map, i] = self.result.array
            stages.append(dict(solve_s=solved-tick, residual_s=perf_counter()-solved,
                               iterations=linear.ksp.getIterationNumber(), reason=reason,
                               residual=residual, rhs_norm=norm))
        return dict(assembly_s=assembled-start, pc_setup_s=prepared-assembled,
                    solve_s=sum(stage['solve_s'] for stage in stages),
                    residual_s=sum(stage['residual_s'] for stage in stages),
                    iterations=sum(stage['iterations'] for stage in stages),
                    reason=min(stage['reason'] for stage in stages),
                    residual=float(np.hypot(*(stage['residual'] for stage in stages))),
                    rhs_norm=float(np.hypot(*(stage['rhs_norm'] for stage in stages))),
                    preconditioner_switch=rebuilt, components=stages)
