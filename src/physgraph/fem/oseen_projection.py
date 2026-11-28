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
