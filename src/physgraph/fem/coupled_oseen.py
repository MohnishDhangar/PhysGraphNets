"""Residual-controlled mixed Taylor–Hood solve for BE/BDF2 Oseen."""
from time import perf_counter

import numpy as np

from physgraph.fem.prepared_bdf2 import mixed_layout
from physgraph.fem.split_flow import SplitFlow


class PreparedCoupledOseen:
    """Converged algebraic pressure coupling with a selectable pressure space.

    The full P1 space gives the natural zero-conormal outlet. The Q0 variant
    constrains outlet pressure and its test rows to isolate algebraic coupling
    at the historical split solver's pressure trace.
    """

    def __init__(self, mesh, case, dt, *, pressure_space="natural", forcing=None, prepare_picard=False):
        from dolfinx import fem, mesh as dxmesh
        from dolfinx.fem import petsc
        from petsc4py import PETSc
        import ufl

        if pressure_space not in ("natural", "zero_outlet"):
            raise ValueError("unknown coupled Oseen pressure space")
        self.pressure_space = pressure_space
        start = perf_counter()
        layout = SplitFlow(mesh,dt=dt,viscosity=case.viscosity,boundary_velocity=case.boundary_velocity,
                           prepare_operators=False,forcing=forcing)
        self.layout, self.space, self.dt = layout, layout.space, dt
        mixed, self.velocity, self.pressure, velocity_bc, self.fixed = mixed_layout(layout)
        self.fixed_mixed = self.velocity[self.fixed]
        self.bcs = [velocity_bc]
        if pressure_space == "zero_outlet":
            q_space, _ = mixed.sub(1).collapse()
            facets = dxmesh.exterior_facet_indices(layout.domain.topology)
            outlet = fem.locate_dofs_topological((mixed.sub(1), q_space),1,
                                                  facets[layout.facet_names=="right"])
            self.bcs.append(fem.dirichletbc(fem.Function(q_space),outlet,mixed.sub(1)))
        u,p = ufl.TrialFunctions(mixed)
        v,q = ufl.TestFunctions(mixed)
        history = layout.history[0]*layout.previous + layout.history[1]*layout.older
        dx = layout.dx

        def oseen_form(convect):
            return layout.form((ufl.inner(u/layout.scale + ufl.dot(ufl.grad(u),convect),v)
                                + case.viscosity*ufl.inner(ufl.grad(u),ufl.grad(v))
                                - p*ufl.div(v) - q*ufl.div(u))*dx)

        self.form = oseen_form(layout.convecting_velocity)
        if prepare_picard:
            self.picard_velocity = fem.Function(layout.velocity.function_space)
            self.picard_form = oseen_form(self.picard_velocity)
        self.mixed_space = mixed
        self.rhs_form = layout.form(ufl.inner(history/layout.scale+layout.force,v)*dx)
        self.matrix = petsc.create_matrix(self.form)
        self.matrix.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN,True)
        self.rhs = self.matrix.createVecLeft()
        self.answer = self.matrix.createVecRight()
        self.trace = self.answer.duplicate()
        self.trace.set(0.)
        self.residual = self.rhs.duplicate()
        self.ksp = PETSc.KSP().create(self.matrix.comm)
        self.ksp.setType("gmres")
        self.ksp.setGMRESRestart(45)
        self.ksp.setPCSide(PETSc.PC.Side.RIGHT)
        self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        self.ksp.setTolerances(rtol=1e-10,atol=1e-14,max_it=150)
        pc = self.ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        self.phase = None
        self.preconditioner = None
        self.data_setup_s = perf_counter()-start
        self.assemble_matrix = petsc.assemble_matrix
        self.assemble_vector = petsc.assemble_vector

    @property
    def step_number(self):
        return self.layout.step_number

    def fields(self):
        return self.layout.fields()

    def load_timed_history(self,time,u,older_time,old,p,*,pressure_datum):
        if self.pressure_space == "zero_outlet":
            self.layout.load_timed_history(time,u,older_time,old,p,pressure_datum=pressure_datum)
            return
        if not np.isfinite([time,older_time]).all() or min(time,older_time)<0.:
            raise ValueError("history times must be finite and nonnegative")
        step = round(time/self.dt)
        expected = (step*self.dt,max(0,step-1)*self.dt)
        if not np.allclose([time,older_time],expected,rtol=0.,atol=1e-13):
            raise ValueError("history intervals must match the prepared integrator timestep")
        if pressure_datum!="natural" or (p is None)!=(step==0) or (step==0 and not np.array_equal(u,old)):
            raise ValueError("native natural-traction history and pressure availability required")
        self.layout.load_history(step,u,old,np.zeros(len(self.pressure)) if p is None else p,
                                 enforce_datum=False)

    def _prepare_step(self):
        layout = self.layout
        time = (self.step_number+1)*self.dt
        startup = self.step_number==0
        layout.time.value = time
        layout.scale.value = self.dt if startup else self.dt/1.5
        layout.history.value[:] = [1.,0.] if startup else [4./3.,-1./3.]
        layout.advection.value[:] = [1.,0.] if startup else [2.,-1.]
        layout.prescribe(time)
        return time, startup

    def _oseen_system(self, form, raw_rhs=None):
        layout = self.layout
        self.matrix.zeroEntries()
        self.assemble_matrix(self.matrix,form)
        self.matrix.assemble()
        if raw_rhs is None:
            self.rhs.set(0.)
            self.assemble_vector(self.rhs,self.rhs_form)
        else:
            self.rhs.array[:] = raw_rhs
        fixed = self.fixed_mixed
        prescribed = layout.velocity_bc.x.array[self.fixed]
        self.trace.array[fixed] = prescribed
        if self.pressure_space=="zero_outlet":
            fixed = np.r_[fixed,self.pressure[layout.outlet_dofs]]
        self.matrix.zeroRowsColumns(fixed,diag=1.,x=self.trace,b=self.rhs)
        return fixed, self.trace.array[fixed]

    def _linear_trial(self,matrix,rhs,answer,fixed,prescribed,phase,refresh,assembly_s,records,*,initialize=None,observe=None):
        start = perf_counter()
        rebuild = self.phase != phase or refresh
        if rebuild:
            self.preconditioner = matrix.copy()
            self.phase = phase
        self.ksp.setOperators(matrix,self.preconditioner)
        self.ksp.setUp()
        prepared = solve_start = perf_counter()
        if observe is not None:
            observe(matrix,rhs,answer)
            solve_start = perf_counter()
        if initialize is None:
            self.ksp.solve(rhs,answer)
        else:
            previous = self.ksp.getInitialGuessNonzero()
            try:
                self.ksp.setInitialGuessNonzero(initialize(matrix,rhs,answer))
                solve_start = perf_counter()
                self.ksp.solve(rhs,answer)
            finally:
                self.ksp.setInitialGuessNonzero(previous)
        solved = perf_counter()
        answer.array[fixed] = prescribed
        matrix.mult(answer,self.residual)
        self.residual.axpy(-1.,rhs)
        reason = int(self.ksp.getConvergedReason())
        residual,norm = self.residual.norm(),rhs.norm()
        valid = bool(reason>0 and np.isfinite([residual,norm]).all() and residual<=1.1e-14+2e-10*norm)
        row = dict(assembly_s=assembly_s,pc_setup_s=prepared-start,solve_s=solved-solve_start,
                   residual_s=perf_counter()-solved,residual=float(residual) if np.isfinite(residual) else None,
                   rhs_norm=float(norm) if np.isfinite(norm) else None,
                   reason=reason,iterations=self.ksp.getIterationNumber(),preconditioner_switch=rebuild,
                   linear_accepted=valid)
        if initialize is not None:
            row["initializer_s"] = solve_start-prepared
        records.append(row)
        if not valid:
            raise RuntimeError(f'coupled flow solve failed: reason {reason}, residual {residual}, RHS {norm}')
        return row

    def step(self, *, refresh_preconditioner=False):
        start = perf_counter()
        layout = self.layout
        time, startup = self._prepare_step()
        fixed,prescribed = self._oseen_system(self.form)
        row = self._linear_trial(self.matrix,self.rhs,self.answer,fixed,prescribed,startup,
                                 refresh_preconditioner,perf_counter()-start,[])
        layout.velocity.x.array[:] = self.answer.array[self.velocity]
        layout.pressure.x.array[:] = self.answer.array[self.pressure]
        layout.divergence_rhs.set(0.)
        layout.assemble_vector(layout.divergence_rhs,layout.divergence_form)
        div = layout.divergence_rhs.array
        divergence = float(np.linalg.norm(div/np.sqrt(layout.pressure_weights.array)))
        layout.older.x.array[:] = layout.previous.x.array
        layout.previous.x.array[:] = layout.velocity.x.array
        layout.step_number += 1
        return dict(row,time=time,pressure_time=time,step=layout.step_number,
                    weak_divergence=divergence,boundary_error=0.,integrator_s=perf_counter()-start)



class OutletPressureRestriction:
    """Consistent mass projection into P1 with a homogeneous outlet trace."""

    def __init__(self,space):
        from scipy.sparse.linalg import splu

        from physgraph.fem.flow_transfer import field_mass

        mesh = space.mesh
        outlet = np.unique(mesh.boundary_edges[mesh.boundary_edge_tags=="right"])
        if not len(outlet):
            raise ValueError("pressure restriction requires a tagged outlet")
        self.free = np.setdiff1d(np.arange(len(mesh.nodes)),outlet)
        mass = field_mass(space,1)
        self.lifting = mass[self.free,:].tocsr()
        self.factor = splu(self.lifting[:,self.free].tocsc())

    def project(self,pressure):
        pressure = np.asarray(pressure)
        if pressure.shape != (self.lifting.shape[1],) or not np.isfinite(pressure).all():
            raise ValueError("pressure restriction requires finite native P1 coefficients")
        out = np.zeros_like(pressure,dtype=float)
        out[self.free] = self.factor.solve(self.lifting @ pressure)
        return out
