"""Transactional natural-outlet BE/BDF2 convection experiments."""
from functools import cached_property
from time import perf_counter

import numpy as np

from physgraph.fem.coupled_oseen import PreparedCoupledOseen
from physgraph.fem.prepared_bdf2 import implicit_flow_residual
from physgraph.fem.mixed_correction_guess import CurrentCorrection, correction_identity, install_guess


ARMS = ("O0", "P1", "N1", "Nstar", "P1_to_Nstar")


class PreparedWakeStep(PreparedCoupledOseen):
    """Advance one physical time only after passing the arm's acceptance checks."""

    def __init__(self, mesh, case, dt, arm, *, max_divergence=.02, forcing=None, correction_initializer=None):
        from dolfinx import fem
        from dolfinx.fem import petsc
        import ufl

        if arm not in ARMS or not np.isfinite(max_divergence) or max_divergence <= 0.:
            raise ValueError("invalid convection arm or continuity limit")
        start = perf_counter()
        if correction_initializer is not None and (arm not in ("N1","Nstar") or not callable(correction_initializer)):
            raise ValueError("current correction initializer requires a Newton arm")
        self.correction_initializer = correction_initializer
        self.current_system_observer = None
        self.measure_opportunity = False
        self.arm = arm
        self.max_divergence = max_divergence
        self.uses_picard = arm in ("P1", "P1_to_Nstar")
        super().__init__(mesh,case,dt,forcing=forcing,prepare_picard=self.uses_picard)
        self.state = fem.Function(self.mixed_space)
        implicit = implicit_flow_residual(self.layout,self.state,case.viscosity)
        self.implicit_form = self.layout.form(implicit)
        self.nonlinear_rhs = self.rhs.duplicate()
        self.delta = self.answer.duplicate()
        self.free_momentum = np.setdiff1d(self.velocity,self.fixed_mixed)
        self.last_attempt = {}
        if arm not in ("O0", "P1"):
            self.jacobian_form = self.layout.form(ufl.derivative(implicit,self.state))
            self.jacobian = petsc.create_matrix(self.jacobian_form)
        self.data_setup_s = perf_counter()-start

    @cached_property
    def correction_identity(self):
        return correction_identity(self)

    def fields(self):
        u,p = super().fields()
        return u,p if self.step_number else None

    def load_timed_history(self,time,u,older_time,old,p,*,pressure_datum):
        # Check the full chronological trace before installing any state.
        layout = self.layout
        for at, field in ((time,u),(older_time,old)):
            if (not np.isfinite(at) or not isinstance(field,np.ndarray)
                    or field.shape != (len(self.space.points),2)):
                raise ValueError("invalid velocity history or endpoint time")
            layout.prescribe(at)
            native = field[layout.velocity_to_native].ravel()
            if not np.allclose(native[self.fixed],layout.velocity_bc.x.array[self.fixed],
                               rtol=0.,atol=1e-12):
                raise ValueError("history violates the prescribed velocity trace")
        super().load_timed_history(time,u,older_time,old,p,pressure_datum=pressure_datum)
        # A restart refactors from its own current operator.
        self.phase = None

    def _read_residual(self):
        start = perf_counter()
        residual = self.nonlinear_rhs
        residual.set(0.)
        self.assemble_vector(residual,self.implicit_form)
        residual.array[self.fixed_mixed] = 0.
        if self.measure_opportunity:
            self.last_attempt["rhs_assemblies_s"].append(perf_counter()-start)
        momentum = np.linalg.norm(residual.array[self.free_momentum])
        continuity = residual.array[self.pressure]
        weak = np.linalg.norm(continuity/np.sqrt(self.layout.pressure_weights.array))
        combined = residual.norm()
        self.last_attempt["nonlinear_residual_s"] += perf_counter()-start
        if not np.isfinite([momentum,weak,combined]).all():
            raise RuntimeError("nonfinite fully implicit residual")
        return dict(nonlinear_residual=combined,momentum_l2=float(momentum),
                    continuity_l2=float(np.linalg.norm(continuity)),weak_divergence=float(weak))

    def _checked_solve(self,matrix,rhs,answer,fixed,prescribed,phase,refresh,assembly,kind,*,initialize=None,retry_limit=1,observe=None):
        records = self.last_attempt["linear"]
        for retry in range(retry_limit+1):
            before = len(records)
            start = perf_counter()
            try:
                self._linear_trial(matrix,rhs,answer,fixed,prescribed,phase,refresh or retry>0,
                                   assembly if retry==0 else 0.,records,initialize=initialize,observe=observe)
            except RuntimeError as error:
                if len(records)==before:
                    records.append(dict(error=str(error),failed_s=perf_counter()-start,
                                        preconditioner_switch=bool(refresh or retry or self.phase!=phase),
                                        assembly_s=assembly if retry==0 else 0.))
                records[-1].update(kind=kind,retry=retry,status="failed")
                if retry==retry_limit:
                    raise
            else:
                records[-1].update(kind=kind,retry=retry,status="accepted")
                return

    def _oseen(self,startup,refresh):
        start = perf_counter()
        raw = None
        if self.uses_picard:
            self.rhs.set(0.)
            self.assemble_vector(self.rhs,self.rhs_form)
            raw = self.rhs.array.copy()
        fixed, prescribed = self._oseen_system(self.form,raw)
        self._checked_solve(self.matrix,self.rhs,self.answer,fixed,prescribed,startup,refresh,
                            perf_counter()-start,"oseen")
        if self.uses_picard:
            start = perf_counter()
            self.picard_velocity.x.array[:] = self.answer.array[self.velocity]
            fixed,prescribed = self._oseen_system(self.picard_form,raw)
            self._checked_solve(self.matrix,self.rhs,self.answer,fixed,prescribed,startup,False,
                                perf_counter()-start,"picard")
        self.state.x.array[:] = self.answer.array
        return self._read_residual()

    def _newton(self,startup,refresh,before,tolerance,initializer,retry_limit):
        start = perf_counter()
        self.jacobian.zeroEntries()
        self.assemble_matrix(self.jacobian,self.jacobian_form,bcs=self.bcs)
        self.jacobian.assemble()
        initialize = None
        if initializer is not None:
            telemetry = {}
            self.last_attempt.setdefault("initializers",[]).append(telemetry)

            def initialize(matrix,rhs,answer):
                return install_guess(initializer,CurrentCorrection(self,matrix,rhs,answer),telemetry)

        observe = None
        if self.current_system_observer is not None:
            def observe(matrix,rhs,answer):
                tick = perf_counter()
                self.current_system_observer(CurrentCorrection(self,matrix,rhs,answer))
                self.last_attempt["diagnostic_s"] = perf_counter()-tick

        self._checked_solve(self.jacobian,self.nonlinear_rhs,self.delta,self.fixed_mixed,0.,
                            startup,refresh,perf_counter()-start,"newton",
                            initialize=initialize,retry_limit=retry_limit,observe=observe)
        line_search_start = perf_counter()
        state = self.state.x.array
        initial = state.copy()
        for backtrack in range(13):
            fraction = .5**backtrack
            state[:] = initial-fraction*self.delta.array
            state[self.fixed_mixed] = self.layout.velocity_bc.x.array[self.fixed]
            try:
                metrics = self._read_residual()
            except RuntimeError:
                self.last_attempt["line_search"].append(dict(fraction=fraction,status="nonfinite"))
                continue
            value = metrics["nonlinear_residual"]
            accept = value<=tolerance or value<=(1.-1e-4*fraction)*before
            self.last_attempt["line_search"].append(dict(fraction=fraction,residual=value,
                                                         status="accepted" if accept else "rejected"))
            if accept:
                if self.measure_opportunity:
                    self.last_attempt["line_search_s"] = perf_counter()-line_search_start
                return metrics
        raise RuntimeError("nonlinear line search rejected all trials")

    def _trial(self,startup,refresh,initializer=None,retry_limit=1):
        if self.arm in ("O0","P1"):
            return self._oseen(startup,refresh),None

        layout = self.layout
        state = self.state.x.array
        state[self.velocity] = layout.previous.x.array if startup else (
            2.*layout.previous.x.array-layout.older.x.array)
        state[self.pressure] = layout.pressure.x.array
        state[self.fixed_mixed] = layout.velocity_bc.x.array[self.fixed]
        metrics = self._read_residual()
        initial = metrics["nonlinear_residual"]
        tolerance = 1e-12+1e-11*initial
        self.last_attempt["initial_nonlinear_residual"] = initial
        if self.arm=="P1_to_Nstar":
            metrics = self._oseen(startup,refresh)
            refresh = False
        if self.arm=="N1":
            return self._newton(startup,refresh,initial,tolerance,initializer,retry_limit),None
        for update in range(15):
            if metrics["nonlinear_residual"]<=tolerance:
                return metrics,tolerance
            metrics = self._newton(startup,refresh and update==0,metrics["nonlinear_residual"],tolerance,initializer,retry_limit)
        if metrics["nonlinear_residual"]<=tolerance:
            return metrics,tolerance
        raise RuntimeError("fully implicit Newton exceeded its correction budget")

    def _accepted_trial(self,startup,refresh,initializer=None,retry_limit=1):
        metrics,tolerance = self._trial(startup,refresh,initializer,retry_limit)
        state = self.state.x.array
        boundary = float(np.max(np.abs(state[self.fixed_mixed]-self.layout.velocity_bc.x.array[self.fixed])))
        if (not np.isfinite(state).all() or boundary>1e-12
                or metrics["weak_divergence"]>self.max_divergence):
            raise RuntimeError("trial state failed finite, boundary or weak-continuity checks")
        return metrics,tolerance,boundary

    def _attempt_record(self,time):
        record = dict(arm=self.arm,time=time,step=self.step_number+1,linear=[],line_search=[],nonlinear_residual_s=0.)
        if self.measure_opportunity:
            record["rhs_assemblies_s"] = []
        return record

    def step(self, *, refresh_preconditioner=False):
        start = perf_counter()
        time,startup = self._prepare_step()
        record = self.last_attempt = self._attempt_record(time)
        initializer = self.correction_initializer
        try:
            if initializer is None:
                metrics,tolerance,boundary = self._accepted_trial(startup,refresh_preconditioner)
            else:
                try:
                    metrics,tolerance,boundary = self._accepted_trial(startup,refresh_preconditioner,initializer,0)
                except RuntimeError as error:
                    record.update(status="failed",error=str(error),integrator_s=perf_counter()-start)
                    # _trial reconstructs its tentative iterate from the still accepted
                    # history. Refactor and allow one deterministic attempt at this step.
                    self.phase = None
                    failed = record
                    record = self.last_attempt = self._attempt_record(time)
                    record["learned_attempt"] = failed
                    metrics,tolerance,boundary = self._accepted_trial(startup,True,retry_limit=0)
        except RuntimeError as error:
            self.phase = None
            record.update(status="failed",error=str(error),integrator_s=perf_counter()-start)
            raise

        state = self.state.x.array
        layout = self.layout
        layout.velocity.x.array[:] = state[self.velocity]
        layout.pressure.x.array[:] = state[self.pressure]
        layout.older.x.array[:] = layout.previous.x.array
        layout.previous.x.array[:] = layout.velocity.x.array
        layout.step_number += 1
        record.update(status="accepted",pressure_time=time,boundary_error=boundary,
                      nonlinear_tolerance=tolerance,integrator_s=perf_counter()-start,**metrics)
        return record
