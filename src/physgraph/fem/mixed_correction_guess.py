"""Opt-in guesses for a specific assembled natural-pressure Newton correction."""
from dataclasses import dataclass
from functools import cached_property
import hashlib
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class CorrectionIdentity:
    mesh_sha256: str
    layout_sha256: str
    dt: float
    pressure_datum: str = "natural"


@dataclass(frozen=True)
class CorrectionGuess:
    identity: CorrectionIdentity
    system_token: object
    values: np.ndarray


def _readonly(values):
    result = values.copy()
    result.flags.writeable = False
    return result


class CurrentCorrection:
    """One assembled system. Expose copies and bounded preconditioner application."""

    def __init__(self, solver, matrix, rhs, answer):
        self.solver = solver
        self.matrix = matrix
        self.rhs = rhs
        self.answer = answer
        self.identity = solver.correction_identity
        self.token = object()
        self.step = solver.step_number+1
        self.time = self.step*solver.dt

    @cached_property
    def right_hand_side(self):
        return _readonly(self.rhs.array)

    @cached_property
    def trial(self):
        return _readonly(self.solver.state.x.array)

    @property
    def fixed(self):
        return _readonly(self.solver.fixed_mixed)

    @property
    def shape(self):
        return self.answer.array.shape

    def guess(self, values):
        return CorrectionGuess(self.identity, self.token, values)

    def pc_guess(self):
        result = self.answer.duplicate()
        try:
            self.solver.ksp.getPC().apply(self.rhs,result)
            value = result.array.copy()
            value[self.solver.fixed_mixed] = 0.
            return self.guess(value)
        finally:
            result.destroy()


def correction_identity(solver):
    from physgraph.experiments.flow_reference import mesh_fingerprint

    layout = solver.layout
    digest = hashlib.sha256()
    for indices in (solver.velocity,solver.pressure,solver.fixed_mixed,
                    layout.velocity_to_canonical,layout.pressure_to_canonical):
        digest.update(np.asarray(indices,dtype="<i8").tobytes()+b"\0")
    return CorrectionIdentity(mesh_fingerprint(solver.space.mesh),digest.hexdigest(),solver.dt)


def install_guess(provider, system, telemetry):
    """Check identity, homogeneous trace, and the true residual of the current system."""
    started = perf_counter()
    try:
        guess = provider(system)
        made = perf_counter()
        if (not isinstance(guess,CorrectionGuess) or guess.identity!=system.identity
                or guess.system_token is not system.token):
            raise ValueError("guess was not produced for this mesh, layout, timestep and current system")
        values = guess.values
        if (not isinstance(values,np.ndarray) or values.shape!=system.shape or values.dtype!=np.float64
                or not np.isfinite(values).all() or np.any(values[system.fixed])):
            raise ValueError("invalid native correction shape, precision, finite values or homogeneous trace")
        before_insert = perf_counter()
        system.answer.array[:] = values
        inserted = perf_counter()
        residual = system.solver.residual
        system.matrix.mult(system.answer,residual)
        residual.axpy(-1.,system.rhs)
        initial, zero = residual.norm(), system.rhs.norm()
        telemetry.update(construction_s=made-started, constraints_s=before_insert-made,
                         insertion_s=inserted-before_insert, initial_residual_s=perf_counter()-inserted)
        if np.isfinite([initial,zero]).all():
            telemetry.update(initial_true_residual=initial, zero_true_residual=zero)
        if not np.isfinite([initial,zero]).all() or initial > zero:
            raise ValueError("current true initial residual exceeds the zero-guess residual")
        telemetry.update(status="installed", construction_s=made-started, validation_s=perf_counter()-made,
                         initial_true_residual=initial,zero_true_residual=zero,nonzero=bool(np.any(values)))
        return telemetry["nonzero"]
    except Exception as error:
        telemetry.update(status="rejected",reason=f"{type(error).__name__}: {error}",total_s=perf_counter()-started)
        raise RuntimeError("opt-in current correction rejected") from error
