"""Fixed-system diagnostics and causal N1 initializers for the bounded M4 study."""
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


class CorrectionHistory:
    def __init__(self):
        self.values = []

    def accept(self, solver, step):
        fraction = next(row["fraction"] for row in step["line_search"] if row["status"] == "accepted")
        self.values = [*self.values[-1:], (step["step"], solver.correction_identity,
                                            fraction*solver.delta.array.copy())]

    def propose(self, system, name):
        if name == "preconditioner":
            return system.pc_guess()
        if name == "zero" or not self.values:
            return system.guess(np.zeros(system.shape))
        step, identity, previous = self.values[-1]
        if step != system.step-1 or identity != system.identity:
            raise ValueError("accepted correction does not precede this native current system")
        if name == "extrapolated" and len(self.values) == 2:
            old_step, old_identity, older = self.values[0]
            if old_step != system.step-2 or old_identity != identity:
                raise ValueError("extrapolation needs two chronological native corrections")
            return system.guess(2*previous-older)
        return system.guess(previous)


def independent_correction(system):
    """Independently run SciPy GMRES on J P^-1, using the unchanged PETSc factor."""
    matrix, rhs = system.matrix, system.rhs
    pc = system.solver.ksp.getPC()
    preconditioned = system.answer.duplicate()
    product = rhs.duplicate()
    source = rhs.duplicate()
    count = 0

    def action(values):
        source.array[:] = values
        pc.apply(source, preconditioned)
        matrix.mult(preconditioned, product)
        return product.array.copy()

    def iterate(_):
        nonlocal count
        count += 1

    try:
        operator = LinearOperator(matrix.getSize(), matvec=action, dtype=np.float64)
        initial = perf_counter()
        y, info = gmres(operator, system.right_hand_side, restart=45, maxiter=4,
                        rtol=5e-12, atol=2e-16, callback=iterate, callback_type="pr_norm")
        source.array[:] = y
        pc.apply(source, preconditioned)
        correction = preconditioned.array.copy()
        correction[system.fixed] = 0.
        preconditioned.array[:] = correction
        matrix.mult(preconditioned, product)
        product.axpy(-1., rhs)
        true = product.norm()
        threshold = 1.1e-14+2e-10*rhs.norm()
        if info or not np.isfinite(true) or true > threshold:
            raise RuntimeError(f"independent diagnostic correction failed: {info=} {true=}")
        return correction, dict(seconds=perf_counter()-initial, iterations=count, true_residual=true)
    finally:
        for vector in (preconditioned, product, source):
            vector.destroy()


def replay(system, make, *, explicit_nonzero=None, monitor=False):
    """Reuse the exact configured KSP and P with scratch vectors on a fixed J,b."""
    ksp, matrix, rhs = system.solver.ksp, system.matrix, system.rhs
    answer, residual = system.answer.duplicate(), rhs.duplicate()
    original_flag = ksp.getInitialGuessNonzero()
    if monitor and ksp.getMonitor():
        raise RuntimeError("fixed-system parity requires a private iteration monitor")
    seen = []
    started = perf_counter()
    try:
        proposal = None if make is None else make()
        constructed = perf_counter()
        if proposal is not None:
            values = proposal.values
            if (proposal.identity != system.identity or proposal.system_token is not system.token
                    or values.shape != system.shape or not np.isfinite(values).all() or np.any(values[system.fixed])):
                raise ValueError("incompatible diagnostic guess")
            answer.array[:] = values
        else:
            # A sentinel demonstrates that PETSc clears the configured default guess.
            answer.set(1.)
        inserted = perf_counter()
        flag = False if proposal is None else bool(np.any(proposal.values))
        if explicit_nonzero is not None:
            flag = explicit_nonzero
        rhs_norm = rhs.norm()
        initial = rhs_norm
        if flag:
            matrix.mult(answer, residual)
            residual.axpy(-1., rhs)
            initial = residual.norm()
        if monitor:
            ksp.setMonitor(lambda obj, it, value: seen.append(float(value)) if it == 0 else None)
        ksp.setInitialGuessNonzero(flag)
        # Keep the diagnostic monitor overhead out of the reported solve timing
        # comparison by enabling it on the designated parity sample only.
        solve_start = perf_counter()
        ksp.solve(rhs, answer)
        solved = perf_counter()
        answer.array[system.fixed] = 0.
        matrix.mult(answer, residual)
        residual.axpy(-1., rhs)
        final = residual.norm()
        reason = int(ksp.getConvergedReason())
        return dict(construction_s=constructed-started, check_insert_s=inserted-constructed,
                    initial_residual_s=solve_start-inserted, initial_true_residual=initial,
                    guard_accepts=initial<=rhs_norm, rhs_norm=rhs_norm, nonzero=flag,
                    ksp_initial_residual=seen[0] if seen else None, convergence_reason=reason,
                    true_final_residual=final, iterations=ksp.getIterationNumber(), solve_s=solved-solve_start,
                    complete_s=perf_counter()-started, extra_fallback_s=0.,
                    accepted=bool(reason>0 and final<=1.1e-14+2e-10*rhs_norm)), answer.array.copy()
    finally:
        if monitor:
            ksp.cancelMonitor()
        ksp.setInitialGuessNonzero(original_flag)
        answer.destroy()
        residual.destroy()


class FixedSystems:
    def __init__(self, config, start, history):
        self.config, self.start, self.history = config, start, history
        self.samples = []

    def __call__(self, system):
        offset = system.step-self.start
        if offset not in self.config["replay_offsets"]:
            return
        parity = offset == self.config["replay_offsets"][0]
        candidates = self.config["candidate_order"]
        if offset % 2 == 0:
            candidates = candidates[:1]+candidates[:0:-1]
        oracle, oracle_work = independent_correction(system)
        pressure = system.answer.duplicate()
        product = system.rhs.duplicate()
        try:
            pressure.set(0.)
            pressure.array[system.solver.pressure] = 1.
            system.matrix.mult(pressure, product)
            constant_pressure_action = product.norm()
        finally:
            pressure.destroy()
            product.destroy()
        if constant_pressure_action <= 0. or np.intersect1d(system.solver.pressure, system.fixed).size:
            raise RuntimeError("unexpected gauge or essential correction layout")
        results = {}
        for name in candidates:
            make = (None if name == "default" else
                    (lambda: system.guess(oracle)) if name == "oracle" else
                    (lambda: self.history.propose(system, name)))
            row, correction = replay(system, make, explicit_nonzero=True if name == "zero" else None,
                                     monitor=parity)
            difference = float(np.max(np.abs(correction-oracle)))
            row["correction_error_linf"] = difference
            if not row["accepted"] or difference > self.config["correction_atol"]:
                raise RuntimeError(f"{name} fixed-system correction failed parity at {system.step}")
            if parity and (row["ksp_initial_residual"] is None or not np.isclose(
                    row["ksp_initial_residual"], row["initial_true_residual"], rtol=2e-7, atol=1e-14)):
                raise RuntimeError(f"{name} PETSc iteration-zero residual differs at {system.step}")
            results[name] = row
        self.samples.append(dict(step=system.step, time=system.time, order=candidates, results=results,
                                 oracle=oracle_work, constant_pressure_action=constant_pressure_action))


def injected_guess(system, name, rng, stale_token):
    values = np.zeros(system.shape)
    if name == "gauge":
        return replace(system.guess(values), identity=replace(system.identity, pressure_datum="mean_zero"))
    if name == "stale_system":
        return replace(system.guess(values), system_token=stale_token)
    if name == "wrong_length":
        return system.guess(values[:-1])
    if name in ("nan", "inf", "essential"):
        values[system.fixed[0]] = {"nan": np.nan, "inf": np.inf, "essential": 1.}[name]
    else:
        free = np.ones(len(values), dtype=bool)
        free[system.fixed] = False
        values[free] = rng.standard_normal(np.count_nonzero(free))
        if name == "large":
            values *= 1e6
        elif name == "unfavorable":
            values *= 1e2
    return system.guess(values)
