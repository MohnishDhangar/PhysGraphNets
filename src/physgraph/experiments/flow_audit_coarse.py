"""Factorial history replay and level-4 representation diagnostics."""
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_failure_audit import FrameAudit
from physgraph.evaluation.flow_pignn import evaluate_flow
from physgraph.experiments.flow_model_screen import _solver
from physgraph.fem.flow_audit_transfer import TransferCeiling
from physgraph.fem.flow_transfer import field_interpolator, obstacle_mask, velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection, PrescribedTraceVelocityProjection
from physgraph.models.coarse_momentum import BoundedMomentumFlux, MomentumFluxGraph


def _trace(velocity, monitor, time):
    for tag, indices in monitor.fixed.items():
        velocity[indices] = monitor.case.boundary_velocity[tag](monitor.space.points[indices], time)
    return velocity


def _observables(audit, series, reference, protocol):
    scored, truth = series[1:], reference[1:]
    times = [step[0] for step in truth]
    predicted = dict(velocity=np.asarray([x[1] for x in scored]), pressure=np.asarray([x[2] for x in scored]))
    target = dict(velocity=np.asarray([x[1] for x in truth]), pressure=np.asarray([x[2] for x in truth]))
    diagnostics = [audit.monitor.check(u,p,t) for t,u,p in scored]
    controls = [audit.monitor.check(u,p,t) for t,u,p in truth]
    return evaluate_flow(audit.monitor, times, predicted, target, diagnostics, controls, protocol)


def _series(seed, dt):
    t0 = seed["start"]*dt
    return [(t0, seed["previous"], seed["prior"] if t0 else None), *zip(
        seed["times"], seed["truth"]["velocity"], seed["truth"]["pressure"], strict=True)]


def _momentum_defect(ops, history, wanted, dt, time):
    current, older, _ = history
    u, p = wanted
    previous = current if time == dt else 2*current-older
    derivative = (u-current)/dt if time == dt else (1.5*u-2*current+.5*older)/dt
    w = ops.basis @ previous[ops.space.cells]
    grad_u = np.einsum("tqid,tic->tqcd", ops.grad, u[ops.space.cells])
    convection = ops.scatter(ops.weighted_basis_transpose @ np.einsum("tqcd,tqd->tqc", grad_u, w))
    return ops.mass @ derivative.T.ravel()+ops.viscous @ u.T.ravel()+convection+ops.divergence.T @ p


def coarse_audit(case, fine, coarse, fine_seeds, coarse_seeds, protocol, weights, repetitions):
    start = perf_counter()
    cs, fs = taylor_hood_space(coarse), taylor_hood_space(fine)
    tick = perf_counter()
    ac, af = FrameAudit(cs, case), FrameAudit(fs, case)
    monitor_s = perf_counter()-tick
    dt = protocol["sample_dt"]
    archive_dt = protocol["reference_dt"]
    setup = perf_counter()
    pu, pp = velocity_pressure_interpolators(cs, fs)
    ru = field_interpolator(fs, cs.points, 2, zero_extensions=obstacle_mask(cs))
    rp = field_interpolator(fs, coarse.nodes, 1)
    transfer_s = perf_counter()-setup
    fixed_c = np.unique(np.concatenate(list(ac.monitor.fixed.values())))
    fixed_f = np.unique(np.concatenate(list(af.monitor.fixed.values())))
    probe = np.zeros(len(fine.nodes))
    for sign, (idx, values) in zip((1., -1.), af.monitor.probes, strict=True):
        probe[idx] += sign*values
    setup = perf_counter()
    ceiling = TransferCeiling(pu, pp, af.mass_u, af.mass_p, fixed_c, fixed_f)
    ceiling_s = perf_counter()-setup
    setup = perf_counter()
    projector = PrescribedTraceVelocityProjection(af.monitor.ops, fixed_f)
    projection_setup_s = perf_counter()-setup
    setup = perf_counter()
    diagonal = DiagonalMassVelocityProjection(af.monitor.ops, fixed_f)
    diagonal_setup_s = perf_counter()-setup

    def restrict(state):
        t, u, p = state
        return t, _trace(ru @ u, ac.monitor, t), None if p is None else rp @ p

    def lift(state):
        t,u,p = state
        return t, _trace(pu @ u, af.monitor, t), None if p is None else pp @ p

    def collect(series, fine_truth, coarse_truth):
        return [dict(fine=af.frame(*lift(row), *truth[1:]),
                     coarse=ac.frame(*row, *native[1:])) for row, truth, native in zip(
                         series, fine_truth, coarse_truth, strict=True)]

    def conversion(p, policy):
        if p is None:
            return np.zeros(len(coarse.nodes))
        value = p.copy()
        if policy == "outlet_zero":
            value[ac.outlet] = 0.
        elif policy == "outlet_mean_shift":
            value -= value[ac.outlet].mean()
        elif policy != "raw":
            raise ValueError("unknown pressure conversion")
        return value

    setup = perf_counter()
    solver = _solver(coarse, case, dt)
    solver_setup_s = perf_counter()-setup
    graph = MomentumFluxGraph(cs)
    # One contiguous level-4 trajectory obtains an Oseen native wake history.
    # Retain t=5.98 and 6 exactly. The pressure initialization is internal BE zero.
    wake_step = round(protocol["horizons"][1][0]/dt)
    refresh = round(protocol["factor_refresh_seconds"]/dt)
    tick = perf_counter()
    older = None
    for i in range(wake_step):
        solver.step(refresh_preconditioner=i % refresh == 0)
        if solver.step_number == wake_step-1:
            older = solver.fields()[0]
    native_wake_u, native_wake_p = solver.fields()
    contiguous_s = perf_counter()-tick
    windows = []
    for i, (fine_seed, coarse_seed) in enumerate(zip(fine_seeds, coarse_seeds, strict=True)):
        truth = _series(fine_seed, archive_dt)
        coarse_truth = _series(coarse_seed, archive_dt)
        restricted = [restrict(row) for row in truth]
        t0 = truth[0][0]
        window = dict(initial_time=t0, rows={}, oracle={}, costs={})
        windows.append(window)
        window["rows"]["coarse_bdf2"] = dict(frames=collect(coarse_truth, truth, restricted))
        window["rows"]["restricted_exact_per_frame"] = dict(frames=collect(restricted, truth, restricted))
        # Best in the actual lifted span with coarse and fine prescribed traces.
        least = [(t, ceiling.velocity(u, restricted[k][1]), None if p is None else ceiling.pressure(p))
                 for k,(t,u,p) in enumerate(truth)]
        probe_exact = [(t,u,None if p is None else ceiling.pressure(truth[k][2],probe=probe))
                       for k,(t,u,p) in enumerate(least)]
        for name, series in (("nodal", restricted), ("l2_best", least), ("l2_best_exact_probe", probe_exact)):
            lifted = [lift(row) for row in series]
            window["oracle"][name] = dict(aggregate=_observables(af, lifted, truth, protocol),
                frames=collect(series, truth, restricted))
            durations = []
            for _ in range(repetitions):
                tick = perf_counter()
                projected = [(t, projector.project(u), p) for t,u,p in lifted[1:]]
                durations.append(perf_counter()-tick)
            final = [lifted[0], *projected]
            window["oracle"][name+"_projected"] = dict(aggregate=_observables(af, final, truth, protocol),
                frames=[af.frame(*row,*target[1:]) for row,target in zip(final,truth,strict=True)],
                projection_apply_eight_s=durations)

        # Explicit compatible-outlet oracle: still supplied from fine truth.
        zero_outlet = [restricted[0], *((t,u,conversion(p,"outlet_zero")) for t,u,p in restricted[1:])]
        for label, rows in (("nodal", restricted), ("nodal_zero_outlet", zero_outlet)):
            lifted = [lift(row) for row in rows]
            projected = [lifted[0], *((t,diagonal.project(u),p) for t,u,p in lifted[1:])]
            window["oracle"][label+"_diagonal"] = dict(aggregate=_observables(af, projected, truth, protocol),
                    frames=[af.frame(*row,*target[1:]) for row,target in zip(projected,truth,strict=True)])

        older_fine = _trace(ru @ fine_seed["older"], ac.monitor, max(0.,t0-dt))
        cases = {"archived_bdf2": (coarse_seed["previous"], coarse_seed["older"], coarse_truth[0][2]),
                 "restricted_fine": (restricted[0][1], older_fine, restricted[0][2])}
        if i == 1:
            cases["native_oseen"] = (native_wake_u, older, native_wake_p)
            window["pressure_intervention"] = {name: ac.pressure_profile(conversion(coarse_truth[0][2], name))
                for name in ("raw", "outlet_zero", "outlet_mean_shift")}
        else:
            cases["native_oseen"] = cases["archived_bdf2"]
        window["history_times"] = [max(0.,t0-dt),t0]
        if i and not np.isclose(window["history_times"][1]-window["history_times"][0], dt, atol=1e-14):
            raise ValueError("coarse seed timestep mismatch")
        for label,(u,old,p) in cases.items():
            for arm in ("native", "zero", "fitted"):
                sample = weights["weights"] if arm == "fitted" else [0.]*3
                model = BoundedMomentumFlux(graph, sample, case.peak_speed, weights["advective_load_cap"])
                # The lifted BDF2 branches explicitly use the historical
                # outlet-node diagnostic. Native Oseen does not convert pressure.
                history_pressure = conversion(p,"outlet_zero") if label != "native_oseen" else p
                solver.load_timed_history(t0, u, max(0.,t0-dt), old,
                    None if t0 == 0 else history_pressure, pressure_datum="zero_outlet")
                series = [(t0,u,None if t0 == 0 else history_pressure)]
                load_rows, timers = [], []

                def capture(flow):
                    load = model(flow)
                    used = np.linalg.norm(load)
                    _, wanted_u, wanted_p = restricted[len(series)]
                    defect = _momentum_defect(ac.monitor.ops,
                        (previous, prior_velocity, history_pressure), (wanted_u,wanted_p), dt, time)
                    n = len(cs.points)
                    free = np.setdiff1d(np.arange(n),fixed_c)
                    target = -defect.reshape(2,n).T[free]
                    required = np.linalg.norm(target)
                    dot_norm = np.linalg.norm(load[free])*required
                    load_rows.append(dict(time=float(time), correction_l2=float(used),
                        native_advection_l2=float(np.linalg.norm(flow.advection_rhs.array)),
                        required_unsplit_residual_l2=float(required),
                        cosine_to_negative_unsplit_residual=float(np.sum(load[free]*target)/dot_norm)
                        if dot_norm else None))
                    return load

                for k,time in enumerate(fine_seed["times"]):
                    previous,prior_velocity = series[-1][1], old if k == 0 else series[-2][1]
                    tick = perf_counter()
                    row = solver.step(closure=None if arm=="native" else capture, refresh_preconditioner=k % refresh == 0)
                    if not np.isclose(row["time"], time, rtol=0, atol=1e-14):
                        raise ValueError("coarse solve advanced the wrong physical time")
                    timers.append(perf_counter()-tick)
                    series.append((time,*solver.fields()))
                name = f"{label}_{arm}"
                window["rows"][name] = dict(frames=collect(series, truth, restricted),
                    aggregate=_observables(af, [lift(row) for row in series], truth, protocol),
                    load_audit=load_rows, diagnostic_step_s=timers, capped_steps=model.capped_steps)
                if arm == "native":
                    native_series = series
                elif arm == "zero":
                    window["rows"][name]["identity_error"] = max(float(np.max(np.abs(a[j]-b[j])))
                        for a,b in zip(series[1:],native_series[1:],strict=True) for j in (1,2))
    return dict(windows=windows, stages=dict(monitor_setup_s=monitor_s, transfer_setup_s=transfer_s,
        best_in_span_setup_s=ceiling_s, fine_projection_setup_s=projection_setup_s, diagonal_setup_s=diagonal_setup_s,
        coarse_solver_setup_s=solver_setup_s, contiguous_native_wake_s=contiguous_s),
        native_wake_steps=wake_step, elapsed_s=perf_counter()-start)
