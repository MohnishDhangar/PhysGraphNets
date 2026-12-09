"""Mixed frozen solves and consistent-mass projection on archived native fields."""
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.fem.flow_transfer import fe_error, field_mass
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from .block import Backend, BlockSolve, residual
from .intake import fixture, grid16, HISTORIES


def mixed(cache, case, gpu):
    grid = grid16()
    a, b, reference, free, split = fixture(cache, case, grid)
    n = len(grid.space.points)
    masses = [field_mass(grid.space, k) for k in (2, 1)]

    def score(x):
        delta = np.zeros(2*n + len(grid.mesh.nodes))
        delta[free] = x-reference
        v, p = delta[:2*n].reshape(2,n).T, delta[2*n:]
        check = residual(a,b,x,split)
        maximum = float(np.max(np.abs(delta)))
        return dict(residual=check, max_coefficient_error=maximum,
                    velocity_fe_l2=float(np.sqrt(np.sum(v*(masses[0]@v)))),
                    pressure_fe_l2=float(np.sqrt(p@(masses[1]@p))),
                    passed=check["accepted"] and maximum <= 1e-9)

    backend = Backend(gpu)
    t = backend.now()
    solver = BlockSolve(a,split,backend)
    first, cold = solver.solve(b)
    cold_score = score(first)
    elapsed = backend.now()-t
    tick = backend.now()
    again, warm = solver.solve(b)
    warm_score = score(again)
    warm_total = backend.now()-tick
    result = dict(case=case, split=int(split), pressure_rows=len(b)-int(split),
                  relative_nonsymmetry=float(np.linalg.norm((a-a.T).data)/np.linalg.norm(a.data)),
                  stored=residual(a,b,reference,split), setup=solver.setup,
                  first=dict(**cold, **cold_score, request_with_scoring_s=elapsed),
                  reused=dict(**warm, **warm_score, request_with_scoring_s=warm_total),
                  passed=cold_score["passed"] and warm_score["passed"])
    if gpu:
        # Isolate the cost of copying values into an already-allocated CSR.
        # Only a transfer diagnostic; factors are not reused across changed operators.
        tick = backend.now()
        solver.a.data.set(a.data)
        result["same_pattern_value_copy_s"] = backend.now()-tick
    if not gpu:
        t = perf_counter()
        direct = splu(a.tocsc())
        setup = perf_counter()-t
        t = perf_counter()
        answer = direct.solve(b)
        duration = perf_counter()-t
        result["superlu"] = dict(setup_s=setup,solve_s=duration,**score(answer))
        result["passed"] &= result["superlu"]["passed"]
        try:
            from petsc4py import PETSc
        except ImportError:
            result["mumps"] = {"status":"unavailable"}
        else:
            if PETSc.Sys.hasExternalPackage("mumps"):
                from physgraph.experiments.stage3a_petsc import run_case
                control = run_case(PETSc,a,b,reference,"aij",1)
                result["mumps"] = control
                result["passed"] &= control["status"] == "passed"
            else:
                result["mumps"] = {"status":"unavailable"}
    return result


def projection_checks(checker, fixed, field, ref, got, p, time_s):
    actual = checker.check(got,p,time_s)
    baseline = checker.check(ref,p,time_s)
    obs = {k: abs(actual[k]-baseline[k]) for k in ("net_flux","pressure_difference","lift","drag")}
    error = float(np.max(abs(got-ref)))
    trace = float(np.max(abs(got[fixed]-field[fixed])))
    mass = checker.ops.mass_scalar
    return dict(max_coefficient_error=error, correction_mass_l2=fe_error(mass,got,field)["l2"],
                parity_mass_l2=fe_error(mass,got,ref)["l2"], trace_change=trace,
                reference=baseline, diagnostics=actual, observable_discrepancies=obs,
                passed=bool(np.isfinite(got).all() and error<=1e-9 and trace==0.
                            and actual["weak_divergence"]<=1e-8 and actual["boundary_error"]<=1e-12
                            and max(obs.values())<=1e-9))


def projection(cache, gpu):
    grid = grid16()
    chk = ScreenChecks(grid.space,grid.case)
    ops = chk.ops
    fixed = np.unique(np.concatenate(list(chk.fixed.values())))
    t = perf_counter()
    direct = PrescribedTraceVelocityProjection(ops,fixed)
    direct_setup = perf_counter()-t
    idx = np.r_[direct.free,2*ops.nv+np.arange(ops.np)]
    a = ops.saddle(ops.mass,mean_gauge=False)[idx][:,idx].tocsr()
    backend = Backend(gpu)
    solver = BlockSolve(a,len(direct.free),backend)
    fields = {}
    for label, name in zip(("startup","wake"),HISTORIES):
        with np.load(cache/"raw"/name/"request/fields_history.npz",allow_pickle=False) as d:
            if str(d["mesh_sha256"]) != mesh_fingerprint(grid.mesh):
                raise ValueError("archived field mesh mismatch")
            fields[label] = (d["velocity"],d["pressure"],float(d["step"])*float(d["dt"]))
    u,p,t = fields["wake"]
    rng = np.random.default_rng(615)
    noise = rng.standard_normal(u.shape)
    noise[fixed] = 0
    fields["divergent"] = (u+.01*noise,p,t)
    fields["near_feasible"] = (direct.project(u)+1e-15*noise,p,t)
    rows = {}
    for label,(field,p,t) in fields.items():
        tick = perf_counter()
        ref = direct.project(field)
        direct_s = perf_counter()-tick
        tick = backend.now()
        div = ops.divergence@field.T.ravel()
        rhs = np.r_[np.zeros(len(direct.free)), -div]
        solution, timings = solver.solve(rhs)
        new = field.T.flatten()
        new[direct.free] += solution[:len(direct.free)]
        got = new.reshape(2,-1).T
        elapsed = backend.now()-tick
        check = residual(a,rhs,solution,len(direct.free))
        quality = projection_checks(chk,fixed,field,ref,got,p,t)
        rows[label] = dict(time_s=t, original_divergence=float(np.linalg.norm(div)),
                           direct_s=direct_s, candidate_s=elapsed, timings=timings,
                           kkt_residual=check, **quality)
    return dict(passed=all(r["passed"] and r["kkt_residual"]["accepted"] for r in rows.values()),
                direct_setup_s=direct_setup, candidate_setup=solver.setup, fields=rows)
