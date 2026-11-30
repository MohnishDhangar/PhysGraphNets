"""Bounded current-system opportunity and no-training engineering diagnostics."""
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from physgraph.experiments.flow_n1_m3 import _atomic, _json
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.io.manifest import environment_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def _timed_trial(system, guess, *, reuse=False):
    solver = system.solver
    matrix,rhs = system.matrix,system.rhs
    ksp = solver.ksp
    answer = system.answer.duplicate()
    residual = rhs.duplicate()
    flag = ksp.getInitialGuessNonzero()
    pc = ksp.getPC()
    try:
        start = perf_counter()
        guess = guess()
        y = guess.values.copy()
        y[system.fixed] = 0.
        answer.array[:] = y
        matrix.mult(answer,residual)
        residual.axpy(-1.,rhs)
        initial = residual.norm()
        installed = perf_counter()
        pc.setReusePreconditioner(reuse)
        ksp.setInitialGuessNonzero(bool(np.any(y)))
        ksp.solve(rhs,answer)
        solved = perf_counter()
        answer.array[system.fixed] = 0.
        matrix.mult(answer,residual)
        residual.axpy(-1.,rhs)
        final, norm = residual.norm(),rhs.norm()
        reason = int(ksp.getConvergedReason())
        return dict(initial_true_residual=initial,final_true_residual=final,iterations=ksp.getIterationNumber(),
                    nonzero=ksp.getInitialGuessNonzero(),reason=reason,construction_checks_s=installed-start,
                    solve_s=solved-installed,complete_s=perf_counter()-start,
                    passed=reason>0 and final<=1.1e-14+2e-10*norm),answer.array.copy()
    finally:
        ksp.setInitialGuessNonzero(flag)
        pc.setReusePreconditioner(False)
        answer.destroy()
        residual.destroy()


class CurrentSystemStudy:
    """Compare explicit guesses against the same PETSc operator, RHS, PC and tolerances."""

    def __init__(self):
        self.rows = []
        self.accepted = []

    def __call__(self, system):
        zero = lambda: system.guess(np.zeros(system.shape))
        previous = self.accepted[-1] if self.accepted else np.zeros(system.shape)
        older = self.accepted[-2] if len(self.accepted)>1 else previous
        start = perf_counter()
        indptr,indices,values = system.matrix.getValuesCSR()
        target = spsolve(csr_matrix((values,indices,indptr), shape=system.matrix.getSize()),system.right_hand_side)
        oracle_s = perf_counter()-start
        trials = dict()
        for key, guess, reuse in (
            ("zero",zero,False),
            ("previous",lambda:system.guess(previous),False),
            ("extrapolated",lambda:system.guess(2*previous-older),False),
            ("preconditioner",system.pc_guess,False),
            ("petsc_same_factor_reuse",zero,True),
            ("independent_oracle",lambda:system.guess(target),False),
        ):
            trials[key],_ = _timed_trial(system,guess,reuse=reuse)
        self.rows.append(dict(step=system.step,oracle_s=oracle_s,methods=trials))
        return zero()


def learning_ceiling(complete_s, ksp_s, graph_overhead_s=0.):
    if not 0 < ksp_s < complete_s or graph_overhead_s < 0:
        raise ValueError("invalid complete-request accounting")
    return dict(ksp_fraction=ksp_s/complete_s,
                removal_fraction_for_2x=(complete_s/2+graph_overhead_s)/ksp_s,
                optimistic_speedup=complete_s/(complete_s-ksp_s+graph_overhead_s))


def no_training(output, registry):
    """Four tiny trajectories through the real short CPU stack, without fitting."""
    import torch
    from physgraph.models.mixed_correction_graph import GraphCorrectionInitializer, MixedCorrectionGraph

    output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(4421)
    torch.set_num_threads(1)
    case, dt, level = CylinderFlowCase(), .005, 3
    started = perf_counter()
    mesh = cylinder_flow_mesh(case,level)
    measurements = {}
    trajectories = {}
    for label in ("default","zero","diagnostic","untrained_graph"):
        begin = perf_counter()
        solver = PreparedWakeStep(mesh,case,dt,"N1")
        graph = None
        if label=="zero":
            solver.correction_initializer = lambda system: system.guess(np.zeros(system.shape))
        elif label=="diagnostic":
            study = CurrentSystemStudy()
            solver.correction_initializer = study
        elif label=="untrained_graph":
            graph = GraphCorrectionInitializer(solver,case,MixedCorrectionGraph(),device="cpu")
            solver.correction_initializer = graph

        rows = []
        for i in range(4):
            row = solver.step(refresh_preconditioner=i==0)
            if label=="diagnostic":
                study.accepted.append(solver.delta.array.copy())
            if graph is not None:
                row["graph_runtime"] = graph.last_timings
            rows.append(row)
        trajectories[label] = solver.fields()
        measurements[label] = dict(complete_s=perf_counter()-begin,steps=rows,
                                   graph_preparation_s=None if graph is None else graph.mesh_preparation_s)

    equality = {label:all(np.array_equal(a,b) for a,b in zip(fields,trajectories["default"],strict=True))
                for label,fields in trajectories.items()}
    errors = {label:max(float(np.max(np.abs(a-b))) for a,b in zip(fields,trajectories["default"],strict=True))
              for label,fields in trajectories.items()}
    if not equality["zero"] or not equality["diagnostic"] or errors["untrained_graph"] > 1e-8:
        raise ValueError("zero-guess, captured-system or graph fallback trajectory failed")
    if len(study.rows)!=4 or not all(r["methods"]["independent_oracle"]["passed"] for r in study.rows):
        raise ValueError("independent current-system diagnostic is incomplete")
    historical = _json(registry)
    baseline = next(a for a in historical["level16"]["attempts"] if a["arm"]=="N1")
    level16 = learning_ceiling(baseline["request_s"],baseline["linear"]["solve_s"])
    rows = measurements["untrained_graph"]["steps"]
    overhead = [sum(r["graph_runtime"].values()) for r in rows]
    from physgraph.experiments.flow_m4_track_b import coarse_probe
    coarse = coarse_probe(case,dt)
    result = dict(schema=1,status="no_training_verified",stage="M5-0",
                  environment=environment_manifest(),case=case.name,mesh_level=level,
                  layout_sha256=solver.correction_identity.layout_sha256,velocity_dofs=len(solver.velocity),
                  pressure_dofs=len(solver.pressure),dt=dt,steps=4,
                  tests=dict(zero_guess_parity=equality["zero"],graph_rollback_linf=errors["untrained_graph"]),
                  trajectory_difference_linf=errors,measurements=measurements,current_systems=study.rows,
                  device="cpu",median_untrained_graph_path_s=median(overhead),
                  level16_arithmetic=level16,practical_complete_request_savings=None,
                  graph_fallbacks=sum("learned_attempt" in r for r in rows),
                  track_a="HOLD",track_b=coarse,track_c="HOLD",
                  reason="qualified workload savings and graph overhead are unmeasured",
                  wall_s=perf_counter()-started)
    _atomic(output/"manifest.json",result)
    return result
