"""Profile a bounded family of algebraic systems. No solver steps or saved trajectories."""

import csv
import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .geometry import check, digest
from .historical import BASE, SPEC
from .records import sha


def ledger(path=BASE / "resource_measurements.csv"):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    report = {}
    for job in sorted({r["job"] for r in rows}):
        r = max((v for v in rows if v["job"] == job), key=lambda v: int(v["steps"]))
        total = float(r["measured_blocks_s"])
        split = {
            k: float(r[k])
            for k in [
                "assembly_s",
                "pc_setup_s",
                "solve_s",
                "checkpoint_s",
                "diagnostics_s",
            ]
        }
        split["unassigned_s"] = total - sum(split.values())
        check(split["unassigned_s"] >= 0, "invalid or overlapping time counters")
        report[job] = dict(
            seconds=total,
            steps=int(r["steps"]),
            refreshes=int(r["refreshes"]),
            peak_KiB=int(r["peak_KiB"]),
            p50_step_s=float(r["p50_s"]),
            p95_step_s=float(r["p95_s"]),
            components=split,
            fraction={k: v / total for k, v in split.items()},
        )
    return report


def observed_steps(work, job):
    """Profile the A/B ledger by observed refresh flag, with all history pins checked."""
    from collections import Counter

    from physgraph.foundation.records import check_steps

    from .historical import blocks
    from .quality import stats

    cfg, paths = blocks(work, job)
    rows = []
    for path in paths:
        rows.extend(json.loads((path / "observations.json").read_bytes())["steps"])
    cost = ledger()[job]
    check_steps(rows, 0, cost["steps"], cfg["contract"]["configuration"]["dt"])
    check(
        sum(r["refresh"] for r in rows) == cost["refreshes"],
        "refresh accounting disagrees with historical ledger",
    )
    groups = {}
    for label, flag in [("refresh", True), ("lag", False)]:
        subset = [r for r in rows if r["refresh"] is flag]
        groups[label] = dict(
            steps=len(subset),
            linear_calls_histogram=dict(
                Counter(str(len(r["linear_status"])) for r in subset)
            ),
            **{
                k: stats([r[k] for r in subset])
                for k in (
                    "assembly_s",
                    "pc_setup_s",
                    "solve_s",
                    "step_s",
                    "linear_residual",
                    "nonlinear_residual",
                )
            },
        )
    return dict(groups=groups, krylov_iterations="NOT_RECORDED", run_id=digest(cfg))


def _assemble(worker, i):
    from dolfinx import fem

    t = perf_counter()
    # A synthetic changing coefficient, with the same sparsity and homogeneous
    # correction rows each time. This is not a physically evolved state.
    worker.state.x.array[worker.velocity] = 0.02 * np.sin(
        0.017 * np.arange(len(worker.velocity)) + 0.1 * i
    )
    worker.state.x.array[worker.fixed_mixed] = 0.0
    worker.layout.scale.value = worker.dt / 1.5
    updated = perf_counter()
    form = worker.jacobian_form
    constants = fem.pack_constants(form)
    coefficients = fem.pack_coefficients(form)
    packed = perf_counter()
    a = worker.jacobian
    a.zeroEntries()
    worker.assemble_matrix(
        a, form, bcs=worker.bcs, constants=constants, coeffs=coefficients
    )
    a.assemble()
    return dict(
        update=updated - t, pack=packed - updated, assemble=perf_counter() - packed
    )


def _linear(worker, policy, cadence, amd, count=8):
    from petsc4py import PETSc as P

    a = worker.jacobian
    ksp = P.KSP().create(a.comm)
    ksp.setType("gmres")
    ksp.setGMRESRestart(45)
    ksp.setPCSide(P.PC.Side.RIGHT)
    ksp.setNormType(P.KSP.NormType.UNPRECONDITIONED)
    ksp.setTolerances(rtol=1.0e-10, atol=1.0e-14, max_it=150)
    pc = ksp.getPC()
    pc.setType("lu")
    pc.setFactorSolverType("mumps")
    truth = a.createVecRight()
    truth.array[:] = np.cos(0.123 * np.arange(len(truth.array)))
    truth.array[worker.fixed_mixed] = 0.0
    rhs = a.createVecLeft()
    residual = rhs.duplicate()
    solution = truth.duplicate()
    pre = None
    events = {k: P.Log.Event(k) for k in ("MatLUFactorSym", "MatLUFactorNum")}
    before = {k: e.getPerfInfo() for k, e in events.items()}
    rows = []
    for i in range(count):
        parts = _assemble(worker, i)
        a.mult(truth, rhs)
        t = perf_counter()
        if i % cadence == 0:
            if pre is None or policy == "allocate":
                if pre is not None:
                    pre.destroy()
                pre = a.copy()
            else:
                a.copy(result=pre, structure=P.Mat.Structure.SAME_NONZERO_PATTERN)
            check(a.equal(pre), "matrix copy changed values")
        copied = perf_counter()
        ksp.setOperators(a, pre)
        if i == 0 and amd:
            pc.setFactorSetUpSolverType()
            pc.getFactorMatrix().setMumpsIcntl(7, 0)
        ksp.setUp()
        factored = perf_counter()
        ksp.solve(rhs, solution)
        solved = perf_counter()
        a.mult(solution, residual)
        residual.axpy(-1.0, rhs)
        error = residual.norm()
        check(
            ksp.getConvergedReason() > 0 and error <= 1.1e-14 + 2.0e-10 * rhs.norm(),
            "linear residual gate failed",
        )
        rows.append(
            dict(
                **parts,
                copy_check=copied - t,
                setup=factored - copied,
                solve=solved - factored,
                refresh=i % cadence == 0,
                iterations=ksp.getIterationNumber(),
                residual=error,
                max_error=float(abs(truth.array - solution.array).max()),
            )
        )
    measured = {
        k: {
            metric: ev.getPerfInfo()[metric] - before[k][metric]
            for metric in ("count", "time")
        }
        for k, ev in events.items()
    }
    ordering = pc.getFactorMatrix().getMumpsInfog(7)
    for obj in (solution, residual, rhs, truth, pre, ksp):
        obj.destroy()
    return dict(
        policy=policy,
        cadence=cadence,
        requested="AMD" if amd else "automatic",
        ordering_infog7=ordering,
        events=measured,
        rows=rows,
    )


def _assembly_trials(worker, repeats):
    """Compare fresh and persistent assembly at identical changing coefficient snapshots."""
    from dolfinx.fem import petsc

    rows = []
    for i in range(repeats):
        parts = _assemble(worker, i)
        form = worker.jacobian_form
        t = perf_counter()
        temporary = petsc.create_matrix(form)
        created = perf_counter()
        worker.assemble_matrix(temporary, form, bcs=worker.bcs)
        temporary.assemble()
        built = perf_counter()
        check(
            worker.jacobian.equal(temporary),
            "packed and default fresh assemblies differ",
        )
        t2 = perf_counter()
        temporary.zeroEntries()
        worker.assemble_matrix(temporary, form, bcs=worker.bcs)
        temporary.assemble()
        finished = perf_counter()
        check(
            worker.jacobian.equal(temporary), "persistent and fresh assemblies differ"
        )
        temporary.destroy()
        rows.append(
            dict(
                **parts,
                create_s=created - t,
                fresh_s=built - created,
                default_persistent_s=finished - t2,
            )
        )
    return rows


def profile(root, repeats=3):
    """Serial V32 control at the historical clock. PETSc is an optional existing runtime."""
    from petsc4py import PETSc as P

    from physgraph.fem.nonlinear_wake import PreparedWakeStep
    from physgraph.teacher.case import Channel
    from physgraph.teacher.mesh import generate, read_mesh

    check(
        1 <= repeats <= 5
        and P.COMM_WORLD.getSize() == 1
        and P.ScalarType == np.float64,
        "bounded benchmark needs one FP64 rank and 1..5 trials",
    )
    P.Log.begin()
    case = Channel(SPEC, dt=0.00125)
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "control.msh"
        generate(case, "V32", path)
        mesh, _, _ = read_mesh(case, path)
        mesh_sha = sha(path)
    t = perf_counter()
    worker = PreparedWakeStep(mesh, case, case.dt, "N1")
    setup = perf_counter() - t
    _assemble(worker, 0)
    matrix = worker.jacobian
    assembly = _assembly_trials(worker, repeats)
    _linear(worker, "allocate", 4, False, count=2)
    runs = []
    controls = [
        ("allocate", 4, False),
        ("reuse", 4, False),
        ("reuse", 1, False),
        ("reuse", 8, False),
        ("reuse", 4, True),
    ]
    for i in range(repeats):
        for args in np.random.default_rng(2026 + i).permutation(len(controls)):
            runs.append(_linear(worker, *controls[args]))
    return dict(
        case="V32 synthetic Jacobian sequence",
        mesh_sha256=mesh_sha,
        triangles=len(mesh.triangles),
        mixed_dofs=matrix.getSize()[0],
        dt=case.dt,
        nonzeros=matrix.getInfo()["nz_used"],
        mallocs=matrix.getInfo()["mallocs"],
        assembly_control=assembly,
        petsc_version=list(P.Sys.getVersion()),
        mumps_packages=sorted(
            p.stem for p in (Path(sys.prefix) / "conda-meta").glob("mumps-mpi-*.json")
        ),
        initialization_s=setup,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        packed_equal=True,
        runs=runs,
        production=ledger(),
    )
