"""Cold DFG evolution and separate streamed reference scoring."""
from pathlib import Path
import resource
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from physgraph.evaluation.cylinder_flow import published_comparison
from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.experiments.flow_cold_frames import NativeFrameSpool, reference_frames
from physgraph.experiments.flow_m3_reference import frozen_settings, rescore, schedule
from physgraph.experiments.flow_nonlinear_wake import (
    _phase_summary, _request, _scales, _score_frame, _sustained_errors,
)
from physgraph.experiments.flow_pressure_lift import Reference
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.fem.flow_transfer import field_mass
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def geometry(level, original, screen):
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case, level)
    dt = screen["reference_dt"]
    final = round(original["final_time"]/dt)
    return SimpleNamespace(case=case, mesh=mesh, space=taylor_hood_space(mesh), dt=dt,
                           final=final, wake_ids=list(range(round(original["dense_from"]/dt), final+1)))


def spool_for(reference, folder, *, create=True):
    return NativeFrameSpool(folder/"scoring_spool", (len(reference.space.points), 2),
                            (len(reference.mesh.nodes),), create=create)


def integrate(job, folder, timing):
    """The evolving worker has no archive field path or reference accessor."""
    if "archive" in job or job["start"] != 0:
        raise ValueError("cold evolution cannot receive archive data or history")
    original, screen = frozen_settings()
    setup_start = perf_counter()
    timing("measured", setup_start)
    grid = geometry(job["level"], original, screen)
    if mesh_fingerprint(grid.mesh) != job["mesh_sha256"]:
        raise ValueError("independently constructed mesh differs from verified archive")
    dense, locked = schedule(grid, screen)
    if job["kind"] == "profile" and job["last"] == 24:
        dense = list(range(1,25))
        locked = []
    elif job["kind"] != "cold" or job["last"] != grid.final:
        raise ValueError("unexpected disk-backed worker schedule")
    spool = spool_for(grid, folder)
    return _request(grid,job["arm"],0,job["last"],dense,locked,screen,folder/"fields.npz",
                    max_seconds=job["cap_s"],timing_event=timing,frame_spool=spool,setup_start=setup_start)


def stream_score(grid, archive, spool, field_file, run, original, screen, *, frames=reference_frames):
    """Retain native truth only for the two fixed eight-frame locked windows."""
    started = perf_counter()
    emitted, locked = schedule(grid, screen)
    if [row["time"] for row in run["rows"]] != [i*grid.dt for i in emitted]:
        raise ValueError("missing or shifted emitted scoring frame")
    lift = CylinderLift(grid.space, grid.case)
    grid.lift = lift
    grid.masses = {k:field_mass(grid.space,d) for k,d in (("velocity",2),("pressure",1))}
    grid.published = published_comparison({},grid.case,0.)["reference"]
    grid.u, grid.p, grid.rows, grid.traces = {}, {}, {}, {}
    scales = _scales(grid)
    errors = []
    field_slots = {i:offset for offset,i in enumerate(locked)}
    read_s = 0.
    sources = zip(frames(archive, emitted), spool.frames(emitted), strict=True)
    with np.load(field_file, allow_pickle=False) as native:
        candidate = {key:native[key] for key in ("velocity","pressure")}
        traces = native["cylinder_pressure"]
    next_start = perf_counter()
    for offset, ((i, truth_u, truth_p), (j, u, p)) in enumerate(sources):
        read_s += perf_counter()-next_start
        if i != j or not np.isfinite(u).all() or not np.isfinite(p).all():
            raise ValueError("invalid or shifted candidate scoring frame")
        row,trace = lift.row(i*grid.dt,truth_u,truth_p)
        grid.u[i],grid.p[i],grid.rows[i],grid.traces[i] = truth_u,truth_p,row,trace
        errors.append(_score_frame(grid,lift,i,u,p,run["rows"][offset],traces[offset],scales))
        if i in field_slots:
            at = field_slots[i]
            if not (np.array_equal(u,candidate["velocity"][at]) and np.array_equal(p,candidate["pressure"][at])):
                raise ValueError("locked fields differ from the scoring spool")
        else:
            del grid.u[i],grid.p[i]
        next_start = perf_counter()
    by_time = dict(zip(emitted,run["rows"],strict=True))
    scores = [Reference.locked_score(grid,ids,{k:v[a:b] for k,v in candidate.items()},
                                    [by_time[i] for i in ids],screen)
              for a,b,ids in ((0,8,locked[:8]),(8,16,locked[8:]))]
    independently_scored = perf_counter()
    independent = rescore(grid,screen,field_file,scores)
    phase = _phase_summary(grid,grid.wake_ids,[by_time[i] for i in grid.wake_ids],scales)
    return dict(scores=scores,independent_scores=independent,errors=errors,phase=phase,
                accuracy_passed=all(s["accuracy_passed"] for s in independent),
                first_sustained_exceedance_at_s=_sustained_errors(run["rows"],errors,screen,
                                                                original["sustained_samples"]),
                offline_scoring_s=perf_counter()-started,scoring_frame_reads_s=read_s,
                independent_rescore_s=perf_counter()-independently_scored,
                peak_scoring_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024), grid


def verify_saved_level8(config, archive, gate, study, output):
    """Rescore the two saved requests in the first sealed pair without integration."""
    from physgraph.experiments.flow_n1_m3 import _atomic, _json
    from physgraph.experiments.flow_m3_reference import reference_for
    from physgraph.experiments.flow_reference import _verified
    from physgraph.io.flow_archive import _load, _save

    reference, screen, _ = reference_for(config, archive)
    manifest = _json(study/"manifest.json")
    results = {}
    for arm, sealed in gate["gate"]["pairs"][0]["matched"].items():
        entry = next(a for a in manifest["attempts"] if a.get("result_sha256") == sealed["result_sha256"])
        request = _json(_verified(study/entry["dir"]/"request.json", sealed["result_sha256"]))
        folder = study/entry["dir"]
        fields = _load(_verified(folder/request["archive"], request["sha256"]))
        history = _load(_verified(folder/request["checkpoint"], request["checkpoint_sha256"]))
        replay = output/f"saved_{arm}_fields.npz"
        checkpoint = output/f"saved_{arm}_history.npz"
        _save(replay, **fields)
        _save(checkpoint, **history)
        for file, expected in ((replay, fields), (checkpoint, history)):
            if any(not np.array_equal(expected[name], actual)
                   for name, actual in _load(file).items()):
                raise ValueError("saved artifact changed on replay")
        _, locked = schedule(reference, screen)
        for i,u,p in reference_frames(archive,locked):
            if not np.array_equal(u,reference.u[i]) or not np.array_equal(p,reference.p[i]):
                raise ValueError("streamed archive differs from original locked inputs")
        scores = rescore(reference,screen,replay,request["scores"])
        if scores != request["independent_scores"]:
            raise ValueError("independent saved scores changed")
        results[arm] = dict(verified=True,result_sha256=sealed["result_sha256"],scores=scores)
    _atomic(output/"saved_level8_parity.json",results)


def stress_replay(level, archive, output):
    """Exercise all scheduled frame writes with representative level-16 data."""
    from physgraph.experiments.flow_n1_m3 import _atomic
    from physgraph.io.flow_archive import _save

    original, screen = frozen_settings()
    grid = geometry(level, original, screen)
    dense, locked = schedule(grid, screen)
    spool = spool_for(grid,output)
    rows, traces, velocity, pressure = [], [], [], []
    lift = CylinderLift(grid.space,grid.case)
    spool_s = 0.
    older = current = None
    for i,u,p in reference_frames(archive, dense):
        # Use a nonzero pressure perturbation so parity also exercises signed errors.
        p = p + 1e-6
        older, current = current, (u,p)
        row,trace = lift.row(i*grid.dt,u,p)
        at = perf_counter()
        spool.append(u,p)
        spool_s += perf_counter()-at
        rows.append(row)
        traces.append(trace)
        if i in locked:
            velocity.append(u)
            pressure.append(p)
    field_file = output/"fields.npz"
    at = perf_counter()
    _save(field_file,velocity=np.asarray(velocity),pressure=np.asarray(pressure),
          times=np.asarray(dense)*grid.dt,field_times=np.asarray(locked)*grid.dt,
          theta=lift.theta,cylinder_pressure=np.asarray(traces))
    _save(output/"fields_history.npz",velocity=current[0],older=older[0],pressure=current[1],
          step=grid.final,dt=grid.dt,arm="N1",mesh_sha256=mesh_fingerprint(grid.mesh))
    serialization_s = perf_counter()-at
    _atomic(output/"stress_write.json",dict(emitted_frames=len(dense),locked_frames=len(locked),
            spool_bytes=spool.size_bytes,spool_write_s=spool_s,serialization_s=serialization_s,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,rows=rows))


def verify_stress(archive, output):
    """Compare streamed products to the eager evaluator on the same replay."""
    from physgraph.experiments.flow_n1_m3 import _atomic, _json
    from physgraph.experiments.flow_m3_reference import reference_for
    from physgraph.experiments.flow_nonlinear_wake import _score_frame

    original, screen = frozen_settings()
    config = _json(Path(__file__).resolve().parents[3]/"configs/experiments/flow_n1_m3_level16.json")
    grid = geometry(16, original, screen)
    spool = spool_for(grid,output,create=False)
    run = _json(output/"stress_write.json")
    field_file = output/"fields.npz"
    result, _ = stream_score(grid,archive,spool,field_file,run,original,screen)
    eager, _, _ = reference_for(config,archive)
    ids, _ = schedule(eager,screen)
    scales = _scales(eager)
    with np.load(field_file,allow_pickle=False) as fields:
        trace = fields["cylinder_pressure"]
    legacy = [_score_frame(eager,eager.lift,i,u,p,row,t,scales)
              for (i,u,p),row,t in zip(spool.frames(ids),run["rows"],trace,strict=True)]
    legacy_scores = rescore(eager,screen,field_file)
    if legacy != result["errors"] or legacy_scores != result["independent_scores"]:
        raise ValueError("streamed and eager dense errors or locked scores differ")
    _atomic(output/"stress_score.json",dict(eager_parity=True,**result))
