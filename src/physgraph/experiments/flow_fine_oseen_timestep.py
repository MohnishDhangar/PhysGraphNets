"""Same-mesh autonomous Oseen timestep check against archived monolithic FEM."""
from dataclasses import asdict
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_graded_coarse import GradedRequest, _load_history, _score, mesh_fingerprint
from physgraph.experiments.flow_pignn_dev import _reference, _verified
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256


def _native_fields(path, times):
    with np.load(path, allow_pickle=False) as archive:
        if not all(np.array_equal(archive[k+"_times"], times) for k in ("velocity","pressure")):
            raise ValueError("native field archive has an unexpected physical time grid")
        return {k:archive[k] for k in ("velocity","pressure")}


def _window_scores(monitor, fields, diagnostics, seeds, protocol):
    scores = []
    offset = 0
    for seed in seeds:
        times, truth = seed["times"], seed["truth"]
        end = offset+len(times)
        refs = [monitor.check(u,p,t) for t,u,p in zip(
            times,truth["velocity"],truth["pressure"],strict=True)]
        scores.append(_score(monitor,times,{k:v[offset:end] for k,v in fields.items()},
                             diagnostics[offset:end],truth,refs,protocol))
        offset = end
    return scores


def _snapshot_score(request, path, seed, time, protocol):
    with np.load(path, allow_pickle=False) as previous:
        if float(previous["time"]) != time or not bool(previous["pressure_available"]):
            raise ValueError("invalid solved wake snapshot")
        u = request.projector.project(previous["velocity"])
        p = previous["pressure"]
    monitor = request.monitor
    truth = dict(velocity=seed["previous"][None],pressure=seed["prior"][None])
    score = _score(monitor,[time],dict(velocity=u[None],pressure=p[None]),[monitor.check(u,p,time)],
                   truth,[monitor.check(seed["previous"],seed["prior"],time)],protocol)
    return dict(time=time,score=score)


def run_fine_oseen_timestep(config_path, archive_root, baseline_dir, output):
    start = perf_counter()
    config_path,archive_root,baseline_dir,output = map(Path,(config_path,archive_root,baseline_dir,output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [digest,config_path.name]:
        raise ValueError("fine timestep protocol checksum mismatch")
    cfg = json.loads(config_path.read_text())
    if (cfg["schema"]!=1 or cfg["fine_level"]!=8 or cfg["baseline_dt"]!=.005
            or cfg["candidate_dt"]!=.0025 or cfg["final_time"]!=6.16
            or cfg["wake_snapshot_time"]!=6. or cfg["baseline_mode"]!="fine_native_dt5ms"):
        raise ValueError("expected a bounded same-mesh timestep comparison through 6.16 s")
    root = Path(__file__).resolve().parents[3]
    protocol = json.loads(_verified(root/"configs/experiments/flow_model_screen.json",cfg["screen_sha256"]).read_text())
    cfg_artifacts = cfg["baseline_artifacts"]
    baseline_mode = cfg["baseline_mode"]
    archive_name, snapshot_name = (f"{baseline_mode}_{k}.npz" for k in ("contiguous","native_history"))
    paths = {k:_verified(baseline_dir/k,cfg_artifacts[k]) for k in ("manifest.json",archive_name,snapshot_name)}
    baseline = json.loads(paths["manifest.json"].read_text())
    old = baseline["metrics"]["contiguous"][baseline_mode]
    if (baseline["metrics"]["status"]!="screen_complete" or old["status"]!="completed"
            or baseline["config"]["fine_reference_sha256"]!=cfg["reference_sha256"]
            or baseline["config"]["screen_sha256"]!=cfg["screen_sha256"]
            or baseline["config"]["modes"][baseline_mode]!=["fine",cfg["baseline_dt"]]):
        raise ValueError("previous screen does not contain the declared completed baseline")
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit the fine timestep protocol before running")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("fine timestep protocol requires a fresh output")
    case = CylinderFlowCase()
    settings = dict(cfg,config_sha256=digest,case=asdict(case),runtime=_runtime_identity(),
                    baseline_dir=str(baseline_dir.resolve()),baseline_commit=baseline["code_revision"],
                    archive_root=str(archive_root.resolve()),sample_windows=protocol["horizons"],
                    timing_scope="one cold, from-rest trajectory per timestep, on separate invocations")
    metrics = dict(status="running")

    def record():
        result = write_manifest(output/"manifest.json",settings,metrics,perf_counter()-start)
        if result["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during fine timestep experiment")
        return result

    record()
    try:
        tick = perf_counter()
        mesh,seeds = _reference(archive_root/"level8_dt0.005/trajectory.npz",
                                 cfg["reference_sha256"],protocol,False)
        mesh_hash = mesh_fingerprint(mesh)
        if mesh_hash != baseline["metrics"]["meshes"][baseline_mode]["sha256"]:
            raise ValueError("baseline and candidate meshes differ")
        times = np.concatenate([s["times"] for s in seeds])
        if len(times)!=16 or times[-1]!=cfg["final_time"]:
            raise ValueError("unexpected output times for the bounded comparison")
        prior_fields = _native_fields(paths[archive_name],times)
        space = taylor_hood_space(mesh)
        monitor = ScreenChecks(space,case)
        baseline_scores = _window_scores(monitor,prior_fields,old["diagnostics"],seeds,protocol)
        for a,b in zip(baseline_scores,old["scores"],strict=True):
            if any(a[k]!=b[k] for k in ("fields","observables","maxima","checks","per_time")):
                raise ValueError("pinned 5 ms fields did not reproduce their reported scores")
        metrics["baseline"] = dict(contiguous_seconds=old["contiguous_seconds"],
                                   integrated_steps=old["integrated_steps"],scores=baseline_scores,
                                   diagnostics=old["diagnostics"],rescore_equal=True)
        metrics["mesh"] = dict(sha256=mesh_hash,quality=mesh_quality(mesh),
                               velocity_dofs=2*len(space.points),pressure_dofs=len(mesh.nodes))
        metrics["offline_setup_s"] = perf_counter()-tick
        tick = perf_counter()
        request = GradedRequest(case,mesh,protocol,None,cfg["candidate_dt"],"fine")
        destination = output/"fine_native_dt2p5ms_contiguous.npz"
        history = output/"fine_native_dt2p5ms_history.npz"
        fields,row = request.sampled(times,destination,history_path=history,wake_time=cfg["wake_snapshot_time"])
        finished = perf_counter()
        row.update(contiguous_seconds=finished-tick-row["history_serialization_s"],setup=request.setup,
                   peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   history_sha256=file_sha256(history),output_sha256=file_sha256(destination),
                   scores=_window_scores(monitor,fields,row["diagnostics"],seeds,protocol))
        metrics["candidate"] = row
        metrics["projected_wake_snapshot"] = {
            label:_snapshot_score(request,path,seeds[1],cfg["wake_snapshot_time"],protocol)
            for label,path in (("5ms",paths[snapshot_name]),("2.5ms",history))}
        metrics["from_rest_accuracy_passed"] = all(s["accuracy_passed"] for s in row["scores"])
        metrics["before_accuracy_runtime_ratio"] = row["contiguous_seconds"]/old["contiguous_seconds"]
        if cfg["repeat_wake"]:
            tick = perf_counter()
            replay = GradedRequest(case,mesh,protocol,None,cfg["candidate_dt"],"fine")
            _load_history(replay.solver,history)
            wake_times = seeds[1]["times"]
            repeated,repeated_row = replay.sampled(wake_times,output/"fine_native_dt2p5ms_wake_replay.npz")
            equal = all(np.array_equal(repeated[k],fields[k][-len(wake_times):]) for k in repeated)
            metrics["replay"] = dict(seconds=perf_counter()-tick,bitwise_equal=equal,
                                     integrated_steps=repeated_row["integrated_steps"])
            if not equal:
                raise RuntimeError("native wake restart differs from the from-rest fields")
        metrics["status"] = "timestep_check_complete"
        return record()
    except Exception as exc:
        metrics.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
