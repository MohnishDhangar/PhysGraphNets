"""Paired DFG CPU screen for mesh grading and timestep cost."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_pignn import evaluate_flow, summarize_attempts
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_model_screen import _initial_pressure, _solver
from physgraph.experiments.flow_pignn_dev import _reference, _verified
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection, PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.cylinder_flow_graded import graded_cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256


def mesh_fingerprint(mesh):
    digest = sha256()
    for array in (mesh.nodes, mesh.triangles, mesh.boundary_edges, mesh.boundary_edge_tags):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _archive_history(solver, previous, older, p, time, path):
    _save(path, mesh_sha256=mesh_fingerprint(solver.space.mesh), dt=solver.dt, time=time,
          older_time=max(0.,time-solver.dt), velocity=previous, older_velocity=older,
          pressure=np.empty(0) if p is None else p, pressure_available=p is not None)


def _load_history(solver, path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["mesh_sha256"]) != mesh_fingerprint(solver.space.mesh) or float(data["dt"]) != solver.dt:
            raise ValueError("request history mesh or timestep changed")
        pressure = data["pressure"]
        available = bool(data["pressure_available"])
        if available != bool(len(pressure)):
            raise ValueError("inconsistent request pressure availability")
        solver.load_timed_history(float(data["time"]),data["velocity"],float(data["older_time"]),
            data["older_velocity"],pressure if available else None,pressure_datum="zero_outlet")


class GradedRequest:
    """One cold numerical workspace with a prepared query transfer and projector."""

    def __init__(self, case, fine, protocol, grading, dt, method):
        self.case = case
        self.dt = dt
        self.refresh_steps = round(protocol["factor_refresh_seconds"]/dt)
        tick = perf_counter()
        if method == "fine":
            mesh = fine
        elif method == "graded":
            mesh = graded_cylinder_flow_mesh(case,protocol["coarse_level"],**grading)
        elif method == "level4":
            mesh = cylinder_flow_mesh(case,protocol["coarse_level"])
        else:
            raise ValueError("unsupported graded screen mesh")
        self.mesh = mesh
        self.setup = dict(mesh_s=perf_counter()-tick)
        tick = perf_counter()
        self.solver = _solver(mesh,case,dt)
        self.setup["solver_setup_s"] = perf_counter()-tick
        tick = perf_counter()
        self.monitor = ScreenChecks(taylor_hood_space(fine),case)
        self.setup["monitor_setup_s"] = perf_counter()-tick
        tick = perf_counter()
        self.transfer = (None if method=="fine" else velocity_pressure_interpolators(
                         self.solver.space,self.monitor.space))
        self.setup["transfer_setup_s"] = perf_counter()-tick
        tick = perf_counter()
        cls = PrescribedTraceVelocityProjection if method=="fine" else DiagonalMassVelocityProjection
        self.projector = cls(self.monitor.ops,np.concatenate(list(self.monitor.fixed.values())))
        self.setup["projection_setup_s"] = perf_counter()-tick

    def sampled(self, times, path, *, history_path=None, wake_time=None):
        """Advance through the requested integer steps, retaining only these outputs."""
        stages = dict(step_s=0., history_capture_s=0., transfer_and_trace_s=0.,
                      projection_s=0., checks_s=0., output_s=0.)
        fields = dict(velocity=[],pressure=[])
        rows = []
        ticks = {round(t/self.dt):float(t) for t in times}
        if (len(ticks) != len(times) or any(abs(k*self.dt-t)>1e-13 for k,t in ticks.items())
                or min(ticks) <= self.solver.step_number):
            raise ValueError("request times must be unique future steps on the native time grid")
        target_wake = None if wake_time is None else round(wake_time/self.dt)
        if target_wake is not None and not self.solver.step_number < target_wake < max(ticks):
            raise ValueError("wake snapshot must occur within this contiguous request")
        snapshot = None
        step0 = self.solver.step_number
        steps_by_window = dict(prefix=0, scored=0)
        prefix_step_s = 0.
        for step in range(step0+1,max(ticks)+1):
            tick = perf_counter()
            result = self.solver.step(refresh_preconditioner=(step-step0-1)%self.refresh_steps==0)
            elapsed = perf_counter()-tick
            stages["step_s"] += elapsed
            if step in ticks:
                steps_by_window["scored"] += 1
            else:
                steps_by_window["prefix"] += 1
                prefix_step_s += elapsed
            if step == target_wake:
                tick = perf_counter()
                u, p = self.solver.fields()
                previous = self.solver.older.x.array.reshape(-1,2)[self.solver.velocity_to_canonical].copy()
                snapshot = (u,previous,p)
                stages["history_capture_s"] += perf_counter()-tick
            if step not in ticks:
                continue
            time = ticks[step]
            if abs(result["time"]-time)>1e-13:
                raise ValueError("integrator produced the wrong output time")
            tick = perf_counter()
            u, p = self.solver.fields()
            if self.transfer is not None:
                pu, pp = self.transfer
                u, p = pu @ u, pp @ p
                for tag, ids in self.monitor.fixed.items():
                    u[ids] = self.case.boundary_velocity[tag](self.monitor.space.points[ids],time)
            stages["transfer_and_trace_s"] += perf_counter()-tick
            tick = perf_counter()
            u = self.projector.project(u)
            stages["projection_s"] += perf_counter()-tick
            tick = perf_counter()
            if not np.isfinite(p).all():
                raise FloatingPointError("nonfinite native pressure")
            rows.append(self.monitor.check(u,p,time))
            stages["checks_s"] += perf_counter()-tick
            fields["velocity"].append(u)
            fields["pressure"].append(p)
        tick = perf_counter()
        fields = {k:np.asarray(v) for k,v in fields.items()}
        _save(path,**fields,velocity_times=times,pressure_times=times)
        stages["output_s"] = perf_counter()-tick
        tick = perf_counter()
        if snapshot is not None:
            _archive_history(self.solver,*snapshot,wake_time,history_path)
        history_serialization_s = perf_counter()-tick if snapshot is not None else 0.
        return fields, dict(stages=stages, diagnostics=rows, integrated_steps=self.solver.step_number-step0,
                            steps_by_output_sample=steps_by_window, steps_without_output_s=prefix_step_s,
                            history_serialization_s=history_serialization_s,output_bytes=path.stat().st_size)


def _score(monitor, times, fields, diagnostic, truth, reference, protocol):
    tick = perf_counter()
    result = evaluate_flow(monitor,times,fields,truth,diagnostic,reference,protocol)
    result["reference_scoring_s"] = perf_counter()-tick
    return result


def _quality(case,request,grade):
    points = request.mesh.nodes
    r = np.linalg.norm(points-case.center,axis=1)
    x,y = (points-np.asarray(case.center)).T
    left,right = grade["wake_x_offsets"]
    wake = (x >= left-1e-13)&(x <= right+1e-13)&(abs(y) <= grade["wake_half_width"]+1e-13)
    return dict(sha256=mesh_fingerprint(request.mesh), quality=mesh_quality(request.mesh),
                pressure_dofs=len(points), velocity_dofs=2*len(request.solver.space.points),
                velocity_degree=2, pressure_degree=1, near_cylinder_vertices=int(np.count_nonzero(r<=.09)),
                wake_patch_vertices=int(np.count_nonzero(wake)))


def run_graded_coarse(config_path, archive_root, output):
    start = perf_counter()
    config_path,archive_root,output = map(Path,(config_path,archive_root,output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [digest,config_path.name]:
        raise ValueError("graded protocol checksum mismatch")
    cfg = json.loads(config_path.read_text())
    if (cfg["schema"]!=1 or not 2<=cfg["cold_repeats"]<=4
            or cfg["max_autonomous_time"]!=6.16 or cfg["wake_seed_time"]!=6.):
        raise ValueError("expected a bounded level-8 screen through 6.16 s")
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit the graded experiment before running")
    cfg_root = Path(__file__).resolve().parents[3]/"configs/experiments"
    protocol = json.loads(_verified(cfg_root/"flow_model_screen.json",cfg["screen_sha256"]).read_text())
    if (protocol["fine_level"],protocol["coarse_level"])!=(8,4):
        raise ValueError("graded experiment requires the level-4/8 screen")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("graded experiment requires a fresh output")
    case = CylinderFlowCase()
    modes = {"level4_dt20ms":("level4",.02),"graded_dt20ms":("graded",.02),
             "level4_dt10ms":("level4",.01),"graded_dt10ms":("graded",.01),
             "fine_native_dt5ms":("fine",.005)}
    settings = dict(cfg,config_sha256=digest,case=asdict(case),runtime=_runtime_identity(),
        archive_root=str(archive_root.resolve()),modes=modes,scored_windows=protocol["horizons"],
        timing="cold mesh and solver preparation, integration, transfer, checks and output. FEM scoring is offline",
        cold_seeded_wake="each arm's own 6.00 s history, except explicitly labelled archived fine control")
    keys = ("field_error_limit","observable_error_limit","max_boundary_error",
            "max_flux","max_weak_divergence","minimum_speedup")
    metrics = dict(status="running",physics_limits={k:protocol[k] for k in keys},
                   contiguous={},cold_attempts=[],meshes={})

    def record():
        result = write_manifest(output/"manifest.json",settings,metrics,perf_counter()-start)
        if result["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during graded experiment")
        return result

    record()
    try:
        tick = perf_counter()
        fine, seeds = _reference(archive_root/"level8_dt0.005/trajectory.npz",
                                 cfg["fine_reference_sha256"],protocol,False)
        monitor = ScreenChecks(taylor_hood_space(fine),case)
        metrics["offline_reference_setup_s"] = perf_counter()-tick
        all_times = np.concatenate([s["times"] for s in seeds])
        if len(all_times) != 16 or all_times[-1]!=cfg["max_autonomous_time"]:
            raise ValueError("mismatched graded output grid")
        refs = [[monitor.check(u,p,t) for t,u,p in zip(
            s["times"],s["truth"]["velocity"],s["truth"]["pressure"],strict=True)] for s in seeds]
        for arm,(mesh,dt) in modes.items():
            tick = perf_counter()
            history = output/f"{arm}_native_history.npz"
            try:
                req = GradedRequest(case,fine,protocol,cfg["grading"],dt,mesh)
                fields,row = req.sampled(all_times,output/f"{arm}_contiguous.npz",
                    history_path=history,wake_time=cfg["wake_seed_time"])
                # Snapshot serialization is separately charged to an optional retained-history ledger.
                finished = perf_counter()
                continuous_s = finished-tick-row["history_serialization_s"]
                row.update(status="completed",contiguous_seconds=continuous_s,
                           wall_with_native_history_capture_s=finished-tick,setup=req.setup,
                           peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                row["scores"] = [_score(monitor,s["times"],
                    {k:v[8*i:8*(i+1)] for k,v in fields.items()},row["diagnostics"][8*i:8*(i+1)],
                    s["truth"],refs[i],protocol) for i,s in enumerate(seeds)]
                row["history_sha256"] = file_sha256(history)
                metrics["meshes"][arm] = _quality(case,req,cfg["grading"])
                if arm == "fine_native_dt5ms":
                    # The prior accepted screen comparator is a separate cross-scheme seeded diagnostic.
                    seed = seeds[1]
                    _archive_history(req.solver,seed["previous"],seed["older"],
                        _initial_pressure(req.solver,seed),cfg["wake_seed_time"],output/"fine_archived_history.npz")
                    row["archived_diagnostic_history_sha256"] = file_sha256(output/"fine_archived_history.npz")
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                row = dict(status="failed",reason=f"{type(exc).__name__}: {exc}",elapsed_s=perf_counter()-tick)
            metrics["contiguous"][arm] = row
            record()
        for i,s in enumerate(seeds):
            for repeat in range(cfg["cold_repeats"]):
                arms = list(modes)+(["fine_archived_wake"] if i==1 else [])
                for arm in arms if repeat%2==0 else reversed(arms):
                    tick = perf_counter()
                    canonical = "fine_native_dt5ms" if arm=="fine_archived_wake" else arm
                    mesh,dt = modes[canonical]
                    try:
                        baseline = metrics["contiguous"][canonical]
                        if baseline["status"]!="completed":
                            raise ValueError("arm has no verified contiguous trajectory")
                        req = GradedRequest(case,fine,protocol,cfg["grading"],dt,mesh)
                        load = perf_counter()
                        if i==1:
                            history = (output/"fine_archived_history.npz" if arm=="fine_archived_wake"
                                       else output/f"{arm}_native_history.npz")
                            expected = baseline["archived_diagnostic_history_sha256" if arm=="fine_archived_wake"
                                                else "history_sha256"]
                            _load_history(req.solver,_verified(history,expected))
                        load_s = perf_counter()-load
                        fields,row = req.sampled(s["times"],output/f"window{i}_{arm}_{repeat}.npz")
                        row.update(status="completed",online_seconds=perf_counter()-tick,setup=req.setup,
                                   input_history_read_s=load_s,
                                   peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                   fallback_s=0.)
                        row.update(_score(monitor,s["times"],fields,row["diagnostics"],s["truth"],refs[i],protocol))
                    except (RuntimeError,ValueError,FloatingPointError) as exc:
                        row = dict(status="failed",accuracy_passed=False,reason=f"{type(exc).__name__}: {exc}",
                                   elapsed_s=perf_counter()-tick)
                    metrics["cold_attempts"].append(dict(row,mode=arm,window=i,repeat=repeat))
                    record()
        metrics["screen"] = summarize_attempts(metrics["cold_attempts"],list(modes),[],
            cfg["cold_repeats"],2,protocol["minimum_speedup"])
        ranked = metrics["screen"]["ranking"]
        fine_mode = "fine_native_dt5ms"
        fine_ranking = ranked[fine_mode]
        gate = {}
        for mode in modes:
            if mode == fine_mode:
                continue
            decision = ranked[mode]
            contiguous = metrics["contiguous"][mode]
            qualified = (decision["accuracy_passed"] and contiguous["status"]=="completed"
                         and all(s["accuracy_passed"] for s in contiguous["scores"]))
            ratios = ([a/b for a,b in zip(fine_ranking["median_seconds"],decision["median_seconds"],strict=True)]
                      if fine_ranking["accuracy_passed"] and decision["complete"] else None)
            gate[mode] = dict(accuracy_passed=qualified, raw_speed_ratio=ratios,
                advance=qualified and ratios is not None and min(ratios)>=protocol["minimum_speedup"])
        metrics["candidate_gate"] = gate
        metrics["status"] = "screen_complete" if all(
            row["status"]=="completed" for row in metrics["cold_attempts"]) else "screen_incomplete"
        return record()
    except Exception as exc:
        metrics.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
