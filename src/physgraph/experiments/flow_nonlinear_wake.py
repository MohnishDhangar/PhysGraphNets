"""Pinned DFG convection probes, profile, segment gate and cold request."""
from dataclasses import asdict
import json
from pathlib import Path
import resource
from shutil import copyfile
import subprocess
from statistics import mean, median
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_wake_lift import CylinderLift, phase_metrics
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_reference import _verified, mesh_fingerprint
from physgraph.experiments.flow_pressure_lift import Reference, rms_mass
from physgraph.fem.coupled_oseen import PreparedCoupledOseen
from physgraph.fem.nonlinear_wake import ARMS, PreparedWakeStep
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.quality import mesh_quality
from physgraph.profiling.flow_linear import array_frames, file_sha256
from physgraph.visualization.flow_wake_lift import save_wake_plots


def _seed(reference,solver,start,velocity=None):
    if not start:
        return dict(policy="rest",time=0.,pressure_available=False)
    u = reference.u if velocity is None else velocity
    time,older_time = start*reference.dt,(start-1)*reference.dt
    p = reference.p[start]
    if isinstance(solver,PreparedBDF2):
        solver.load_history(start,u[start],u[start-1],p)
    else:
        solver.load_timed_history(time,u[start],older_time,u[start-1],p,pressure_datum="natural")
    return dict(policy="archive_seed_diagnostic",time=time,previous_time=older_time,pressure_available=True)


def _scales(reference):
    p = reference.published
    return dict(drag=p["max_drag"],lift=p["max_lift"],pressure_lift=p["max_lift"],
                viscous_lift=p["max_lift"],pressure_difference=abs(p["final_pressure_difference"]))


def _score_frame(reference,observer,i,u,p,computed,trace,scales):
    truth = reference.rows[i]
    errors = {}
    for k,v,ref in (("velocity",u,reference.u[i]),("pressure",p,reference.p[i])):
        absolute = rms_mass(reference.masses[k],v-ref)
        errors[k] = dict(absolute_fe=absolute,relative_fe=absolute/rms_mass(reference.masses[k],ref))
    for k,scale in scales.items():
        delta = computed[k]-truth[k]
        errors[k] = dict(signed=delta,absolute=abs(delta),percent_of_locked_scale=100.*abs(delta)/scale)
    errors["transverse_mode"] = computed["transverse_mode"]-truth["transverse_mode"]
    errors["cylinder_pressure_l2"] = float(np.sqrt(np.sum(observer.weights*(trace-reference.traces[i])**2)))
    return errors


def _preflight(reference,archive,config,prior,protocol):
    forces = reference.force_verification(archive)
    pre = dict(force=forces,probes=[],passed=False)
    for row in forces:
        if (np.max(np.abs(np.subtract(row["surface_coefficients"],row["native_coefficients"])))>1e-10
                or row["volume_reaction_max_nodal_error"]>1e-10):
            pre["failure"] = "native force or independent archived momentum reaction mismatch"
            return pre
    scales = _scales(reference)
    expected = {x["time"]:x for x in prior["metrics"]["rows"]}
    solvers = {arm:PreparedWakeStep(reference.mesh,reference.case,reference.dt,arm) for arm in ARMS}
    old_oseen = PreparedCoupledOseen(reference.mesh,reference.case,reference.dt)
    old_newton = PreparedBDF2(reference.mesh,reference.case,reference.dt,lagged_factor_steps=16)
    for time in config["probe_times"]:
        i = round(time/reference.dt)
        velocity = array_frames(archive,"velocity",[i-2,i-1])
        _seed(reference,old_oseen,i-1,velocity)
        _seed(reference,old_newton,i-1,velocity)
        old_oseen.step(refresh_preconditioner=True)
        old_newton.step()
        group = dict(time=time,rows={},history=[(i-2)*reference.dt,(i-1)*reference.dt])
        pre["probes"].append(group)
        for arm,solver in solvers.items():
            _seed(reference,solver,i-1,velocity)
            try:
                state = solver.step(refresh_preconditioner=True)
            except RuntimeError:
                group["rows"][arm] = solver.last_attempt
                pre["failure"] = f"{arm} rejected archived probe at {time}"
                return pre
            u,p = solver.fields()
            row,trace = reference.lift.row(time,u,p)
            errors = _score_frame(reference,reference.lift,i,u,p,row,trace,scales)
            group["rows"][arm] = dict(step=state,observable=row,errors=errors,cylinder_pressure=trace.tolist())
            if state["pressure_time"]!=time or state["boundary_error"]>protocol["max_boundary_error"]:
                pre["failure"] = f"{arm} has invalid pressure time or trace"
                return pre
            if arm in ("O0","P1"):
                baseline = expected[time]["predictor" if arm=="O0" else "picard_one"]
                if not np.isclose(errors["pressure_lift"]["absolute"],baseline["pressure_lift_coefficient_error"],
                                  atol=config["probe_coefficient_atol"],rtol=config["probe_coefficient_rtol"]):
                    pre["failure"] = f"{arm} failed independent SciPy pressure lift parity"
                    return pre
            if arm in ("Nstar","P1_to_Nstar"):
                inferred = max(errors[name]["relative_fe"] for name in ("velocity","pressure"))
                if inferred>config["exact_probe_field_rtol"]:
                    pre["failure"] = f"{arm} disagrees with the independent BDF2 archive"
                    return pre
            if arm in ("O0","Nstar","P1_to_Nstar"):
                native = old_oseen if arm=="O0" else old_newton
                parity = max(float(np.max(np.abs(a-b))) for a,b in zip((u,p),native.fields(),strict=True))
                group["rows"][arm]["legacy_max_coefficient_difference"] = parity
                if parity>1e-8:
                    pre["failure"] = f"{arm} disagrees with the prepared control"
                    return pre
    pre["passed"] = True
    return pre


def _summarize_steps(rows):
    keys = ("assembly_s","pc_setup_s","solve_s","residual_s","failed_s","iterations")
    all_linear = [trial for row in rows for trial in row.get("linear",[])]
    stage = {k:sum(v.get(k,0.) for v in all_linear) for k in keys}
    stage["nonlinear_residual_s"] = sum(row.get("nonlinear_residual_s",0.) for row in rows)
    stage.update(
        factor_refreshes=sum(bool(v.get("preconditioner_switch")) for v in all_linear),
        rejected_linear=sum(v["status"]=="failed" for v in all_linear),
        linear_by_kind={k:sum(v.get("kind")==k and v["status"]=="accepted" for v in all_linear)
                        for k in ("oseen","picard","newton")},
        line_search_rejections=sum(v["status"]!="accepted" for row in rows for v in row.get("line_search",[])))
    return stage


def _phase_summary(reference,sample_ids,out,scales):
    times = [i*reference.dt for i in sample_ids]
    phase = {}
    if len(times)>=3:
        for k in ("lift","pressure_lift","viscous_lift"):
            phase[k] = phase_metrics(times,[reference.rows[i][k] for i in sample_ids],
                                    [v[k] for v in out],scales[k])
        cross = phase["lift"]["zero_crossings"]
        offsets = [r["offset_s"] for r in cross["pairs"]]
        phase["phase_rms_offset_s"] = float(np.sqrt(mean(v*v for v in offsets))) if offsets else None
        phase["matched_crossings"] = len(offsets)
        phase["missing_crossings"] = len(cross["unmatched_reference"])+len(cross["unmatched_candidate"])
    return phase


def _sustained_errors(rows,points,protocol,count):
    fields = ("velocity","pressure")
    observables = ("drag","lift","pressure_difference","pressure_lift")
    thresholds = {k:protocol["field_error_limit"] for k in fields}
    thresholds.update({k:100.*protocol["observable_error_limit"] for k in observables})
    streak = {k:0 for k in thresholds}
    first = {k:None for k in thresholds}
    for row,point in zip(rows,points,strict=True):
        for k,threshold in thresholds.items():
            value = point[k]["relative_fe" if k in fields else "percent_of_locked_scale"]
            streak[k] = streak[k]+1 if value>threshold else 0
            if streak[k]==count and first[k] is None:
                first[k] = row["time"]
    return first


def _request(reference,arm,start,last,output_ids,locked,reference_protocol,path,*,max_seconds,
             defer_scoring=False,timing_event=None,output_observer=None,memory_event=None,
             frame_spool=None,setup_start=None,seeded_profile=False,step_archive=None,
             configure_solver=None,step_observer=None,defer_profile_output=False):
    if setup_start is None:
        setup_start = perf_counter()
        if timing_event is not None:
            timing_event("measured",setup_start)
    if frame_spool is not None and ((start and not seeded_profile) or defer_scoring):
        raise ValueError("disk-backed scoring requires an unseeded request")
    solver = PreparedWakeStep(reference.mesh,reference.case,reference.dt,arm,
                              max_divergence=reference_protocol["max_weak_divergence"])
    if configure_solver is not None:
        configure_solver(solver)
    if memory_event is not None:
        memory_event("solver_constructed")
    if defer_profile_output and frame_spool is None:
        raise ValueError("split-output profiles require a native frame spool")
    observer = projector = None
    if not defer_profile_output:
        observer = CylinderLift(reference.space,reference.case) if output_observer is None else output_observer
        if memory_event is not None:
            memory_event("field_observer_ready")
        projector = PrescribedTraceVelocityProjection(observer.monitor.ops,
                      np.concatenate(list(observer.monitor.fixed.values())))
        if memory_event is not None:
            memory_event("output_projection_ready")
    history = _seed(reference,solver,start)
    stage = dict(setup_s=perf_counter()-setup_start,advance_s=0.,native_fields_s=0.,
                 projection_s=0.,physical_output_checks_s=0.,serialization_s=0.,offline_scoring_s=0.)
    cadence = round(reference_protocol["factor_refresh_seconds"]/reference.dt)
    output_set,field_set = set(output_ids),set(locked)
    indices,steps,rows,traces,errors,velocity,pressure = [],[],[],[],[],[],[]
    scales = _scales(reference) if frame_spool is None else None
    failure = None
    deferred = []
    spool_s = 0.
    for i in range(start+1,last+1):
        measured = perf_counter()
        if measured-setup_start-stage["offline_scoring_s"]>max_seconds:
            failure = dict(step=i,reason="request wall budget exhausted",budget_s=max_seconds)
            break
        try:
            if memory_event is not None:
                memory_event("advance_start",i)
            step = solver.step(refresh_preconditioner=(i-1)%cadence==0)
        except RuntimeError as exc:
            steps.append(solver.last_attempt)
            stage["advance_s"] += perf_counter()-measured
            failure = dict(step=i,reason=str(exc))
            break
        stage["advance_s"] += perf_counter()-measured
        if memory_event is not None:
            memory_event("advance_complete",i)
        steps.append(step)
        if step_observer is not None:
            step_observer(solver,step)
        if i not in output_set:
            continue
        time = i*reference.dt
        if step["time"]!=time or step["pressure_time"]!=time:
            failure = dict(step=i,reason="requested time does not match candidate native time")
            break
        measured = perf_counter()
        raw,p = solver.fields()
        if step_archive is not None:
            step_archive.append(raw,p)
        stage["native_fields_s"] += perf_counter()-measured
        if defer_profile_output:
            tick = perf_counter()
            frame_spool.append(raw,p)
            spool_s += perf_counter()-tick
            indices.append(i)
            rows.append(dict(time=time,internal_weak_divergence=step["weak_divergence"]))
            if i in field_set:
                velocity.append(raw)
                pressure.append(p)
            continue
        measured = perf_counter()
        u = projector.project(raw)
        stage["projection_s"] += perf_counter()-measured
        measured = perf_counter()
        row,trace = observer.row(time,u,p)
        row["internal_weak_divergence"] = step["weak_divergence"]
        indices.append(i)
        rows.append(row)
        traces.append(trace)
        if i in field_set:
            velocity.append(u)
            pressure.append(p)
        stage["physical_output_checks_s"] += perf_counter()-measured
        if frame_spool is not None:
            measured = perf_counter()
            frame_spool.append(u,p)
            spool_s += perf_counter()-measured
        elif defer_scoring:
            deferred.append((i,u,p,row,trace))
        else:
            measured = perf_counter()
            errors.append(_score_frame(reference,observer,i,u,p,row,trace,scales))
            stage["offline_scoring_s"] += perf_counter()-measured
    c = solver.layout.velocity_to_canonical
    if memory_event is not None:
        memory_event("serialization_start")
    measured = perf_counter()
    uv = dict(velocity=np.asarray(velocity),pressure=np.asarray(pressure))
    actual = field_set.intersection(indices)
    _save(path,**uv,times=np.asarray([i*reference.dt for i in indices]),
          field_times=np.asarray([i*reference.dt for i in sorted(actual)]),
          theta=observer.theta if observer is not None else np.asarray([]),cylinder_pressure=np.asarray(traces))
    checkpoint = path.with_name(path.stem+"_history.npz")
    checkpoint_u,checkpoint_p = solver.fields()
    _save(checkpoint,velocity=checkpoint_u,older=solver.layout.older.x.array.reshape(-1,2)[c],
          pressure=np.asarray([] if checkpoint_p is None else checkpoint_p),step=solver.step_number,
          dt=reference.dt,arm=arm,mesh_sha256=mesh_fingerprint(reference.mesh))
    stage["serialization_s"] += perf_counter()-measured
    if frame_spool is not None:
        stage["spool_write_s"] = spool_s
        stage["spool_bytes"] = frame_spool.size_bytes
    measured_end = perf_counter()
    wall = measured_end-setup_start-stage["offline_scoring_s"]
    if timing_event is not None:
        timing_event("offline",measured_end,wall)
    offline_start = perf_counter()
    for i,u,p,row,trace in deferred:
        errors.append(_score_frame(reference,observer,i,u,p,row,trace,scales))
    scores = []
    if frame_spool is None and failure is None and locked:
        for selected in (locked[:8],locked[8:]):
            if selected:
                field_ids = [locked.index(i) for i in selected]
                row_ids = [indices.index(i) for i in selected]
                scores.append(reference.locked_score(selected,{k:v[field_ids] for k,v in uv.items()},
                                                      [rows[i] for i in row_ids],reference_protocol))
    dense = [j for j,i in enumerate(indices) if i>=reference.wake_ids[0]]
    phase = (_phase_summary(reference,[indices[j] for j in dense],[rows[j] for j in dense],scales)
             if frame_spool is None else {})
    if defer_scoring:
        stage["offline_scoring_s"] = perf_counter()-offline_start
    return dict(arm=arm,status="completed" if failure is None else "failed",failure=failure,history=history,
                solved_steps=solver.step_number-start,requested_steps=last-start,rows=rows,
                per_step=steps,errors=errors,stages=stage,linear=_summarize_steps(steps),scores=scores,
                request_s=wall,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                archive=path.name,sha256=file_sha256(path),output_bytes=path.stat().st_size,
                checkpoint=checkpoint.name,checkpoint_sha256=file_sha256(checkpoint),
                phase=phase)


def _cost_projection(row,final,emitted):
    stages = row["stages"]
    count = row["solved_steps"]
    frame_count = len(row["rows"])
    frame_s = sum(stages[k] for k in ("native_fields_s","projection_s","physical_output_checks_s"))/frame_count
    step_s = stages["advance_s"]/count
    estimate = stages["setup_s"]+final*step_s+emitted*frame_s+stages["serialization_s"]
    return dict(warm_step_mean_s=step_s,emitted_frame_mean_s=frame_s,estimated_1232_step_request_s=estimate)


def _plot_runs(output,reference,cfg,runs,prefix):
    base = output/prefix
    base.mkdir()
    mapping = {name:row for name,row in runs.items() if row["status"]=="completed"}
    if not mapping:
        return []
    times = [r["time"] for r in next(iter(mapping.values()))["rows"] if r["time"]>=cfg["dense_from"]]
    ids = [round(t/reference.dt) for t in times]
    grid = set(ids)
    planned = [(t,round(t/reference.dt)) for t in cfg["trace_times"] if round(t/reference.dt) in grid]
    wake = {"reference":[reference.rows[i] for i in ids]}
    traces = {"reference":[reference.traces[i] for _,i in planned]}
    for arm,row in mapping.items():
        wake[arm] = [r for r in row["rows"] if r["time"] in times]
        with np.load(output/row["archive"],allow_pickle=False) as archive:
            archive_indices = {round(t/reference.dt):j for j,t in enumerate(archive["times"])}
            traces[arm] = [archive["cylinder_pressure"][archive_indices[i]] for _,i in planned]
    files = save_wake_plots(base,wake,{k:v["phase"] for k,v in mapping.items()},
                           dict(times=[t for t,_ in planned],theta=reference.lift.theta,sampled=traces),
                           include_total_and_viscous=True)
    return [str(Path(prefix)/name) for name in files]


def _advance(metrics,config,protocol):
    results = {}
    for arm in ("P1","N1"):
        decisions = {}
        for start,rows in metrics["segments"].items():
            base,candidate = rows["O0"],rows[arm]
            threshold = 1.-config["minimum_dense_improvement_fraction"]
            a,b = base["phase"],candidate["phase"]
            decisions[start] = dict(
                pressure_lift=bool(a and b and b["pressure_lift"]["same_time_rms"]
                                   <=threshold*a["pressure_lift"]["same_time_rms"]),
                crossing_phase=bool(a and b and b["phase_rms_offset_s"] is not None
                                    and a["phase_rms_offset_s"] is not None
                                    and b["phase_rms_offset_s"]<=threshold*a["phase_rms_offset_s"]
                                    and b["missing_crossings"]==0
                                    and a["matched_crossings"]==b["matched_crossings"]),
                continuity_trace_flux=(candidate["status"]=="completed" and base["status"]=="completed"
                  and all(r["internal_weak_divergence"]<=protocol["max_weak_divergence"]
                    and r["weak_divergence"]<=protocol["max_weak_divergence"]
                    and abs(r["net_flux"])<=protocol["max_flux"]
                    and r["boundary_error"]<=protocol["max_boundary_error"] for r in candidate["rows"])))
        cap = config["maximum_projected_cost_ratio"]
        costs = [r.get("projection",{}).get("estimated_1232_step_request_s") for r in metrics["profiles"][arm]]
        control = [r.get("projection",{}).get("estimated_1232_step_request_s") for r in metrics["profiles"]["Nstar"]]
        cost_passed = all(a is not None and b is not None and a<=cap*b for a,b in zip(costs,control,strict=True))
        results[arm] = dict(segments=decisions,projected_cost_passed=cost_passed,
            passed=cost_passed and all(all(v.values()) for v in decisions.values()),
            estimated_cold_s=median(costs) if all(v is not None for v in costs) else None)
    return results


def _continue_metrics(path,output,meta,initial,root):
    previous = json.loads(path.read_text())
    if (previous["config"]["config_sha256"]!=meta["config_sha256"]
            or previous["config"]["runtime"]!=meta["runtime"]
            or previous["metrics"].get("preflight",{}).get("passed") is not True
            or previous["git_dirty"] is not False
            or previous["metrics"]["status"] not in ("running","paused_after_request_budget")):
        raise ValueError("continuation requires committed, compatible partial evidence")
    allowed = {"src/physgraph/experiments/flow_nonlinear_wake.py","scripts/run_flow_nonlinear_wake.py"}
    diff = subprocess.run(["git","diff","--name-only",previous["code_revision"],initial["code_revision"]],
                          check=True,cwd=root,capture_output=True,text=True).stdout.splitlines()
    if not set(diff)<=allowed:
        raise ValueError("scientific implementation changed since the saved experiment")
    complete = previous["metrics"]
    inherited = [r for rows in complete["profiles"].values() for r in rows]
    inherited.extend(r for rows in complete["segments"].values() for r in rows.values())
    inherited.extend(complete["from_rest"].values())
    origin = {k:previous[k] for k in ("code_revision","source_sha256")}
    for row in inherited:
        row.setdefault("execution_source",origin)
        for name in ("archive","checkpoint"):
            filename = Path(row[name])
            if filename.name!=str(filename):
                raise ValueError("invalid continuation artifact path")
            field_hash = row["sha256" if name=="archive" else "checkpoint_sha256"]
            copyfile(_verified(path.parent/filename,field_hash),output/filename)
    meta["continuation"] = {"path":str(path.resolve()),"sha256":file_sha256(path),**origin}
    complete.update(status="running",plots=[])
    return complete


def run_nonlinear_wake(config_path,archive,prior_path,output,*,preflight_only=False,
                       continue_from=None,max_requests=None):
    if max_requests is not None and max_requests<1:
        raise ValueError("request budget must be positive")
    if preflight_only and continue_from is not None:
        raise ValueError("preflight replay does not import earlier attempts")
    begin = perf_counter()
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split()!=[digest,config_path.name]:
        raise ValueError("experiment configuration checksum mismatch")
    cfg = json.loads(config_path.read_text())
    initial = environment_manifest()
    if initial["git_dirty"] is not False:
        raise ValueError("run the committed experiment from a clean worktree")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    from mpi4py import MPI

    env = _runtime_identity()
    env["ranks"] = MPI.COMM_WORLD.Get_size()
    meta = dict(cfg,config_sha256=digest,archive_path=str(archive.resolve()),case_parameters=None,
                runtime=env,reference_scoring="offline",solver_timing="cold solver setup, shared JIT disk cache",
                prior_probe_path=str(prior_path.resolve()))
    metrics = dict(status="running",profiles={},segments={},from_rest={},plots=[])
    manifest_path = output/"manifest.json"
    request_count = 0
    execution_source = {k:initial[k] for k in ("code_revision","source_sha256")}

    def record():
        temporary = manifest_path.with_suffix(".tmp")
        result = write_manifest(temporary,meta,metrics,perf_counter()-begin)
        if result["source_sha256"]!=initial["source_sha256"]:
            raise RuntimeError("source changed during the experiment")
        temporary.replace(manifest_path)
        return result

    def budget_used():
        if max_requests is None or request_count<max_requests:
            return False
        metrics["status"] = "paused_after_request_budget"
        return True

    try:
        if (cfg["schema"],cfg["fine_level"],cfg["dt"],cfg["final_time"])!=(1,8,.005,6.16):
            raise ValueError("unsupported bounded convection protocol")
        if env["ranks"]!=1 or any(env["thread_env"][k]!="1" for k in
                                  ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
            raise ValueError("pin one MPI rank and one OpenMP, OpenBLAS and MKL thread")
        root = Path(__file__).resolve().parents[3]
        prior = json.loads(_verified(prior_path,cfg["prior_probe_sha256"]).read_text())
        protocol = json.loads(_verified(root/"configs/experiments/flow_model_screen.json",
                                        cfg["screen_sha256"]).read_text())
        reference = Reference(archive,cfg,protocol)
        if reference.dt!=cfg["dt"]:
            raise ValueError("reference timestep mismatch")
        meta["case_parameters"] = asdict(reference.case)
        meta["mesh"] = dict(sha256=mesh_fingerprint(reference.mesh),quality=mesh_quality(reference.mesh),
                            velocity_dofs=2*len(reference.space.points),pressure_dofs=len(reference.mesh.nodes))
        if continue_from is None:
            metrics["preflight"] = _preflight(reference,archive,cfg,prior,protocol)
        else:
            metrics = _continue_metrics(continue_from,output,meta,initial,root)
        if not metrics["preflight"]["passed"] or preflight_only:
            metrics["status"] = "preflight_complete" if metrics["preflight"]["passed"] else "preflight_failed"
            return record()
        record()

        dt = reference.dt
        stride = round(protocol["sample_dt"]/dt)
        final = reference.final
        fixed = list(range(stride,reference.short_steps+1,stride))
        wake_start = round(protocol["horizons"][-1][0]/dt)
        locked = fixed+[wake_start+i for i in fixed]
        cold_ids = fixed+reference.wake_ids
        for arm in ARMS:
            metrics["profiles"].setdefault(arm,[])
        start = round(cfg["profile_start"]/dt)
        for repeat in range(cfg["profile_repeats"]):
            for arm in (ARMS if repeat%2==0 else ARMS[::-1]):
                if len(metrics["profiles"][arm])>repeat:
                    continue
                if budget_used():
                    return record()
                ids = list(range(start+1,start+cfg["profile_steps"]+1))
                row = _request(reference,arm,start,ids[-1],ids,[],protocol,
                               output/f"profile_{repeat}_{arm}.npz",max_seconds=cfg["segment_request_budget_s"])
                if row["status"]=="completed":
                    row["projection"] = _cost_projection(row,final,len(cold_ids))
                row["execution_source"] = execution_source
                metrics["profiles"][arm].append(row)
                request_count += 1
                print(f"profile {repeat} {arm} {row['status']} {row['request_s']:.2f}s",flush=True)
                record()

        for begin_time in cfg["segment_starts"]:
            start = round(begin_time/dt)
            ids = list(range(start+1,final+1))
            segment = metrics["segments"].setdefault(str(begin_time),{})
            for arm in ("O0","P1","N1"):
                if arm in segment:
                    continue
                if budget_used():
                    return record()
                row = _request(reference,arm,start,final,ids,[],protocol,output/f"segment_{start}_{arm}.npz",
                               max_seconds=cfg["segment_request_budget_s"])
                row["first_sustained_exceedance_at_s"] = _sustained_errors(
                    row["rows"],row["errors"],protocol,cfg["sustained_samples"])
                row["execution_source"] = execution_source
                segment[arm] = row
                request_count += 1
                print(f"segment {begin_time} {arm} {row['status']} {row['request_s']:.2f}s",flush=True)
                record()
            metrics["plots"] += _plot_runs(output,reference,cfg,segment,f"segment_{start}_plots")
        metrics["advancement"] = _advance(metrics,cfg,protocol)
        passed = [arm for arm,row in metrics["advancement"].items() if row["passed"]]
        if not passed:
            metrics["status"] = "no_segment_candidate"
            return record()

        selected = min(passed,key=lambda arm:metrics["advancement"][arm]["estimated_cold_s"])
        metrics["selected_arm"] = selected
        record()
        for arm,budget in ((selected,cfg["from_rest_request_budget_s"]),("Nstar",cfg["matched_request_budget_s"])):
            if arm in metrics["from_rest"]:
                row = metrics["from_rest"][arm]
            else:
                if budget_used():
                    return record()
                row = _request(reference,arm,0,final,cold_ids,locked,protocol,output/f"cold_{arm}.npz",
                               max_seconds=budget)
                metrics["from_rest"][arm] = row
                row["execution_source"] = execution_source
                request_count += 1
                row["accuracy_passed"] = len(row["scores"])==2 and all(s["accuracy_passed"] for s in row["scores"])
                print(f"from rest {arm} {row['status']} {row['request_s']:.2f}s accuracy={row['accuracy_passed']}",flush=True)
                record()
            if not row["accuracy_passed"]:
                break
        cold = metrics["from_rest"]
        metrics["plots"] += _plot_runs(output,reference,cfg,cold,"from_rest_plots")
        metrics["speedup"] = None
        if cold.get("Nstar",{}).get("accuracy_passed"):
            ratio = cold["Nstar"]["request_s"]/cold[selected]["request_s"]
            metrics["speedup"] = ratio
            metrics["two_x_measured"] = ratio>=2.
            metrics["status"] = "qualified_faster" if ratio>1. else "qualified_accuracy_only"
        elif cold[selected]["accuracy_passed"]:
            metrics["status"] = "qualified_accuracy_cost_unverified"
        else:
            metrics["status"] = "candidate_failed_from_rest"
        return record()
    except Exception as error:
        metrics.update(status="failed",failure=f"{type(error).__name__}: {error}")
        record()
        raise
