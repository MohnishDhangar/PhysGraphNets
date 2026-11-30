"""M4 stage controller. Only explicitly allocated work can launch a worker."""
import ctypes
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

from physgraph.experiments.flow_m3_cold import spool_for, stream_score
from physgraph.experiments.flow_m3_cold_study import effective_ceiling, memory_sample, verify
from physgraph.experiments.flow_m3_reference import ROOT, frozen_settings
from physgraph.experiments.flow_m4_registry import PAIR_INDEX, register_baseline
from physgraph.experiments.flow_m4_workload import (
    checked_reference, geometry, geometry_record, integrate, load_protocol, native_frames,
    output_schedule, profile_seed, verify_registered_reference,
)
from physgraph.experiments.flow_n1_m3 import THREADS, _atomic, _exclusive, _json, _runtime, _utc, _validate_steps
from physgraph.experiments.flow_nonlinear_wake import _plot_runs
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256

CLI = ROOT / "scripts/run_flow_m4.py"
REPOSITORY = ROOT.parents[1]
CLAIMS = REPOSITORY / "outputs/.flow-m4-claims"
CPU_LOCK = Path("/tmp/physgraph-n1-m3-cpu.lock")


def preflight(campaign, reference_path, registry, refinement_paths):
    cfg, protocol = load_protocol()
    spec = cfg["campaigns"][campaign]
    grid = geometry(spec, cfg)
    mesh = geometry_record(grid)
    states = dict(stage="preflight", campaign=campaign, workload=spec, protocol_sha256=protocol,
                  mesh=mesh, source=environment_manifest(), runtime=_runtime(), reference=None,
                  reference_blocker=None, coverage_gaps=[], profile_history=None)
    states["fields"] = list(map(len, output_schedule(grid, spec, frozen_settings()[1])))
    if campaign == "M4-B":
        baseline = _json(registry)
        original = ROOT.parent/"flow-n1-m3-cold-stream/outputs/level16_cold_pair.kvduC6"
        from physgraph.experiments.flow_m4_registry import MEASURED, _index
        _index(original, PAIR_INDEX)
        pair = _json(original/"study/manifest.json")
        if (baseline["measured_revision"] != MEASURED or baseline["pair_index_sha256"] != PAIR_INDEX
                or baseline["carried_authorization_s"] != 0
                or pair["reference"]["mesh_sha256"] != mesh["mesh_sha256"]
                or states["runtime"] != pair["runtime"]):
            raise ValueError("verified prior M3 evidence or matched runtime is unavailable")
        prior = pair["reference"]
        path = reference_path or REPOSITORY/"outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz"
        states["reference"] = prior | dict(path=str(path), format="npz")
        verify_registered_reference(states["reference"])
        states["historical_forecast"] = pair["gate"]
        states["original_order"] = baseline["level16"]["order"]
        states["original_pair"] = [dict(arm=a["arm"], request_s=a["request_s"],
                                       accuracy_passed=a["accuracy_passed"]) for a in pair["attempts"]]
    else:
        try:
            if reference_path is None:
                raise ValueError("no independent native reference was supplied")
            registered = checked_reference(reference_path,grid,prefix=True)
            states["profile_history"] = registered
            if registered["completed_steps"]<grid.final:
                raise ValueError(f'independent native prefix ends at step {registered["completed_steps"]}')
            states["reference"] = registered
        except (OSError, ValueError, KeyError) as error:
            states["reference_blocker"] = str(error)
        covered = (states["profile_history"] or {}).get("completed_steps",0)
        states["coverage_gaps"] = [time for time in cfg["profile_times_s"]
                                   if time and round(time/grid.dt)>covered]
        if registry is not None:
            historical = _json(registry)
            if historical.get("pair_index_sha256")!=PAIR_INDEX:
                raise ValueError("M4 forecast calibration did not come from the verified M3 registry")
            prior = historical["level16"]
            ratios = [a["request_s"]/prior["forecast"]["arms"][a["arm"]]["central_s"]
                      for a in prior["attempts"]]
            states["prior_forecast_error_factor"] = max(max(ratios),1/min(ratios))
    if spec["protocol"] == "C":
        states["refinement"] = {}
        for name, path in refinement_paths.items():
            if path is None:
                continue
            other = spec | ({"level":16} if name=="spatial" else {"dt":.005,"steps":1600})
            states["refinement"][name] = checked_reference(path,geometry(other,cfg))
    return states


def freeze_allocation(path, campaign, preflight_record, cfg, protocol):
    if path is None:
        raise ValueError("a separate written M4 allocation is required")
    authorization = _json(path)
    required = {"schema","id","campaign","protocol_sha256","authorization","stages","retry_limit",
                "aggregate_s","disk_budget_bytes","disk_reserve_bytes","first_worker_minimum_bytes"}
    if (set(authorization) != required or authorization["schema"] != 1
            or authorization["campaign"] != campaign or authorization["protocol_sha256"] != protocol
            or authorization["retry_limit"] != 0 or not authorization["authorization"].strip()
            or not authorization["id"].replace("-","").isalnum()
            or not all(type(authorization[k]) is int and authorization[k] > 0
                       for k in ("aggregate_s","disk_budget_bytes","disk_reserve_bytes","first_worker_minimum_bytes"))):
        raise ValueError("invalid M4 allocation or retry policy")
    spec = preflight_record["workload"]
    expected_cold = [arm for order in spec["orders"] for arm in order]
    expected_profiles = [(round(t/spec["dt"]),arm) for t in cfg["profile_times_s"]
                         if t not in preflight_record["coverage_gaps"] for arm in ("N1","Nstar")]
    stages = authorization["stages"]
    if set(stages)-{"profile","run","score"} or not stages:
        raise ValueError("unknown allocation stage")
    if "run" in stages and ([a["arm"] for a in stages["run"]] != expected_cold
                            or any(set(a) != {"arm","cap_s"} for a in stages["run"])):
        raise ValueError("cold allocation order differs from frozen protocol")
    if "score" in stages and ([a["arm"] for a in stages["score"]] != expected_cold
                              or any(set(a) != {"arm","cap_s"} for a in stages["score"])):
        raise ValueError("scoring allocation order differs from frozen protocol")
    if "profile" in stages and ([(a["start"],a["arm"]) for a in stages["profile"]] != expected_profiles
                                or any(set(a) != {"start","arm","cap_s"} for a in stages["profile"])):
        raise ValueError("profile allocation order or contiguous phase coverage changed")
    caps = [step["cap_s"] for stage in stages.values() for step in stage]
    if any(type(c) is not int or c<=0 for c in caps) or sum(caps) > authorization["aggregate_s"]:
        raise ValueError("preregistered caps exceed the new written allocation")
    return authorization, file_sha256(path)


def _disk(directory):
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def _claim(stage, out, state, authorization):
    CLAIMS.mkdir(parents=True,exist_ok=True)
    # The claim journal records every launch authorization. A profile refused
    # before any worker starts can be re-admitted against the same allocation.
    prefix = f'{authorization["id"]}-{stage}'
    claim = CLAIMS/f"{prefix}.json"
    digest = state["allocation_sha256"]
    if digest is None:
        raise ValueError("campaign allocation was not bound")
    if claim.exists():
        claims = sorted(CLAIMS.glob(f"{prefix}-recheck-*.json"))
        prior = _json(claims[-1] if claims else claim)
        prior_state = _json(Path(prior["output"])/"manifest.json")
        prior_profile = stage=="profile" and prior_state.get("launch_blocker",{}).get("stage")=="profile"
        prior_opportunity = (stage=="opportunity" and prior_state.get("status")=="campaign_finished"
                             and prior_state.get("charged_s")==0 and prior_state.get("skipped")
                             and all(row["reason"]=="live resources" for row in prior_state["skipped"]))
        if (not (prior_profile or prior_opportunity) or prior["allocation_sha256"]!=digest
                or prior_state.get("allocation_sha256")!=digest or prior_state["attempts"]
                or Path(prior["output"])==out):
            raise ValueError("allocation stage was already claimed")
        claim = CLAIMS/f"{prefix}-recheck-{len(claims)+1:04d}.json"
    with claim.open("x") as stream:
        json.dump(dict(stage=stage, output=str(out), allocation_sha256=digest,started_utc=_utc()),stream)
        stream.flush()
        os.fsync(stream.fileno())


def admission(state, cfg, auth, output):
    spec = state["workload"]
    reasons = []
    arms = {}
    if state["reference"] is None:
        reasons.append("independent reference gate")
    if spec["protocol"]=="C" and set(state["refinement"]) != {"spatial","temporal"}:
        reasons.append("complete spatial and temporal refinement histories are missing")
    if state["campaign"] == "M4-B":
        for arm, row in state["historical_forecast"]["arms"].items():
            arms[arm] = dict(timeout_s=row["timeout_s"], required_rss_bytes=row["conservative_worker_rss_bytes"],
                             conservative_s=row["conservative_s"])
    else:
        profiles = [a for a in state["attempts"] if a["stage"]=="profile" and a["status"]=="completed"]
        starts = [round(t/spec["dt"]) for t in cfg["profile_times_s"]]
        if [(a["arm"],a["start"]) for a in profiles] != [(arm,i) for i in starts for arm in ("N1","Nstar")]:
            reasons.append("missing contiguous measured phase profiles")
        else:
            from physgraph.experiments.flow_m4_forecast import forecast
            arms = forecast(state, cfg, profiles)
    emitted, locked = state["fields"]
    count = state["mesh"]["velocity_dofs"]+state["mesh"]["pressure_dofs"]
    copies = 2 if spec["cadence"] == "every_solved_step" else 1
    per_arm = 8*(count*(copies*emitted+locked+2) + emitted*4*16*spec["level"]) + 32*1024**2
    required_disk = math.ceil(cfg["minimum_forecast_margin"]*per_arm*sum(map(len,spec["orders"])))
    available = effective_ceiling(memory_sample(os.getpid()),cfg["memory_reserve_bytes"])
    free_disk = shutil.disk_usage(output).free
    if not auth or "run" not in auth["stages"] or "score" not in auth["stages"]:
        reasons.append("written cold and offline allocation absent")
    else:
        cold = auth["stages"]["run"]
        if arms and any(arms[a["arm"]]["timeout_s"]>a["cap_s"] for a in cold):
            reasons.append("forecast exceeds a hard worker cap")
        if auth["aggregate_s"]-state["charged_s"] < sum(
                r["cap_s"] for stage in ("run","score") for r in auth["stages"][stage]):
            reasons.append("aggregate allocation insufficient")
        if (required_disk+_disk(output) > auth["disk_budget_bytes"]
                or free_disk < required_disk+auth["disk_reserve_bytes"]):
            reasons.append("disk envelope insufficient")
        if arms and available < max(a["required_rss_bytes"] for a in arms.values()):
            reasons.append("physical-memory envelope insufficient")
    return dict(passed=not reasons,reasons=reasons,arms=arms,free_disk_bytes=free_disk,
                required_disk_bytes=required_disk,worker_ceiling_bytes=available)


def _worker_capacity(out, cap, state, cfg, auth, stage, arm, need):
    ceiling = effective_ceiling(memory_sample(os.getpid()),cfg["memory_reserve_bytes"])
    disk_left = auth["disk_budget_bytes"]-_disk(out)
    if (cap > auth["aggregate_s"]-state["charged_s"] or ceiling < need or disk_left <= 0
            or shutil.disk_usage(out).free < auth["disk_reserve_bytes"]+disk_left):
        state["status"] = "resources_blocked"
        state["launch_blocker"] = dict(stage=stage, arm=arm, available_bytes=ceiling,
                                      required_bytes=need, disk_left_bytes=disk_left)
        return None
    return ceiling,disk_left


def _exec_worker(out, folder, job, cap, state, save, cfg, auth, stage, need, lease):
    capacity = _worker_capacity(out,cap,state,cfg,auth,stage,job["arm"],need)
    if capacity is None:
        save()
        return False
    ceiling,disk_left = capacity
    job = job | dict(cap_s=cap,memory_cap_bytes=ceiling,disk_cap_bytes=disk_left,
                     started_utc=_utc(),supervisor_pid=os.getpid())
    _atomic(folder/"job.json",job)
    entry = dict(stage=stage, arm=job["arm"], dir=folder.name, cap_s=cap, charged_s=cap,
                 worker_memory_ceiling_bytes=ceiling, start=job.get("start"),status="running",
                 job_sha256=file_sha256(folder/"job.json"))
    state["attempts"].append(entry)
    save()
    env = os.environ | {key:"1" for key in THREADS}
    env.update(UCX_TLS="self",MPLBACKEND="Agg",PYTHONPATH=str(ROOT/"src"))
    started = perf_counter()
    stop = None
    peak = 0
    worker_stage = {"score":"_score_worker","reference":"_reference_worker","training_smoke":"_fit_worker","opportunity":"_opportunity_worker"}.get(stage,"_worker")
    with (folder/"worker.log").open("w") as log, (folder/"memory.jsonl").open("w") as telemetry:
        process = subprocess.Popen([sys.executable,str(CLI),worker_stage,
                                    str(folder/"job.json")],cwd=ROOT,env=env,stdout=log,
                                   stderr=subprocess.STDOUT,pass_fds=(lease,),start_new_session=True)
        try:
            while process.poll() is None:
                stamp = _json(folder/"timing.json") if (folder/"timing.json").exists() else {}
                now = perf_counter()
                sample = memory_sample(process.pid)
                peak = max(peak,sample["worker"].get("VmHWM",0))
                telemetry.write(json.dumps(sample)+"\n")
                if peak > ceiling or (sample["worker"] and effective_ceiling(sample, cfg["memory_reserve_bytes"]) == 0):
                    stop = "memory_cap"
                elif _disk(out) > auth["disk_budget_bytes"] or shutil.disk_usage(out).free < auth["disk_reserve_bytes"]:
                    stop = "disk_cap"
                elif stage in ("score", "opportunity") and now-started >= cap:
                    stop = "timeout"
                elif stamp.get("phase") == "measured" and now-stamp["monotonic_s"] >= cap:
                    stop = "timeout"
                elif now-started >= cap+30:
                    stop = "process_timeout"
                if stop:
                    break
                sleep(.1)
        except BaseException:
            stop = "interrupted"
            raise
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            elapsed = perf_counter()-started
            entry.update(process_s=elapsed,process_rc=process.returncode,peak_sampled_rss_bytes=peak,
                         status=stop or "worker_failed",charged_s=min(cap,elapsed))
            name = "offline_scores.json" if stage=="score" else "request.json"
            path = folder/name
            if path.is_file():
                result = _json(path)
                entry.update(result_sha256=file_sha256(path),result=name)
                if stage != "score":
                    entry.update(request_s=result["request_s"],stages=result["stages"],linear=result["linear"],
                                 peak_process_rss_bytes=result["peak_process_rss_bytes"])
                peak_worker = result["peak_scoring_worker_rss_bytes" if stage=="score" else "peak_process_rss_bytes"]
                if stop is None and peak_worker>ceiling:
                    entry["status"] = "memory_cap"
                if (entry["status"]=="worker_failed" and process.returncode==0
                        and result.get("status","completed")=="completed"
                        and (elapsed if stage=="score" else result["request_s"])<=cap
                        and _disk(out)<=auth["disk_budget_bytes"]):
                    entry["status"] = "completed"
                if stage=="score":
                    entry["accuracy_passed"] = result["accuracy_passed"]
            telemetry.flush()
            entry["artifacts_sha256"] = {str(p.relative_to(folder)):file_sha256(p)
                                         for p in sorted(folder.rglob("*")) if p.is_file()}
            save()
    return entry["status"]=="completed"


def _verified_runtime(state):
    source = environment_manifest()
    if (source["git_dirty"] is not False or source["code_revision"] != state["source"]["code_revision"]
            or source["source_sha256"] != state["source"]["source_sha256"] or _runtime()!=state["runtime"]):
        raise ValueError("campaign requires the same clean committed source and frozen runtime")


def run_stage(stage, campaign, output, *, reference=None, registry=None, allocation=None,
              spatial_reference=None, temporal_reference=None):
    cfg, protocol = load_protocol()
    output.mkdir(parents=True,exist_ok=True)
    path = output/"manifest.json"
    with _exclusive(output/"writer.lock"):
        if stage=="preflight":
            if path.exists():
                raise ValueError("existing preflight is retained")
            state = preflight(campaign,reference,registry,
                              dict(spatial=spatial_reference,temporal=temporal_reference))
            state.update(attempts=[],charged_s=0.,allocation_sha256=None,created_utc=_utc(),
                         status="reference_blocked" if state["reference"] is None else "preflight_complete")
            _atomic(path,state)
            return state
        state = _json(path)
        if state["campaign"]!=campaign or state["protocol_sha256"]!=protocol:
            raise ValueError("stage does not match frozen workload")
        _verified_runtime(state)
        auth, digest = freeze_allocation(allocation,campaign,state,cfg,protocol) if allocation else (None,None)
        if state["allocation_sha256"] not in (None,digest) and stage!="admit":
            raise ValueError("stage changed its preregistered allocation")
        if auth:
            state["allocation_sha256"] = digest
        def save():
            state["charged_s"] = sum(a["charged_s"] for a in state["attempts"])
            state["updated_utc"] = _utc()
            _atomic(path,state)

        if stage=="admit":
            state["admission"] = admission(state,cfg,auth,output)
            state["status"] = "admitted" if state["admission"]["passed"] else "admission_blocked"
        else:
            if auth is None or stage not in auth["stages"]:
                raise ValueError(f"stage {stage} has no new written allocation")
            with _exclusive(CPU_LOCK) as lease:
                if stage=="run" and not state.get("admission",{}).get("passed"):
                    raise ValueError("cold run requires passing admission")
                if stage=="run" and not admission(state,cfg,auth,output)["passed"]:
                    state["admission"] = admission(state,cfg,auth,output)
                    state["status"] = "admission_blocked"
                    save()
                    return state
                cold = [a for a in state["attempts"] if a["stage"]=="run"]
                if stage=="score" and (len(cold)!=len(auth["stages"]["score"])
                                       or any(a["status"]!="completed" for a in cold)):
                    raise ValueError("offline scoring requires all frozen cold requests")
                if stage=="profile":
                    first = auth["stages"][stage][0]
                    capacity = _worker_capacity(output,first["cap_s"],state,cfg,auth,stage,first["arm"],
                                                auth["first_worker_minimum_bytes"])
                    if capacity is None:
                        save()
                        return state
                _claim(stage,output,state,auth)
                state["status"] = stage+"_in_progress"
                save()
                for index, task in enumerate(auth["stages"][stage]):
                    arm = task["arm"]
                    start = task.get("start",0)
                    folder = output/f"{stage}_{index+1:02d}_{arm}"
                    folder.mkdir()
                    if stage=="score":
                        job = dict(arm=arm, source_dir=str(output/cold[index]["dir"]), request_sha256=cold[index]["result_sha256"],
                                   reference=state["reference"],refinement=state.get("refinement"),
                                   emitted_sha256={k:v for k,v in cold[index]["artifacts_sha256"].items()
                                                   if k.endswith((".raw",".npz"))},
                                   campaign=campaign,protocol_sha256=protocol)
                    else:
                        job = dict(arm=arm,kind="cold" if stage=="run" else "profile",campaign=campaign,
                                   protocol_sha256=protocol,start=start,
                                   last=state["workload"]["steps"] if stage=="run" else start+cfg["profile_steps"],
                                   mesh_sha256=state["mesh"]["mesh_sha256"],runtime=state["runtime"],
                                   revision=state["source"]["code_revision"],source_sha256=state["source"]["source_sha256"])
                        if start:
                            job["seed_sha256"] = profile_seed(state["profile_history"] or state["reference"],start,
                                                              geometry(state["workload"],cfg),folder/"seed.npz")
                    need = (state["admission"]["arms"][arm]["required_rss_bytes"] if stage=="run"
                            else auth["first_worker_minimum_bytes"])
                    if not _exec_worker(output,folder,job,task["cap_s"],state,save,cfg,auth,stage,need,lease):
                        state["status"] = "resources_blocked" if state["status"]=="resources_blocked" else stage+"_failed"
                        break
                else:
                    state["status"] = stage+"_complete"
                    if stage=="score":
                        state["verdict"] = summarize(state,cfg)
        save()
        return state


def constrain_worker(job):
    parent = job["supervisor_pid"]
    pr_set_pdeathsig = 1
    if (os.getppid()!=parent or ctypes.CDLL(None).prctl(pr_set_pdeathsig,signal.SIGKILL,0,0,0)!=0
            or os.getppid()!=parent):
        raise RuntimeError("worker has no live resource supervisor")
    limit = job["disk_cap_bytes"]
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE,(min(limit,hard) if hard>=0 else limit,hard))


def worker(path):
    job = _json(path)
    folder = path.parent
    source = environment_manifest()
    if (source["git_dirty"] is not False or source["code_revision"]!=job["revision"]
            or source["source_sha256"]!=job["source_sha256"] or _runtime()!=job["runtime"]):
        raise ValueError("worker source or CPU runtime changed")
    constrain_worker(job)
    def timing(phase, at, measured_s=None):
        _atomic(folder/"timing.json",dict(phase=phase,monotonic_s=at,measured_s=measured_s))
    start = perf_counter()
    timing("measured",start)
    result = integrate(job,folder,timing,start)
    cfg, _ = load_protocol()
    if result["status"]=="completed":
        _validate_steps(result,job,cfg["campaigns"][job["campaign"]]["dt"])
    trials = [trial for step in result["per_step"] for trial in step["linear"]
              if trial.get("linear_accepted")]
    result["conditioning_indicators"] = dict(
        max_krylov_iterations=max((t["iterations"] for t in trials),default=0),
        median_krylov_iterations=median(t["iterations"] for t in trials) if trials else None,
        max_true_linear_residual=max((t["residual"] for t in trials),default=None),
        max_internal_weak_divergence=max((r["weak_divergence"] for r in result["per_step"]
                                          if "weak_divergence" in r),default=None))
    result.update(revision=job["revision"],source_sha256=job["source_sha256"],runtime=job["runtime"])
    _atomic(folder/"request.json",result)


def score_worker(path):
    job = _json(path)
    constrain_worker(job)
    cfg,digest = load_protocol()
    if digest!=job["protocol_sha256"]:
        raise ValueError("offline protocol changed")
    archive = verify_registered_reference(job["reference"])
    source = Path(job["source_dir"])
    run = _json(verify(source/"request.json",job["request_sha256"]))
    for name,checksum in job["emitted_sha256"].items():
        verify(source/name,checksum)
    original,screen = frozen_settings()
    spec = cfg["campaigns"][job["campaign"]]
    grid = geometry(spec,cfg)
    if spec["protocol"]=="C":
        from physgraph.experiments.flow_m4_full import full_score
        result,grid = full_score(grid,archive,source,run,cfg["full_interval_gates"],job["refinement"])
    else:
        result,grid = stream_score(grid,archive,spool_for(grid,source,create=False),
                                    verify(source/run["archive"],run["sha256"]),run,original,screen,frames=native_frames)
    pictures = _plot_runs(path.parent,grid,original,
                          {run["arm"]:run|result|{"archive":str(source/run["archive"])}},"plots")
    result["plots_sha256"] = {name:file_sha256(path.parent/name) for name in pictures}
    result["peak_scoring_worker_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    _atomic(path.parent/"offline_scores.json",result)


def summarize(state,cfg):
    cold = [a for a in state["attempts"] if a["stage"]=="run"]
    scores = [a for a in state["attempts"] if a["stage"]=="score"]
    records = [dict(arm=a["arm"],request_s=a["request_s"],accuracy_passed=b["accuracy_passed"])
               for a,b in zip(cold,scores,strict=True)]
    rows = [records[i:i+2] for i in range(0,len(records),2)]
    if state["campaign"]=="M4-B":
        rows.insert(0,state["original_pair"])
    pairs = []
    for row in rows:
        times = {item["arm"]:item["request_s"] for item in row}
        pairs.append(dict(raw=row,order=[item["arm"] for item in row],times_s=times,
                          ratio=times["Nstar"]/times["N1"],accuracy_passed=all(a["accuracy_passed"] for a in row)))
    ratios = [p["ratio"] for p in pairs]
    spread = (max(ratios)-min(ratios))/median(ratios)
    accuracy = all(p["accuracy_passed"] for p in pairs)
    timing = min(ratios)>1 and spread<=cfg["timing_spread_limit"]
    total = median([p["times_s"]["N1"] for p in pairs])
    per_arm = {name:all(a["accuracy_passed"] for pair in pairs for a in pair["raw"] if a["arm"]==name)
               for name in ("N1","Nstar")}
    eligible = [name for name,passed in per_arm.items() if passed]
    fastest = eligible[0] if len(eligible)==1 else None
    if len(eligible)==2 and spread<=cfg["timing_spread_limit"]:
        if min(ratios)>1:
            fastest = "N1"
        elif max(ratios)<1:
            fastest = "Nstar"
    return dict(pairs=pairs,accuracy_passed=accuracy,timing_passed=timing,
                timing_comparability_hold=spread>cfg["timing_spread_limit"],ratio_spread_fraction=spread,
                minimum_ratio=min(ratios),median_ratio=median(ratios),maximum_ratio=max(ratios),
                qualified_classical=fastest,per_arm_accuracy=per_arm,
                descriptive_level16_similarity=1.44<=median(ratios)<=1.76,
                absolute_time=dict(le_60min=total<=3600,lt_44min=total<2640,lt_41_43min=total<2485.8,
                                   within_15_to_30min=900<=total<=1800,at_most_30min=total<=1800),
                resource_passed=True)
