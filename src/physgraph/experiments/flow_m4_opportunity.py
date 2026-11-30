"""A separately budgeted level-16 fixed-system and autonomous CPU study."""
import hashlib
import os
from pathlib import Path
from shutil import copyfile, copytree
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np

from physgraph.experiments.flow_m3_cold import spool_for
from physgraph.experiments.flow_m3_cold_study import effective_ceiling, memory_sample, verify
from physgraph.experiments.flow_m3_reference import ROOT, frozen_settings, schedule
from physgraph.experiments.flow_m4 import CLAIMS, CPU_LOCK, _claim, _exec_worker, _worker_capacity, constrain_worker
from physgraph.experiments.flow_m4_probes import CorrectionHistory, FixedSystems, injected_guess
from physgraph.experiments.flow_m4_registry import _source_at, register_baseline
from physgraph.experiments.flow_m4_workload import geometry, geometry_record, profile_seed
from physgraph.experiments.flow_n1_m3 import MIB, _atomic, _exclusive, _json, _runtime, _validate_steps
from physgraph.experiments.flow_nonlinear_wake import _request
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256

PROTOCOL = ROOT/"configs/experiments/flow_m4_opportunity_v1.json"


def protocol():
    cfg, digest = _json(PROTOCOL), file_sha256(PROTOCOL)
    if (PROTOCOL.with_suffix(".sha256").read_text().split() != [digest, str(PROTOCOL.relative_to(ROOT))]
            or cfg["schema"]!=1 or cfg["level"]!=16 or cfg["aggregate_s"]!=600
            or cfg["memory_reserve_bytes"]!=512*MIB or cfg["retry_limit"]):
        raise ValueError("unexpected opportunity protocol")
    cap = cfg["caps_s"]
    if 4*sum(cap[k] for k in ("fixed","deterministic","graph"))+cap["zero"]+cap["safeguards"] > cfg["aggregate_s"]:
        raise ValueError("preregistered caps exceed the allocation")
    return cfg, digest


def split_output_protocol():
    path = PROTOCOL.with_name("flow_m4_opportunity_split_output_v1.json")
    cfg, digest = _json(path), file_sha256(path)
    if (path.with_suffix(".sha256").read_text().split()!=[digest,str(path.relative_to(ROOT))]
            or cfg["schema"]!=1 or not cfg["starting_allocation_must_be_unspent"]):
        raise ValueError("unverified split-output protocol")
    return cfg,digest


def _grid(cfg):
    return geometry({"level":cfg["level"],"mesh":"original","dt":cfg["dt"],"steps":cfg["full_steps"]}, {})


def _load_seed(folder, job, grid):
    start = job["start"]
    if start:
        with np.load(verify(folder/"seed.npz",job["seed_sha256"]),allow_pickle=False) as seed:
            if (seed["step"].item()!=start or seed["dt"].item()!=grid.dt
                    or seed["mesh_sha256"].item()!=job["mesh_sha256"]):
                raise ValueError("profile seed does not address the current native mesh and time")
            grid.u = {start: seed["velocity"], start-1: seed["older"]}
            grid.p = {start: seed["pressure"]}
    elif job["seed_sha256"] is not None:
        raise ValueError("a rest profile cannot receive pressure or archived history")


def _deny_reference_reads(folder):
    """The isolated worker receives a seed only. Audit Python file opens during evolution."""
    forbidden = ("trajectory.npz", "velocity_reactions.npy")
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str,bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.name in forbidden or "trajectory" in path.parts or (path.name=="seed.npz"
                                                                    and path.resolve()==folder/"seed.npz"):
            raise RuntimeError(f"reference read attempted during autonomous advancement: {path}")
    sys.addaudithook(audit)


def _safeguards(grid, folder):
    solver = PreparedWakeStep(grid.mesh,grid.case,grid.dt,"N1")
    solver.measure_opportunity = True
    rest, no_pressure = solver.fields()
    if no_pressure is not None or np.any(rest):
        raise ValueError("startup must have zero velocity and unavailable physical pressure")
    tokens = []
    def capture(system):
        tokens.append(system.token)
    solver.current_system_observer = capture
    baseline_step = solver.step(refresh_preconditioner=True)
    solver.current_system_observer = None
    baseline = tuple(x.copy() for x in solver.fields())
    older = solver.layout.older.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical].copy()
    def reset(state=None):
        if state is None:
            solver.load_timed_history(0.,rest,0.,rest,None,pressure_datum="natural")
        else:
            solver.load_timed_history(grid.dt,state[0],0.,state[1],state[2],pressure_datum="natural")

    cases = ("zero","preconditioner","random","large","gauge","essential","wrong_length",
             "nan","inf","stale_system","unfavorable","ksp_nonconvergence","double_ksp_failure")
    output = {}
    rng = np.random.default_rng(6315)
    original = solver._linear_trial
    try:
        for name in cases:
            reset()
            calls = []
            rhs_before = []
            solver._linear_trial = original
            if name=="zero":
                solver.correction_initializer = lambda system: system.guess(np.zeros(system.shape))
            elif name=="preconditioner":
                solver.correction_initializer = lambda system: system.pc_guess()
            elif name.endswith(("nonconvergence","failure")):
                solver.correction_initializer = lambda system: system.guess(np.zeros(system.shape))
                def fail_once(matrix,rhs,*args,**kwargs):
                    fields = solver.fields()
                    if fields[1] is not None or not np.array_equal(fields[0],rest):
                        raise AssertionError("failed trial committed a physical state")
                    if rhs_before and not np.array_equal(rhs.array,rhs_before[0]):
                        raise AssertionError("fallback changed the current RHS")
                    calls.append(1)
                    rhs_before.append(rhs.array.copy())
                    rtol,atol,divtol,max_it = solver.ksp.getTolerances()
                    if len(calls)==1 or name=="double_ksp_failure":
                        solver.ksp.setTolerances(max_it=0)
                    try:
                        return original(matrix,rhs,*args,**kwargs)
                    finally:
                        solver.ksp.setTolerances(rtol=rtol,atol=atol,divtol=divtol,max_it=max_it)
                solver._linear_trial = fail_once
            else:
                solver.correction_initializer = lambda system: injected_guess(system,name,rng,tokens[0])
            fault_start = perf_counter()
            if name=="double_ksp_failure":
                try:
                    solver.step(refresh_preconditioner=True)
                except RuntimeError:
                    if len(calls)!=2 or solver.step_number or solver.fields()[1] is not None or np.any(solver.fields()[0]):
                        raise AssertionError("double failure committed state or exceeded one fallback")
                    output[name] = dict(accepted=False, failed=True, record=solver.last_attempt,
                                        wall_s=perf_counter()-fault_start)
                    continue
                raise AssertionError("both safely injected KSP failures were accepted")
            step = solver.step(refresh_preconditioner=True)
            difference = max(float(np.max(np.abs(a-b))) for a,b in zip(solver.fields(),baseline,strict=True))
            fallback = "learned_attempt" in step
            if (fallback!=(name not in ("zero","preconditioner")) or difference>1e-9
                    or step["pressure_time"]!=grid.dt or (calls and len(calls)!=2)):
                raise AssertionError(f"unexpected accepted state or retry count after {name}")
            output[name] = dict(accepted=True,fallback=fallback,difference_linf=difference,record=step,
                                wall_s=perf_counter()-fault_start)
    finally:
        solver._linear_trial = original
        solver.correction_initializer = None
    reset((baseline[0],older,baseline[1]))
    solver.step(refresh_preconditioner=True)
    uninterrupted = tuple(x.copy() for x in solver.fields())
    checkpoint = folder/"startup_checkpoint.npz"
    _save(checkpoint, velocity=baseline[0],older=older,pressure=baseline[1],step=1,dt=grid.dt)
    with np.load(checkpoint,allow_pickle=False) as data:
        reset((data["velocity"],data["older"],data["pressure"]))
    restarted = solver.step(refresh_preconditioner=True)
    delta = max(float(np.max(np.abs(a-b))) for a,b in zip(uninterrupted,solver.fields(),strict=True))
    if delta>1e-9 or restarted["pressure_time"]!=2*grid.dt:
        raise AssertionError("native checkpoint restart failed")
    return dict(cases=output,restart_difference_linf=delta,restart_pressure_time_s=restarted["pressure_time"],
                checkpoint_sha256=file_sha256(checkpoint),startup=baseline_step)


def worker(path):
    job, folder = _json(path), path.parent
    constrain_worker(job)
    cfg,digest = protocol()
    source = environment_manifest()
    if (job["protocol_sha256"]!=digest or source["git_dirty"] is not False
            or job["source_sha256"]!=source["source_sha256"] or job["revision"]!=source["code_revision"]
            or job["runtime"]!=_runtime() or job["start"] not in cfg["starts"]):
        raise ValueError("worker protocol, source or runtime mismatch")
    split_output = job.get("split_output_sha256") is not None
    if split_output and job["split_output_sha256"]!=split_output_protocol()[1]:
        raise ValueError("split-output worker protocol mismatch")
    start,mode = job["start"],job["arm"]
    if mode not in cfg["caps_s"] or job["cap_s"]!=cfg["caps_s"][mode]:
        raise ValueError("worker mode or cap differs from frozen plan")

    def timing(phase, at, measured_s=None):
        _atomic(folder/"timing.json",dict(phase=phase,monotonic_s=at,measured_s=measured_s))

    begin = perf_counter()
    timing("measured",begin)
    grid = _grid(cfg)
    mesh = geometry_record(grid)
    if mesh["mesh_sha256"]!=job["mesh_sha256"] or mesh["velocity_dofs"]+mesh["pressure_dofs"]!=cfg["dofs"]:
        raise ValueError("worker must use the sealed native level-16 mesh")
    _load_seed(folder,job,grid)
    _deny_reference_reads(folder)
    if mode=="safeguards":
        result = dict(status="completed",safeguards=_safeguards(grid,folder),stages={},linear={})
        result["request_s"] = perf_counter()-begin
    else:
        original,screen = frozen_settings()
        emitted,locked = schedule(grid,screen)
        last = start+cfg["steps"]
        history = CorrectionHistory()
        fixed = FixedSystems(cfg,start,history)
        graph = {}
        graph_steps = []

        def configure(solver):
            solver.measure_opportunity = True
            if mode=="fixed":
                solver.current_system_observer = fixed
            elif mode=="graph":
                tick = perf_counter()
                import torch
                from physgraph.models.mixed_correction_graph import GraphCorrectionInitializer, MixedCorrectionGraph

                torch.manual_seed(cfg["graph_seed"])
                torch.set_num_threads(1)
                model = MixedCorrectionGraph(width=cfg["graph_width"])
                weights = hashlib.sha256()
                for key, tensor in model.state_dict().items():
                    weights.update(key.encode())
                    weights.update(tensor.detach().numpy().tobytes())
                graph["model_sha256"] = weights.hexdigest()
                graph["import_and_model_s"] = perf_counter()-tick
                graph["initializer"] = GraphCorrectionInitializer(solver,grid.case,model,device="cpu")
                solver.correction_initializer = graph["initializer"]
            else:
                solver.correction_initializer = lambda system: history.propose(system, job["initializer"])

        def observe(solver, record):
            if mode in ("fixed","deterministic"):
                history.accept(solver,record)
            if graph:
                graph_steps.append(dict(step=record["step"],**graph["initializer"].last_timings))

        result = _request(grid,"N1",start,last,[i for i in emitted if start<i<=last],
                          [i for i in locked if start<i<=last],screen,folder/"fields.npz",
                          max_seconds=job["cap_s"],timing_event=timing,frame_spool=spool_for(grid,folder),
                          setup_start=begin,seeded_profile=bool(start),configure_solver=configure,
                          step_observer=observe,defer_profile_output=split_output)
        if result["status"]=="completed":
            _validate_steps(result,job|{"arm":"N1","last":last},grid.dt)
        if mode=="fixed":
            result["fixed_samples"] = fixed.samples
            result["diagnostic_s"] = sum(r.get("diagnostic_s",0.) for r in result["per_step"])
        if graph:
            initializer = graph.pop("initializer")
            result["graph"] = graph | dict(mesh_setup_s=initializer.mesh_preparation_s,device="cpu",
                                           nodes=len(grid.space.points),
                                           edges=initializer.graph.src.numel(),steps=graph_steps)
    result["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    result.update(run_order=job.get("order"),mode=mode,initializer=job.get("initializer"),
                  window_start_s=start*grid.dt,mesh=mesh,environment=source,archive_reads_during_evolution=0,
                  split_output=split_output)
    _atomic(folder/"request.json",result)


def _baseline(out,cfg):
    registry_path = out/"registry.json"
    registry = _json(registry_path) if registry_path.exists() else register_baseline(registry_path)
    if registry_path.exists():
        # Bind the supplied registry to the original M4-0 seal and independently
        # recheck the exact archive when constructing each diagnostic seed.
        original_registry = ROOT.parent/"flow-n1-m4/outputs/m4-final-verification/registry.json"
        original = _json(original_registry)
        if registry!=original:
            raise ValueError("newly recovered registry differs from the sealed M4-0 registry")
    replica_path = ROOT.parent/"flow-n1-m4/outputs/m4-b-live/manifest.json"
    replica = _json(verify(replica_path,cfg["baseline_replication_sha256"]))
    _source_at(ROOT,replica["source"]["code_revision"],replica["source"])
    qualified = replica["verdict"]
    if (not qualified["accuracy_passed"] or not qualified["timing_passed"]
            or qualified["qualified_classical"]!="N1"
            or [p["order"] for p in qualified["pairs"]]!=[["N1","Nstar"],["Nstar","N1"]]
            or replica["reference"]["archive_sha256"]!=registry["references"]["16"]["archive_sha256"]
            or replica["reference"]["mesh_sha256"]!=registry["references"]["16"]["mesh_sha256"]):
        raise ValueError("level-16 baseline is incompatible or unqualified")
    for attempt in replica["attempts"]:
        verify(replica_path.parent/attempt["dir"]/attempt["result"],attempt["result_sha256"])
    return registry,replica


def select_candidate(fixed):
    samples = [sample for result in fixed for sample in result["fixed_samples"]]
    if not samples:
        return None
    choices = {}
    for name in ("previous","extrapolated","preconditioner"):
        rows = [sample["results"][name] for sample in samples]
        if all(row["guard_accepts"] for row in rows):
            choices[name] = sum(row["complete_s"] for row in rows)
    return min(choices,key=choices.get) if choices else None


def run(output, *, wait_s=75, unspent=None):
    cfg,digest = protocol()
    split,digest_split = None,None
    prior = None
    if unspent is not None:
        prior = _json(unspent/"manifest.json")
        if (prior["allocation_sha256"]!=digest or prior["status"]!="campaign_finished"
                or prior["attempts"] or prior["charged_s"] or not prior["skipped"]
                or any(row["reason"]!="live resources" for row in prior["skipped"])):
            raise ValueError("split-output admission requires the retained unspent initial allocation")
        split,digest_split = split_output_protocol()
    source = environment_manifest()
    if source["git_dirty"] is not False:
        raise ValueError("commit opportunity source before launching workers")
    subprocess.run(["git","merge-base","--is-ancestor",cfg["baseline_revision"],"HEAD"],cwd=ROOT,check=True)
    output.mkdir(parents=True,exist_ok=True)
    manifest = output/"manifest.json"
    if manifest.exists():
        raise ValueError("retain the original opportunity manifest")
    if prior:
        from shutil import copyfile

        copyfile(unspent/"registry.json",output/"registry.json")
    registry,replica = _baseline(output,cfg)
    runtime = _runtime()
    references = registry["references"]["16"]
    baseline = next(row for row in registry["level16"]["attempts"] if row["arm"]=="N1")
    archive = ROOT.parents[1]/"outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz"
    ref = dict(path=str(archive),format="npz",archive_sha256=references["archive_sha256"])
    verify(archive,ref["archive_sha256"])
    grid = _grid(cfg)
    mesh = geometry_record(grid)
    if mesh["mesh_sha256"]!=references["mesh_sha256"]:
        raise ValueError("generated grid differs from the sealed reference")
    budget = {key:cfg[key] for key in ("id","aggregate_s","disk_budget_bytes","disk_reserve_bytes")}
    state = dict(protocol_sha256=digest,allocation_sha256=digest,authorization="Production opportunity user prompt, 600 measured seconds",
                 runtime=runtime, source=source, baseline_environment=replica["runtime"],
                 same_runtime=runtime==replica["runtime"],baseline=baseline,replicated_verdict=replica["verdict"],
                 reference=references,mesh=mesh,attempts=[],skipped=[],charged_s=0.,
                 status="preflight",allocation=budget,protocol=cfg,split_output_sha256=digest_split,
                 initial_resources=(dict(path=str(unspent),sha256=file_sha256(unspent/"manifest.json"),
                                         refused=prior["skipped"]) if prior else None))
    prior = [r for r in registry["level16"]["historical_attempts"]
             if r.get("status")=="completed" and r.get("arm")=="N1" and r.get("kind")=="profile"]
    profile_s = {r["start"]:r["request_s"] for r in prior if "start" in r}
    state["historical_profile_s"] = profile_s
    seeds = {}
    seed_root = output/"seeds"
    seed_root.mkdir()
    for start in cfg["starts"][1:]:
        path = seed_root/f"{start}.npz"
        seeds[start] = profile_seed(ref,start,grid,path)
    state["seed_sha256"] = seeds

    def save():
        state["charged_s"] = sum(a["charged_s"] for a in state["attempts"])
        _atomic(manifest,state)

    def launch(lease,mode,start,initializer=None,wait=0.):
        order = len(state["attempts"])+len(state["skipped"])+1
        cap,need = cfg["caps_s"][mode],(split or cfg)["floor_mib"][mode]*MIB
        prior_s = profile_s.get(start,max(profile_s.values(),default=19.))
        multiplier = {"fixed":1.8,"graph":2.0,"deterministic":1.3,"safeguards":2.,"zero":1.1}[mode]
        envelope = cfg["historical_forecast_margin"]*prior_s*multiplier
        task = dict(mode=mode,start=start,initializer=initializer,cap_s=cap,order=order,envelope_s=envelope)
        if envelope>cap or cap>cfg["aggregate_s"]-state["charged_s"]:
            state["skipped"].append(task|{"reason":"time envelope or allocation"})
            save()
            return None
        until = perf_counter()+wait
        capacity = _worker_capacity(output,cap,state,cfg,budget,"opportunity",mode,need)
        while capacity is None and perf_counter()<until:
            sleep(5)
            capacity = _worker_capacity(output,cap,state,cfg,budget,"opportunity",mode,need)
        if capacity is None:
            state["skipped"].append(task|{"reason":"live resources","capacity":state.pop("launch_blocker")})
            save()
            return None
        folder = output/f"{order:02d}_{mode}_{start}"
        folder.mkdir()
        if start:
            from shutil import copyfile

            copyfile(seed_root/f"{start}.npz", folder/"seed.npz")
        job = dict(arm=mode,start=start,initializer=initializer,order=order,
                   protocol_sha256=digest,revision=source["code_revision"],source_sha256=source["source_sha256"],
                   mesh_sha256=mesh["mesh_sha256"],runtime=runtime,seed_sha256=seeds.get(start),
                   split_output_sha256=digest_split)
        state["next"] = task
        state["status"] = "running"
        save()
        ok = _exec_worker(output,folder,job,cap,state,save,cfg,budget,"opportunity",need,lease)
        if state["attempts"] and state["attempts"][-1]["dir"]==folder.name:
            state["attempts"][-1].update(initializer=initializer,order=order,envelope_s=envelope)
            save()
        if not ok:
            return None
        return _json(folder/"request.json")

    save()
    with _exclusive(CPU_LOCK) as lease:
        _claim("opportunity",output,state,budget)
        fixed = {}
        # Run the standalone safeguard before split-output profiles while the
        # currently available memory is known to accommodate its N1 solver.
        if split:
            launch(lease,"safeguards",0,wait=min(wait_s,30))
        for start in cfg["starts"]:
            result = launch(lease,"fixed",start,wait=wait_s if start==0 else min(wait_s,20))
            if result:
                fixed[start] = result
        state["selected_deterministic"] = select_candidate(list(fixed.values()))
        if not split:
            launch(lease,"safeguards",0,wait=min(wait_s,40))
        if 0 in fixed:
            launch(lease,"zero",0,"zero")
        for index,start in enumerate(cfg["starts"]):
            if start not in fixed:
                continue
            modes = ["deterministic","graph"] if index%2==0 else ["graph","deterministic"]
            for mode in modes:
                if mode=="deterministic" and state["selected_deterministic"] is None:
                    continue
                launch(lease,mode,start,state["selected_deterministic"] if mode=="deterministic" else None,
                       wait=min(wait_s,30) if mode=="graph" and index==0 else min(wait_s,10))
    state["status"] = "campaign_finished"
    save()
    return state


CONTINUATION_STAGE = "opportunity-wake-continuation"


def _pending_graph(state, starts):
    attempted = {entry["start"] for entry in state["attempts"] if entry["arm"]=="graph"}
    refusals = {entry["start"]:entry for entry in state["skipped"]
                if entry["mode"]=="graph" and entry["reason"]=="live resources"}
    return {start:refusals[start] for start in starts if start in refusals and start not in attempted}


def prepare_graph_continuation(published, output, evidence):
    """Fork a checksummed ledger once while keeping its published artifacts intact."""
    cfg,digest = protocol()
    source = environment_manifest()
    with _exclusive(CPU_LOCK):
        manifest = published/"manifest.json"
        indexed = _json(evidence)["files"]
        record = indexed[str(manifest.relative_to(ROOT))]
        state = _json(verify(manifest,record["sha256"]))
        if (source["git_dirty"] is not False or state["status"]!="campaign_finished"
                or state["allocation_sha256"]!=digest
                or state["split_output_sha256"]!=split_output_protocol()[1]
                or "wake_continuation" in state or "graph_readmission" not in state):
            raise ValueError("continuation requires the original published split-output campaign")
        pending = _pending_graph(state,cfg["starts"])
        charged = sum(entry["charged_s"] for entry in state["attempts"])
        if (not pending or not np.isclose(charged,state["charged_s"],rtol=0.,atol=1e-9)
                or charged+sum(entry["cap_s"] for entry in pending.values())>cfg["aggregate_s"]):
            raise ValueError("no pending graph work fits the original allocation")
        registry = published/"registry.json"
        if registry.read_bytes()!=(ROOT.parent/"flow-n1-m4/outputs/m4-final-verification/registry.json").read_bytes():
            raise ValueError("original baseline registry changed")
        for entry in state["attempts"]:
            directory = published/entry["dir"]
            for name,checksum in entry["artifacts_sha256"].items():
                verify(directory/name,checksum)
        for start in pending:
            verify(published/"seeds"/f"{start}.npz", state["seed_sha256"][str(start)])
        claim_path = CLAIMS/f'{state["allocation"]["id"]}-{CONTINUATION_STAGE}.json'
        if claim_path.exists():
            raise ValueError("the original allocation already has a canonical wake continuation")
        output.mkdir(parents=True,exist_ok=False)
        for path in (registry, published/"before-graph-readmission.json"):
            copyfile(path,output/path.name)
        copytree(published/"seeds",output/"seeds")
        for entry in state["attempts"]:
            copytree(published/entry["dir"],output/entry["dir"])
        copyfile(manifest,output/"published-manifest.json")
        state["wake_continuation"] = dict(published_path=str(published),manifest_sha256=record["sha256"],
                                         evidence_sha256=file_sha256(evidence), pending_starts=list(pending),
                                         carried_charge_s=charged)
        state["graph_readmission_history"] = [state.pop("graph_readmission")]
        _atomic(output/"manifest.json",state)
        _claim(CONTINUATION_STAGE,output,state,state["allocation"])


def recheck_graph(output, *, wait_s=45):
    """Readmit graph windows refused before launch, charging the same ledger."""
    cfg, digest = protocol()
    _, split_digest = split_output_protocol()
    source = environment_manifest()
    manifest = output/"manifest.json"
    with _exclusive(CPU_LOCK) as lease:
        state = _json(manifest)
        if (source["git_dirty"] is not False or state["status"]!="campaign_finished"
                or state["allocation_sha256"]!=digest or state["split_output_sha256"]!=split_digest
                or state["runtime"]!=_runtime()):
            raise ValueError("readmission requires the frozen, finished split-output ledger")
        continuation = state.get("wake_continuation")
        if continuation:
            claim = _json(CLAIMS/f'{state["allocation"]["id"]}-{CONTINUATION_STAGE}.json')
            if Path(claim["output"]).resolve()!=output or claim["allocation_sha256"]!=digest:
                raise ValueError("wake continuation is not the canonical allocation ledger")
            verify(output/"published-manifest.json",continuation["manifest_sha256"])
        elif "graph_readmission" in state:
            raise ValueError("readmission requires the frozen, finished split-output ledger")
        changed = subprocess.check_output(["git","diff","--name-only",state["source"]["code_revision"],"HEAD"],
                                          cwd=ROOT,text=True).splitlines()
        changed = [path for path in changed if not path.startswith("docs/validation/")]
        allowed = {"src/physgraph/experiments/flow_m4_opportunity.py",
                   "src/physgraph/experiments/flow_m4_opportunity_analysis.py",
                   "scripts/run_flow_m4_opportunity.py","tests/test_flow_m4_opportunity.py"}
        if any(path not in allowed for path in changed):
            raise ValueError("autonomous solver, guess implementation or protocol changed since calibration")
        graph_attempts = {entry["start"]: entry for entry in state["attempts"] if entry["arm"]=="graph"}
        startup = graph_attempts.get(0)
        if startup is None or startup["status"]!="completed":
            raise ValueError("readmission envelope requires measured production graph startup memory")
        previous = _pending_graph(state,cfg["starts"])
        controls = {entry["start"]:entry for entry in state["attempts"]
                    if entry["arm"]=="fixed" and entry["status"]=="completed"}
        pending = list(previous)
        if not pending:
            return state
        if any(i not in controls for i in pending) or 0 not in controls:
            raise ValueError("readmission requires per-phase solver memory evidence")
        history = state.setdefault("graph_readmission_history",[])
        if "graph_readmission" in state:
            history.append(state["graph_readmission"])
        snapshot = output/(f"before-wake-readmission-{len(history):04d}.json" if continuation
                           else "before-graph-readmission.json")
        if snapshot.exists():
            raise ValueError("retain the existing prelaunch ledger snapshot")
        copyfile(manifest,snapshot)
        relative_peaks = {i:max(0,controls[i]["peak_sampled_rss_bytes"]-controls[0]["peak_sampled_rss_bytes"])
                          for i in pending}
        floors = {i:int(np.ceil(cfg["historical_forecast_margin"]*
                               (startup["peak_sampled_rss_bytes"]+relative_peaks[i])/MIB))*MIB for i in pending}
        state["graph_readmission"] = dict(source=source,order=pending,memory_floors_bytes=floors,
            source_manifest_sha256=file_sha256(snapshot),snapshot=snapshot.name,
            basis="observed full graph startup peak plus positive per-phase solver growth and 15% margin")
        budget = state["allocation"]

        def save():
            state["charged_s"] = sum(a["charged_s"] for a in state["attempts"])
            _atomic(manifest,state)

        save()
        for start in pending:
            prior = previous[start]
            cap, need = prior["cap_s"], floors[start]
            order = len(state["attempts"])+len(state["skipped"])+1
            if cap>cfg["aggregate_s"]-state["charged_s"]:
                state["skipped"].append(prior|dict(order=order,reason="remaining allocation",recheck=True))
                save()
                continue
            until = perf_counter()+wait_s
            capacity = _worker_capacity(output,cap,state,cfg,budget,"opportunity","graph",need)
            while capacity is None and perf_counter()<until:
                sleep(5)
                capacity = _worker_capacity(output,cap,state,cfg,budget,"opportunity","graph",need)
            if capacity is None:
                state["skipped"].append(prior|dict(order=order,recheck=True,capacity=state.pop("launch_blocker")))
                save()
                continue
            folder = output/f"{order:02d}_graph_{start}"
            folder.mkdir()
            seed = state["seed_sha256"][str(start)]
            copyfile(verify(output/"seeds"/f"{start}.npz",seed),folder/"seed.npz")
            job = dict(arm="graph",start=start,initializer=None,order=order,protocol_sha256=digest,
                       revision=source["code_revision"],source_sha256=source["source_sha256"],
                       mesh_sha256=state["mesh"]["mesh_sha256"],runtime=state["runtime"],seed_sha256=seed,
                       split_output_sha256=split_digest)
            state.update(next=prior|dict(order=order,recheck=True),status="running")
            save()
            _exec_worker(output,folder,job,cap,state,save,cfg,budget,"opportunity",need,lease)
            if state["attempts"][-1]["dir"]==folder.name:
                state["attempts"][-1].update(order=order,envelope_s=prior["envelope_s"],readmitted=True)
                save()
        state["status"] = "campaign_finished"
        save()
    return state
