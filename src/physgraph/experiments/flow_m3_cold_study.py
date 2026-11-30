"""Admission, provenance and replay for the bounded cold level-16 comparison."""
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np

from physgraph.experiments.flow_m3_cold import (
    geometry, spool_for, stream_score, stress_replay, verify_saved_level8, verify_stress,
)
from physgraph.experiments.flow_m3_reference import ROOT, frozen_settings, verify_reference
from physgraph.experiments.flow_n1_m3 import (
    MIB, THREADS, _atomic, _available_memory, _configuration, _exclusive, _json, _runtime, _worker,
)
from physgraph.experiments.flow_nonlinear_wake import _plot_runs
from physgraph.io.flow_archive import _load
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256

CLI = ROOT/"scripts/run_flow_m3_cold_stream.py"
CONFIG = ROOT/"configs/experiments/flow_n1_m3_level16.json"
PLAN = CONFIG.with_name("flow_n1_m3_level16_cold_stream.json")
PAIR = CONFIG.with_name("flow_n1_m3_level16_cold_pair.json")
PROFILE_ORDER = [(step,arm) for step in (0,600,800,1100) for arm in ("N1","Nstar")]


def verify(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: expected {expected}, observed {actual}")
    return path


def _read(path):
    try:
        return path.read_text()
    except (PermissionError, FileNotFoundError, ProcessLookupError):
        return None


def _proc(pid):
    result = {}
    for line in (_read(Path(f"/proc/{pid}/status")) or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS","VmHWM"):
            result[key] = int(value.split()[0])*1024
    return result


def memory_sample(pid):
    group = next((line[3:] for line in (_read(Path(f"/proc/{pid}/cgroup")) or "").splitlines()
                  if line.startswith("0::")), "/")
    groups = {}
    path = Path(group)
    for parent in (path, *path.parents):
        base = Path("/sys/fs/cgroup")/parent.relative_to("/")
        values = {}
        for field in ("memory.max","memory.current","memory.peak","memory.events"):
            value = _read(base/field)
            if value is None:
                values[field] = None
            elif field == "memory.events":
                values[field] = {key:int(n) for key,n in (line.split() for line in value.splitlines())}
            else:
                values[field] = value.strip() if value.strip() == "max" else int(value)
        groups[str(parent)] = values
    return dict(monotonic_s=perf_counter(),host_available_bytes=_available_memory(),
                parent=_proc(os.getpid()),worker=_proc(pid),cgroups=groups)


def effective_ceiling(sample, reserve):
    limits = [sample["host_available_bytes"]]
    for group in sample["cgroups"].values():
        cap, current = group["memory.max"], group["memory.current"]
        if isinstance(cap,int):
            if current is None:
                raise ValueError("finite cgroup cap lacks usage telemetry")
            limits.append(cap-current)
    return max(0,min(limits)-reserve)


def observer(path, key):
    def observe(pid, phase, ceiling):
        with path.open("a") as log:
            log.write(json.dumps(dict(key=key,phase=phase,cutoff_bytes=ceiling,
                                      **memory_sample(pid)))+"\n")
    return observe


def ledger(previous, attempts, allocation):
    spent = sum(a.get("charged_s",a["cap_s"]) for a in attempts)
    return dict(allocation_s=allocation,prior_charged_s=previous,new_charged_s=spent,
                total_charged_s=previous+spent,remaining_s=allocation-previous-spent)


def forecast(profiles, checks, stress, phase_steps, margin, remaining, ceiling):
    if sum(phase_steps) != 1232 or len(phase_steps) != 4:
        raise ValueError("phase bands must cover every physical step")
    if ([(r["start"],r["arm"]) for r in profiles] != PROFILE_ORDER
            or any(r["status"] != "completed" for r in [*profiles,*checks])
            or [r["arm"] for r in checks] != ["N1","Nstar"]
            or stress["emitted_frames"] != 441 or stress["locked_frames"] != 16):
        raise ValueError("resource gate requires all matched verified checks and full output schedule")
    extra = stress["spool_write_s"]+stress["serialization_s"]
    arms = {}
    for arm, new in zip(("N1","Nstar"),checks,strict=True):
        runs = [r for r in profiles if r["arm"] == arm]
        stages = [r["stages"] for r in [*runs,new]]
        rates = [s["advance_s"]/24 for s in stages]
        emitted = [sum(s[k] for k in ("native_fields_s","projection_s","physical_output_checks_s"))/24
                   for s in stages]
        setup = [s["setup_s"] for s in stages]
        central = sum(n*r for n,r in zip(phase_steps,rates[:4],strict=True))
        central += 441*median(emitted)+new["stages"]["setup_s"]+extra
        upper = margin*(1232*max(rates)+441*max(emitted)+max(setup)+extra)
        # Profiles have already exercised solver and projector. Budget the entire
        # replay's RSS on top as an upper allowance for finalization overlap.
        peak = max(r["peak_process_rss_bytes"] for r in [*runs,new])
        memory = ceil(margin*(peak+stress["peak_rss_bytes"]))
        arms[arm] = dict(central_s=central,conservative_s=upper,timeout_s=ceil(upper),
                         observed_solver_rss_bytes=peak,conservative_worker_rss_bytes=memory,
                         phase_advance_s_per_step=rates[:4],new_rest_advance_s_per_step=rates[-1],
                         emitted_s_per_frame=emitted)
    total = sum(a["timeout_s"] for a in arms.values())
    memory = max(a["conservative_worker_rss_bytes"] for a in arms.values())
    return dict(arms=arms,phase_steps=phase_steps,remaining_s=remaining,memory_ceiling_bytes=ceiling,
                required_pair_timeout_s=total,required_worker_ceiling_bytes=memory,
                additional_time_s=max(0,total-remaining),additional_memory_bytes=max(0,memory-ceiling),
                time_passed=total<=remaining,memory_passed=memory<=ceiling,
                passed=total<=remaining and memory<=ceiling)


def startup_parity(attempt, profiles, output):
    arm = attempt["arm"]
    before = next(r for r in _json(profiles)["attempts"] if r["arm"] == arm and r["start"] == 0)
    archives = (profiles.parent/before["dir"],output/attempt["dir"])
    runs = [_json(verify(directory/"request.json",record["result_sha256"]))
            for directory,record in zip(archives,(before,attempt),strict=True)]
    for artifact, digest in (("archive","sha256"),("checkpoint","checkpoint_sha256")):
        first, second = [_load(verify(directory/run[artifact],run[digest]))
                         for directory,run in zip(archives,runs,strict=True)]
        if first.keys() != second.keys() or any(not np.array_equal(v,second[k]) for k,v in first.items()):
            raise ValueError(f"{arm} startup parity failed for {artifact}")
    if any(runs[0][key] != runs[1][key] for key in ("rows","history","solved_steps")):
        raise ValueError(f"{arm} startup diagnostics or history changed")
    return dict(arm=arm,passed=True,original_request_sha256=before["result_sha256"],
                request_sha256=attempt["result_sha256"])


def offline(task, output, reserve, **arguments):
    folder = Path(arguments.get("folder", output))
    job = output/f"{task}_{folder.name}.json"
    _atomic(job,dict(task=task,**{key:str(value) for key,value in arguments.items()}))
    observe = observer(output/"memory.jsonl",task)
    launch = memory_sample(os.getpid())
    ceiling = effective_ceiling(launch,reserve)
    started = perf_counter()
    with job.with_suffix(".log").open("w") as log:
        process = subprocess.Popen([sys.executable,str(CLI),"offline",str(job)],cwd=ROOT,
                                   stdout=log,stderr=subprocess.STDOUT)
        failure = None
        try:
            while process.poll() is None:
                observe(process.pid,"offline",ceiling)
                if _proc(process.pid).get("VmRSS",0) > ceiling:
                    failure = "memory_cap"
                    break
                if perf_counter()-started > 180:
                    failure = "offline_timeout"
                    break
                sleep(.1)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            _atomic(job.with_suffix(".exit.json"),
                    dict(exit_code=process.returncode,stop=failure,elapsed_s=perf_counter()-started,
                         memory_ceiling_bytes=ceiling,before=launch))
    if process.returncode:
        raise RuntimeError(f"{task} failed; inspect {job.with_suffix('.log')}")


def run_offline(job):
    task = job["task"]
    archive, folder = (Path(job[key]) for key in ("archive","folder"))
    if task == "preflight":
        cfg, _ = _configuration(CONFIG,16)
        _atomic(folder/"reference_preflight.json",verify_reference(cfg,archive))
    elif task == "saved":
        cfg, _ = _configuration(CONFIG.with_name("flow_n1_m3_level8.json"),8)
        verify_saved_level8(cfg,archive,_json(Path(job["gate"])),Path(job["level8_study"]),folder)
    elif task == "stress_write":
        stress_replay(16,archive,folder)
    elif task == "stress_score":
        verify_stress(archive,folder)
    elif task == "score":
        original, screen = frozen_settings()
        run = _json(folder/"request.json")
        grid = geometry(16,original,screen)
        cfg, _ = _configuration(CONFIG,16)
        result, grid = stream_score(grid,verify(archive,cfg["archive_sha256"]),
                                 spool_for(grid,folder,create=False),verify(folder/run["archive"],run["sha256"]),
                                 run,original,screen)
        pictures = _plot_runs(folder,grid,original,{run["arm"]:run | result},"plots")
        result["plots_sha256"] = {name:file_sha256(folder/name) for name in pictures}
        _atomic(folder/"offline_scores.json",result)
    else:
        raise ValueError("unrecognized cold study offline action")


def carried_admission(path, cfg, plan_hash, previous_charges, source):
    pair_hash = PAIR.with_suffix(".sha256").read_text().split()[0]
    pair = _json(verify(PAIR,pair_hash))
    prior = _json(verify(path,pair["previous_admission_sha256"]))
    index = _json(verify(path.parent.parent/"artifact_hashes.json",pair["previous_artifact_index_sha256"]))
    for name,digest in index.items():
        verify(path.parent.parent/name,digest)
    if (pair["schema"] != 1 or pair["previous_protocol_sha256"] != plan_hash
            or prior["plan_sha256"] != plan_hash or pair["pair_order"] != cfg["pair_order"][0]
            or list(pair["timeout_s"]) != pair["pair_order"]
            or prior["status"] != "resources_blocked" or prior["gate"]["time_passed"]
            or prior["ledger"]["allocation_s"] != cfg["aggregate_s"]
            or abs(prior["ledger"]["prior_charged_s"]-previous_charges)>1e-9
            or [(a["kind"],a["arm"],a["status"]) for a in prior["attempts"]]
                != [("profile",arm,"completed") for arm in pair["pair_order"]]
            or [p["arm"] for p in prior["parity"] if p["passed"]] != pair["pair_order"]
            or any(prior["gate"]["arms"][arm]["timeout_s"] != cap
                   for arm,cap in pair["timeout_s"].items())):
        raise ValueError("extension does not match the verified admission and charge records")
    old = prior["source"]
    changed = set(subprocess.check_output(
        ["git","diff","--name-only",old["code_revision"],source["code_revision"]],cwd=ROOT,
        text=True).splitlines())
    if not changed <= {"src/physgraph/experiments/flow_m3_cold_study.py", "scripts/run_flow_m3_cold_stream.py",
                       "docs/validation/29_flow_n1_m3_cold_stream_admission.md",
                       str(PAIR.relative_to(ROOT)), str(PAIR.with_suffix(".sha256").relative_to(ROOT))}:
        raise ValueError("bounded worker or scoring source changed since parity")
    charges = sum(a["charged_s"] for a in prior["attempts"])
    if abs(previous_charges+charges-prior["ledger"]["total_charged_s"])>1e-9:
        raise ValueError("continued admission did not retain all charges")
    return pair | {"protocol_sha256":pair_hash}, prior, charges


def run_study(*, sealed, gate, archive, level8_archive, level8_study, profiles, stopped, output, admission=None):
    cfg, physical = _configuration(CONFIG,16)
    plan = _json(PLAN)
    plan_hash = PLAN.with_suffix(".sha256").read_text().split()[0]
    verify(PLAN,plan_hash)
    if (plan["schema"] != 1 or plan["scope"] != "level16_bounded_cold_pair"
            or plan["physical_protocol_sha256"] != physical
            or plan["pair_order"] != cfg["pair_order"][0]):
        raise ValueError("continuation protocol and frozen contract differ")
    code = ('import json; from physgraph.io.manifest import environment_manifest; '
            'print(json.dumps(environment_manifest()))')
    verified_source = json.loads(subprocess.check_output(
        [sys.executable,"-c",code],cwd=sealed,env=os.environ | {"PYTHONPATH":str(sealed/"src")},
        text=True))
    if (verified_source["git_dirty"] is not False or verified_source["code_revision"] != plan["sealed_revision"]
            or verified_source["source_sha256"] != plan["sealed_source_sha256"]):
        raise ValueError(f"sealed source mismatch; expected {plan['sealed_source_sha256']}, "
                         f"observed {verified_source['source_sha256']}")
    verify(archive,cfg["archive_sha256"])
    gate_record = _json(verify(gate,plan["level8_gate_sha256"]))
    if not gate_record["gate"]["passed"] or gate_record["source_sha256"] != verified_source["source_sha256"]:
        raise ValueError("sealed level-8 advancement evidence is invalid")
    previous = _json(verify(profiles,plan["diagnostic_profiles_sha256"]))
    prior = [_json(verify(path,expected)) for path,expected in
             zip(stopped,plan["stopped_manifests_sha256"],strict=True)]
    all_prior = [a for manifest in [*prior,previous] for a in manifest["attempts"]]
    previous_charges = sum(a["charged_s"] for a in all_prior)
    if (previous["status"] != "diagnostic_complete" or previous["protocol_sha256"] != physical
            or abs(previous_charges-previous["total_charged_s"])>1e-9):
        raise ValueError("prior diagnostic budget or profile identity differs")
    source = environment_manifest()
    if source["git_dirty"] is not False:
        raise ValueError("commit the bounded-memory revision before replay")
    runtime = _runtime()
    old_request = _json(profiles.parent/previous["attempts"][0]["dir"]/"request.json")
    for key in ("cpu_model","cpu_affinity","dolfinx","petsc","numpy","thread_env","jit_cache_policy"):
        if runtime[key] != old_request["runtime"][key]:
            raise ValueError(f"profile/runtime mismatch for {key}; collect matched profiles first")
    allocation = cfg["aggregate_s"]
    pair = prior_admission = None
    if admission is not None:
        pair,prior_admission,new_charges = carried_admission(admission,cfg,plan_hash,previous_charges,source)
        if runtime != prior_admission["runtime"]:
            raise ValueError("worker environment differs from carried admission")
        all_prior += prior_admission["attempts"]
        previous_charges += new_charges
        allocation += pair["additional_measured_s"]
    reserve = cfg["memory_reserve_mib"]*MIB
    output.mkdir(parents=True,exist_ok=True)
    with (_exclusive(Path("/tmp/physgraph-n1-m3-cpu.lock")) as lease,
          _exclusive(output/"writer.lock")):
        manifest = output/"manifest.json"
        if manifest.exists():
            raise ValueError("existing evidence retained; replay requires a fresh output path")
        state = dict(status="preflight",source=source,source_sha256=source["source_sha256"],
                     sealed_source_sha256=verified_source["source_sha256"],plan_sha256=plan_hash,
                     runtime=runtime,cpu_affinity=runtime["cpu_affinity"],attempts=[],
                     prior=[{k:a[k] for k in ("key","status","charged_s")} for a in all_prior],
                     identities=dict(reference_sha256=cfg["archive_sha256"],protocol_sha256=physical,
                                     screen_sha256=cfg["frozen_screen_sha256"],gate_sha256=plan["level8_gate_sha256"],
                                     profiles_sha256=plan["diagnostic_profiles_sha256"]))

        if pair:
            state["pair_extension"] = pair

        def save():
            state["ledger"] = ledger(previous_charges,state["attempts"],allocation)
            _atomic(manifest,state)

        def launch(arm, kind, last, cap, minimum_memory=0):
            available = memory_sample(os.getpid())
            ceiling = effective_ceiling(available,reserve)
            key = f"{kind}_{arm}"
            if cap>state["ledger"]["remaining_s"] or ceiling<minimum_memory or ceiling<=0:
                state.update(status="resources_blocked",blocked=dict(key=key,timeout_s=cap,
                             ceiling_bytes=ceiling,minimum_memory_bytes=minimum_memory))
                save()
                return False
            state["planned"] = dict(key=key,timeout_s=cap,cutoff_bytes=ceiling,before=available)
            save()
            job = dict(kind=kind,arm=arm,start=0,last=last,level=16,config=str(CONFIG),
                       protocol_sha256=physical,bounded_frames=True,mesh_sha256=state["reference"]["mesh_sha256"])
            entry = dict(key=key,kind=kind,arm=arm,start=0,last=last,cap_s=cap)
            ok = _worker(state,entry,output/key,job,save,ceiling,lease,observer(output/"memory.jsonl",key))
            if not ok:
                state["status"] = entry["status"]
                save()
            return ok

        save()
        try:
            if prior_admission is None:
                offline("preflight",output,reserve,folder=output,archive=archive)
                state["reference"] = _json(output/"reference_preflight.json")
                offline("saved",output,reserve,folder=output,archive=level8_archive,gate=gate,level8_study=level8_study)
                offline("stress_write",output,reserve,folder=output,archive=archive)
                offline("stress_score",output,reserve,folder=output,archive=archive)
                state["parity"] = []
                for arm in plan["pair_order"]:
                    minimum = max(a["peak_process_rss_bytes"] for a in previous["attempts"] if a["arm"]==arm)
                    if not launch(arm,"profile",24,plan["rest_check_cap_s"],ceil(cfg["resource_margin"]*minimum)):
                        return state
                    state["parity"].append(startup_parity(state["attempts"][-1],profiles,output))
                    save()
                startup, stress = state["attempts"], _json(output/"stress_write.json")
            else:
                state.update(reference=prior_admission["reference"],parity=prior_admission["parity"])
                startup, stress = prior_admission["attempts"], _json(admission.parent/"stress_write.json")
            available = memory_sample(os.getpid())
            ceiling = effective_ceiling(available,reserve)
            state["gate"] = forecast(previous["attempts"],startup,stress,plan["phase_steps"],
                                     cfg["resource_margin"],state["ledger"]["remaining_s"],ceiling)
            state.update(gate_memory_sample=available,status="admitted" if state["gate"]["passed"] else "resources_blocked")
            save()
            if not state["gate"]["passed"]:
                return state
            if pair:
                # A durable claim prevents repeating this one authorized pair in a new output path.
                with (ROOT/"outputs"/f"flow_m3_pair_{pair['protocol_sha256']}.claim").open("x") as claim:
                    claim.write(str(manifest)+"\n")
            for arm in plan["pair_order"]:
                envelope = state["gate"]["arms"][arm]
                if not launch(arm,"cold",1232,envelope["timeout_s"],envelope["conservative_worker_rss_bytes"]):
                    return state
                offline("score",output,reserve,folder=output/f"cold_{arm}",archive=archive)
                item = state["attempts"][-1]
                path = output/f"cold_{arm}"/"offline_scores.json"
                item.update(accuracy_passed=_json(path)["accuracy_passed"],offline_scores_sha256=file_sha256(path))
                save()
            cold = {a["arm"]:a for a in state["attempts"] if a["kind"]=="cold"}
            state["pair"] = dict(ratio=cold["Nstar"]["request_s"]/cold["N1"]["request_s"],
                                 accuracy={arm:a["accuracy_passed"] for arm,a in cold.items()})
            state["status"] = "pair_complete"
            save()
            return state
        except BaseException as error:
            state.update(status="interrupted_or_verification_failed",failure=str(error))
            save()
            raise
