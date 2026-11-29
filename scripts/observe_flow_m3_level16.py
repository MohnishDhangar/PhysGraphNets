"""External Linux memory observer and continuation budget guard for sealed M3."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter, sleep

REVISION = "fbbf1d46f1e4c4304a107aed283ac4b06fde5b94"
SOURCE = "40c2cb6c4321df0bf3d6261a97a4572800d2a6218d3fbd29442f7b7d3ae6cd24"
GATE = "7845b1cdad3f1177d23a6ab8cc8151c7dd1ea6f05fa8060887c7cbe0844eb6fe"
PROTOCOL = "7b91b2fca2340f5bbef64e974406469497680d112641b158de8aa198d4ee2802"
SCREEN = "ef849b7273843c287fd5f84a06f26b6017e42bead2707e000952bee271b43725"
ARCHIVE = "18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2"
HISTORICAL_STOP = "2d95ba747c882f1c0ee4dbbb5c7e7f8596893cbe9492b25ded7f394db00ddd1d"
PHASE_STEPS = (312, 400, 250, 270)
PLAN_PROFILES = [(i, arm) for i in (0, 600, 800, 1100) for arm in ("N1", "Nstar")]
PAIR_ORDER = ("N1", "Nstar")
TOTAL = 1800.0
RESERVE = 512 * 1024**2
INTERVAL = .1


class BudgetRefusal(RuntimeError):
    pass


def read(path):
    try:
        return path.read_text()
    except OSError:
        return None


def load(path):
    text = read(path)
    return None if text is None else json.loads(text)


def publish(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path}: expected {expected}, got {actual}")


def utc():
    return datetime.now(timezone.utc).isoformat()


def kib_fields(path, keys):
    text = read(path)
    if text is None:
        return {}
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            fields[key] = int(value.split()[0])*1024
    return fields


def host():
    return kib_fields(Path("/proc/meminfo"), ("MemAvailable", "MemTotal", "SwapFree", "SwapTotal"))


def proc_status(pid):
    if pid is None:
        return {}
    return kib_fields(Path(f"/proc/{pid}/status"), ("VmRSS", "VmHWM", "VmSwap", "VmSize"))


def cgroups(pid):
    text = read(Path(f"/proc/{pid}/cgroup")) or ""
    unified = next((line[3:] for line in text.splitlines() if line.startswith("0::")), None)
    if unified is None:
        return {}
    paths = (Path(unified), *Path(unified).parents)
    return {str(p):Path("/sys/fs/cgroup")/p.relative_to("/") for p in paths}


def cgroup_sample(paths):
    result = {}
    for name,path in paths.items():
        readings = {}
        for field in ("memory.max", "memory.current", "memory.peak", "memory.events"):
            text = read(path/field)
            readings[field] = (None if text is None else
                {key:int(value) for key,value in (line.split() for line in text.splitlines())}
                if field=="memory.events" else "max" if text.strip()=="max" else int(text))
        result[name] = readings
    return result


def memory_headroom(memory, groups):
    available = memory.get("MemAvailable")
    if available is None:
        raise BudgetRefusal("MemAvailable unavailable")
    limits = [max(0, row["memory.max"]-row["memory.current"]) for row in groups.values()
              if isinstance(row["memory.max"],int) and isinstance(row["memory.current"],int)]
    if any(isinstance(row["memory.max"],int) and row["memory.current"] is None for row in groups.values()):
        raise BudgetRefusal("finite cgroup cap lacks a current usage reading")
    return min([available,*limits])


def ledger(old, attempts):
    historical = [{"key":a["key"],"charge_s":a["charged_s"],"status":a["status"]}
                  for a in old["attempts"]]
    continuation = [{"key":a["key"],"charge_s":a.get("charged_s",a["cap_s"]),"status":a["status"]}
                    for a in attempts]
    consumed = sum(row["charge_s"] for row in historical+continuation)
    return dict(allocation_s=TOTAL, prior=historical, continuation=continuation,
                consumed_s=consumed, remaining_s=TOTAL-consumed,
                preflight_charge_s=0, charging="sealed controller measured time or its failed-attempt charge")


def previous_attempts(context):
    old = Path(context["old"])
    records = list(load(old)["attempts"])
    seen = {(a["key"],a["started_utc"]) for a in records}
    sources = {HISTORICAL_STOP}
    for expected, file in context.get("prior",[]):
        path = Path(file)
        verify(path,expected)
        if expected in sources or path == Path(context["study"])/"manifest.json":
            raise ValueError("duplicate or active prior study")
        sources.add(expected)
        prior = load(path)
        if (prior.get("level")!=16 or prior.get("source_sha256")!=SOURCE
                or prior.get("level8_manifest_sha256")!=GATE or prior.get("protocol_sha256")!=PROTOCOL
                or prior.get("reference",{}).get("archive_sha256")!=ARCHIVE):
            raise ValueError("prior study differs from the sealed comparison")
        for attempt in prior["attempts"]:
            identity = attempt["key"],attempt["started_utc"]
            if (identity in seen or attempt["kind"]!="profile"
                    or attempt["status"]=="running" or "charged_s" not in attempt):
                raise ValueError("duplicate, active or non-profile prior attempt")
            seen.add(identity)
            records.append(attempt)
    return {"attempts":records}


def validate_binding(root, gate, old, state):
    actual = subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    if actual != REVISION or subprocess.check_output(["git","status","--porcelain"],cwd=root):
        raise ValueError(f"the scientific worktree must be clean at {REVISION}, got {actual}")
    verify(gate,GATE)
    verify(old,HISTORICAL_STOP)
    cfg = root/"configs/experiments"
    verify(cfg/"flow_n1_m3_level16.json",PROTOCOL)
    verify(cfg/"flow_model_screen.json",SCREEN)
    if (state.get("source_sha256")!=SOURCE or state.get("level8_manifest_sha256")!=GATE
            or state.get("protocol_sha256")!=PROTOCOL or state.get("reference",{}).get("archive_sha256")!=ARCHIVE):
        raise ValueError("sealed source, gate, protocol or preflight reference binding failed")
    if not load(gate)["gate"]["passed"]:
        raise ValueError("sealed level-8 advancement failed")
    return cfg/"flow_n1_m3_level16.json"


def next_profile(attempts):
    observed = [(a["start"],a["arm"]) for a in attempts
                if a["kind"]=="profile" and a["status"]=="completed"]
    if any(a["status"]!="completed" for a in attempts) or observed != PLAN_PROFILES[:len(observed)]:
        raise BudgetRefusal("profile order or previous attempt forbids another launch")
    if len(observed) == len(PLAN_PROFILES):
        raise BudgetRefusal("all eight profiles are complete")
    return PLAN_PROFILES[len(observed)]


def guard_worker(entry, cutoff, budget, identity, admission, effective, groups):
    if (entry["kind"], entry["arm"], entry["start"], entry["last"]) != identity:
        raise BudgetRefusal("controller attempted a worker outside the approved schedule")
    if not 0 < entry["cap_s"] <= budget["remaining_s"]:
        raise BudgetRefusal("worker cap exceeds the aggregate remainder")
    if cutoff is None or min(cutoff,effective) <= 0:
        raise BudgetRefusal("no worker memory headroom above the reserve")
    if any(isinstance(row["memory.max"],int)
           and row["memory.max"]-row["memory.current"]-RESERVE < cutoff
           for row in groups.values()):
        raise BudgetRefusal("finite cgroup headroom is below the controller RSS cutoff")
    if admission is not None:
        arm = admission["forecast"]["arms"][entry["arm"]]
        if arm["timeout_s"] != entry["cap_s"] or arm["conservative_rss_bytes"] > min(cutoff,effective):
            raise BudgetRefusal("cold-worker timeout or current memory disagrees with the admitted envelope")
        if not admission["admitted"]:
            raise BudgetRefusal("cold pair lacks admission")


def bootstrap(invocation):
    """Read exact launch locals using a CPython controller-only call hook."""
    context = load(invocation/"context.json")
    root = Path(context["root"])
    study = Path(context["study"])
    gate, old = (Path(context[k]) for k in ("gate","old"))
    state = load(study/"manifest.json")
    cfg = validate_binding(root,gate,old,state)
    budget = ledger(previous_attempts(context),state["attempts"])
    sys.path.insert(0,str(root/"src"))
    from physgraph.io.manifest import environment_manifest
    if environment_manifest()["source_sha256"] != SOURCE:
        raise ValueError("measured source digest mismatch")
    from physgraph.experiments import flow_n1_m3 as sealed
    worker_code = sealed._worker.__code__
    if Path(worker_code.co_filename).resolve() != root/"src/physgraph/experiments/flow_n1_m3.py":
        raise ValueError("controller is outside the verified worktree")
    if context["action"] == "forecast":
        mem, groups = host(), cgroup_sample(cgroups(os.getpid()))
        estimate = sealed.resource_gate(state["attempts"],state["config"],memory_headroom(mem,groups),
                                        budget["remaining_s"],load(gate)["historical_profile_calibration"])
        if tuple(estimate["phase_steps"]) != PHASE_STEPS:
            raise BudgetRefusal("resource weights disagree with the declared phase bands")
        tests = dict(exact_eight=[(a["start"],a["arm"]) for a in state["attempts"]]==PLAN_PROFILES,
                     time_fit=estimate["fixed_pair_timeouts_s"]<=budget["remaining_s"],
                     memory_fit=all(a["conservative_rss_bytes"]<=estimate["memory_ceiling_bytes"]
                                    for a in estimate["arms"].values()))
        publish(invocation/"admission.json",dict(source_sha256=SOURCE,protocol_sha256=PROTOCOL,
            study=str(study), profile_hashes=[a["result_sha256"] for a in state["attempts"]],
            ledger=budget, host=mem,cgroups=groups, forecast=estimate,
            phase_steps=list(PHASE_STEPS), phase_weights=[n/1232 for n in PHASE_STEPS],
            tests=tests,admitted=all(tests.values())))
        return 0

    if context["action"] == "profile":
        start,arm = next_profile(state["attempts"])
        identity,admission = ("profile",arm,start,start+24),None
    else:
        admission = load(Path(context["admission"]))
        profiles = [a for a in state["attempts"] if a["kind"]=="profile"]
        cold = [a for a in state["attempts"] if a["kind"]=="cold"]
        if (not admission["admitted"] or len(profiles)!=8 or len(cold)>=2
                or any(a["status"] not in ("completed","accuracy_failure") for a in cold)
                or not all(a["status"]=="completed" for a in profiles)
                or admission["ledger"]["prior"]!=budget["prior"]
                or [a["result_sha256"] for a in profiles]!=admission["profile_hashes"]
                or admission["study"]!=str(study) or admission["source_sha256"]!=SOURCE
                or admission["protocol_sha256"]!=PROTOCOL):
            raise BudgetRefusal("cold admission or earlier evidence is invalid")
        armed = PAIR_ORDER[len(cold):]
        if sum(admission["forecast"]["arms"][a]["timeout_s"] for a in armed)>budget["remaining_s"]:
            raise BudgetRefusal("remaining fixed cold timeouts exceed the budget")
        identity = ("cold",armed[0],0,1232)

    def observe_launch(frame, event, _arg):
        if event!="call" or frame.f_code is not worker_code:
            return
        sys.setprofile(None)
        entry,cutoff = (frame.f_locals[k] for k in ("entry","ceiling"))
        memory,groups = host(),cgroup_sample(cgroups(os.getpid()))
        effective = max(0,memory_headroom(memory,groups)-RESERVE)
        plan = dict(utc=utc(), controller_pid=os.getpid(), controller=proc_status(os.getpid()),
                    host=memory,cgroups=groups,application_rss_ceiling_bytes=cutoff,
                    effective_observed_ceiling_bytes=min(effective,cutoff or 0),
                    worker=entry, ledger=budget)
        try:
            guard_worker(entry,cutoff,budget,identity,admission,effective,groups)
        except BudgetRefusal as error:
            plan["refusal"] = str(error)
            publish(invocation/"launch.json",plan)
            raise
        publish(invocation/"launch.json",plan)

    cli = root/"scripts/run_flow_n1_m3.py"
    sys.argv = [str(cli),"run","--level","16","--config",str(cfg),"--archive",context["archive"],
                "--level8",str(gate),"--output",str(study),"--max-requests","1"]
    sys.setprofile(observe_launch)
    try:
        runpy.run_path(str(cli),run_name="__main__")
    finally:
        sys.setprofile(None)
    return 0


def observed_phase(folder, pid):
    stamp = load(folder/"timing.json") if folder else None
    if stamp is None:
        return "process_bootstrap_and_reference_loading"
    if stamp["phase"]=="offline":
        return "offline_scoring_and_final_record"
    try:
        fds = list(Path(f"/proc/{pid}/fd").iterdir())
    except OSError:
        fds = []
    for fd in fds:
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if str(folder) in target and "fields" in target:
            return "measured_artifact_serialization_fd_observed"
    return "measured_solver_and_interleaved_outputs"


def worker_pid(controller):
    text = read(Path(f"/proc/{controller}/task/{controller}/children")) or ""
    for token in text.split():
        command = read(Path(f"/proc/{token}/cmdline")) or ""
        args = command.split("\0")
        if len(args)>3 and args[2]=="worker" and args[3].endswith("/job.json"):
            return int(token),Path(args[3]).parent
    return None,None


def classify(result, error, oom_delta):
    if result is None:
        return "no_worker_attempt"
    if result["status"]=="memory_cap":
        return "application_rss_cutoff"
    if oom_delta and result.get("process_rc")==-9:
        return "cgroup_oom_correlated_shared_scope"
    text = str(error or result.get("failure")).lower()
    if any(word in text for word in ("memoryerror","cannot allocate memory","out of memory","allocation failed")):
        return "reported_allocation_failure"
    if result.get("process_rc")==-9 and result["status"]=="infrastructure_interruption":
        return "unresolved_sigkill"
    return result["status"]


def watch(process, invocation, study):
    groups = cgroups(process.pid)
    before = cgroup_sample(groups)
    initial = load(study/"manifest.json")
    previous = len(initial["attempts"])
    maxima, peaks = {}, {}
    host_min, controller_max = None, None
    first_pid,folder,last_worker,high = None,None,None,None
    with (invocation/"samples.jsonl").open("w",buffering=1) as samples:
        while True:
            pid,new_folder = worker_pid(process.pid)
            first_pid,folder = pid or first_pid,new_folder or folder
            worker = proc_status(first_pid)
            phase = observed_phase(folder,first_pid) if first_pid else "controller_startup"
            mem,controller,cg = host(),proc_status(process.pid),cgroup_sample(groups)
            if "MemAvailable" in mem:
                host_min = min(host_min if host_min is not None else mem["MemAvailable"],mem["MemAvailable"])
            if "VmRSS" in controller:
                controller_max = max(controller_max or 0,controller["VmRSS"])
            if "VmRSS" in worker:
                maxima[phase]=max(maxima.get(phase,0),worker["VmRSS"])
                high=max(high or 0,worker.get("VmHWM",worker["VmRSS"]))
                last_worker=dict(phase=phase,**worker)
            for name, row in cg.items():
                if row["memory.current"] is not None:
                    peaks[name]=max(peaks.get(name,0),row["memory.current"])
            record=dict(utc=utc(),monotonic_s=perf_counter(), phase=phase, controller_pid=process.pid,
                        worker_pid=first_pid,host=mem,controller=controller,worker=worker,cgroups=cg)
            samples.write(json.dumps(record)+"\n")
            if process.poll() is not None:
                break
            sleep(INTERVAL)
    after = cgroup_sample(groups)
    event_deltas = {name:{metric:value-before[name]["memory.events"].get(metric,0)
                          for metric,value in row["memory.events"].items()}
                    for name,row in after.items() if row["memory.events"] is not None
                    and before[name]["memory.events"] is not None}
    delta = max((row.get("oom_kill",0) for row in event_deltas.values()),default=0)
    end = load(study/"manifest.json")
    attempts=end["attempts"][previous:]
    if len(attempts)>1:
        raise RuntimeError("more than one measured request was launched")
    result=attempts[-1] if attempts else None
    error = load(study/result["dir"]/"error.json") if result else None
    setup_rss = None
    if result and "stages" in result:
        timer = load(study/result["dir"]/"timing.json")
        begin = timer["monotonic_s"]-result["request_s"]
        setup_end = begin+result["stages"]["setup_s"]
        with (invocation/"samples.jsonl").open() as stream:
            samples = (json.loads(line) for line in stream)
            setup_rss = max((r["worker"]["VmRSS"] for r in samples
                             if begin<=r["monotonic_s"]<setup_end and "VmRSS" in r["worker"]),default=None)
    launch = load(invocation/"launch.json")
    if result and launch is None:
        raise RuntimeError("sealed controller attempt escaped observation")
    publish(invocation/"observation.json",dict(controller_rc=process.returncode, worker_pid=first_pid,
        result=result,classification=classify(result,error,delta),worker_high_water_observed_bytes=high,
        worker_sampled_phase_rss_peak_bytes=maxima,last_worker=last_worker,
        setup_sampled_rss_peak_bytes=setup_rss,
        host_min_available_bytes=host_min,controller_sampled_rss_peak_bytes=controller_max,
        cgroup_before=before,cgroup_after=after,cgroup_sampled_current_peak_bytes=peaks,
        cgroup_event_deltas=event_deltas,
        ledger=ledger(previous_attempts(load(invocation/"context.json")),end["attempts"])))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("profile","forecast","cold","bootstrap"))
    parser.add_argument("--run",type=Path,required=True)
    for key in ("root","study","gate","old","archive","admission"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--prior",action="append",nargs=2,default=[],metavar=("SHA256","MANIFEST"))
    args=parser.parse_args()
    if args.action=="bootstrap":
        try:
            return bootstrap(args.run)
        except BudgetRefusal as error:
            publish(args.run/"refusal.json",dict(reason=str(error)))
            return 3
    context={k:str(getattr(args,k).resolve()) for k in ("root","study","gate","old","archive","admission")
             if getattr(args,k) is not None}
    if args.prior:
        context["prior"] = [[expected,str(Path(file).resolve())] for expected,file in args.prior]
    if not {"root","study","gate","old","archive"}<=context.keys():
        parser.error("--root, --study, --gate, --old and --archive are required")
    if args.action=="cold" and "admission" not in context:
        parser.error("--admission is required for cold runs")
    args.run.mkdir(parents=True,exist_ok=True)
    invocation=Path(mkdtemp(prefix=f"{args.action}.",dir=args.run.resolve()))
    publish(invocation/"context.json",context | {"action":args.action,"observer_sha256":digest(Path(__file__))})
    print(invocation,flush=True)
    env=os.environ | dict(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                          UCX_TLS="self",MPLBACKEND="Agg",PYTHONPATH=str(Path(context["root"])/"src"))
    with (invocation/"controller.log").open("w") as log:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"bootstrap",
                                "--run",str(invocation)],cwd=context["root"],env=env,
                               stdout=log,stderr=subprocess.STDOUT)
        if args.action=="forecast":
            child.wait()
        else:
            try:
                watch(child,invocation,Path(context["study"]))
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
                raise
    return child.returncode


if __name__=="__main__":
    raise SystemExit(main())
