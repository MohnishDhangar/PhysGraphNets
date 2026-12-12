"""Sequential, resumable CPU requests for DFG N1 timing and mesh transfer."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from math import ceil
import os
from pathlib import Path
import resource
from statistics import mean, median
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter, sleep

import numpy as np

from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_m3_reference import (
    FROZEN, HISTORICAL, ROOT, SCREEN, reference_for, rescore, schedule, verify_reference,
)
from physgraph.experiments.flow_nonlinear_wake import _plot_runs, _request, _sustained_errors
from physgraph.experiments.flow_reference import _verified
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
CACHE = Path("/tmp/physgraph-split-fenicsx-cache")
CLI = ROOT / "scripts/run_flow_n1_m3.py"
MIB = 1024**2
EXPECTED_ORDERS = {8: [["Nstar", "N1"], ["N1", "Nstar"], ["Nstar", "N1"]],
                   16: [["N1", "Nstar"]]}


def _atomic(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def _json(path):
    return json.loads(path.read_text())


def _configuration(path, level):
    digest = file_sha256(path)
    cfg = _json(path)
    if (path.with_suffix(".sha256").read_text().split() != [digest, path.name]
            or cfg["schema"] != 1 or cfg["level"] != level
            or cfg["pair_order"] != EXPECTED_ORDERS[level]
            or cfg["frozen_screen_sha256"] != SCREEN or cfg["frozen_solver_protocol_sha256"] != FROZEN
            or not 0 < cfg["aggregate_s"] <= 1800
            or (level == 8 and cfg["request_s"] != {"N1": 300, "Nstar": 420})):
        raise ValueError("M3 protocol checksum, order or allocation mismatch")
    return cfg, digest


def _runtime():
    from mpi4py import MPI

    result = _runtime_identity()
    result["ranks"] = MPI.COMM_WORLD.Get_size()
    if result["ranks"] != 1 or any(result["thread_env"][k] != "1" for k in THREADS):
        raise ValueError("M3 worker requires one rank and one thread per numerical library")
    result["jit_cache"] = str(CACHE)
    result["jit_cache_policy"] = "shared pre-warmed compilation cache"
    return result


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _validate_steps(run, job, dt):
    steps = run["per_step"]
    if run["solved_steps"] != job["last"]-job["start"] or len(steps) != run["solved_steps"]:
        raise ValueError("incomplete native time history")
    for i,s in enumerate(steps, job["start"]+1):
        if s["step"] != i or s["status"] != "accepted" or s["time"] != i*dt or s["pressure_time"] != i*dt:
            raise ValueError("native pressure/velocity timestamp or step status mismatch")
        if job["arm"] == "N1":
            if sum(r["status"] == "accepted" for r in s["line_search"]) != 1 or s["nonlinear_tolerance"] is not None:
                raise ValueError("N1 no longer uses exactly one accepted correction")
        elif s["nonlinear_residual"] > s["nonlinear_tolerance"]:
            raise ValueError("Nstar stopping rule disagreement")


def run_worker(job_path):
    job = _json(job_path)
    folder = job_path.parent
    try:
        cfg, digest = _configuration(Path(job["config"]), job["level"])
        if digest != job["protocol_sha256"]:
            raise ValueError("worker protocol changed")
        source = environment_manifest()
        if source["git_dirty"] is not False or source["source_sha256"] != job["source_sha256"]:
            raise ValueError("worker source changed")
        runtime = _runtime()
        if runtime["cpu_affinity"] != job["cpu_affinity"]:
            raise ValueError("worker CPU affinity changed")
        if job["arm"] not in ("N1", "Nstar") or not 0 <= job["start"] < job["last"] <= 1232:
            raise ValueError("invalid worker arm or time interval")
        if job.get("bounded_frames"):
            from physgraph.experiments.flow_m3_cold import integrate

            def mark(phase, at, measured_s=None):
                _atomic(folder/"timing.json", dict(phase=phase,monotonic_s=at,measured_s=measured_s))

            run = integrate(job,folder,mark)
            if run["status"] == "completed":
                _validate_steps(run,job,.005)
            run.update(runtime=runtime,revision=source["code_revision"],source_sha256=source["source_sha256"],
                       started_utc=job["started_utc"],finished_utc=_utc())
            _atomic(folder/"request.json",run)
            return 0
        archive = Path(job["archive"])
        profile_interval = None
        if job.get("profile_reference_only"):
            starts = [round(t/.005) for t in cfg.get("profile_start_s",())]
            if (job["kind"]!="profile" or job["level"]!=16 or job["start"] not in starts
                    or job["last"]-job["start"]!=cfg["profile_steps"]):
                raise ValueError("scoped reference is only available for protocol level-16 profiles")
            profile_interval = job["start"],job["last"]
        reference, screen, original = reference_for(cfg, archive,profile_interval=profile_interval)
        if profile_interval is not None:
            reference_memory = dict(velocity_frames=len(reference.u),pressure_frames=len(reference.p),
                                    field_bytes=sum(a.nbytes for a in (*reference.u.values(),*reference.p.values())),
                                    pre_request_process_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                    torch_loaded="torch" in sys.modules)
            _atomic(folder/"reference_memory.json",reference_memory)

        def memory(event, step=None):
            fields = {}
            for line in Path("/proc/self/status").read_text().splitlines():
                name, _, value = line.partition(":")
                if name in ("VmRSS","VmHWM"):
                    fields[name] = int(value.split()[0])*1024
            with (folder/"memory_events.jsonl").open("a") as log:
                log.write(json.dumps(dict(event=event,step=step,monotonic_s=perf_counter(),**fields))+"\n")
        emitted, locked = schedule(reference, screen)
        if job["kind"] in ("smoke", "profile"):
            ids = list(range(job["start"]+1, job["last"]+1))
            if job["kind"] == "smoke":
                locked = [i for i in locked if i in ids]
                ids = locked
            else:
                locked = []
        else:
            if (job["start"], job["last"]) != (0, 1232):
                raise ValueError("a qualification must start at rest and finish at 6.16 s")
            ids = emitted

        def timing(phase, at, measured_s=None):
            _atomic(folder/"timing.json", dict(phase=phase, monotonic_s=at, measured_s=measured_s))

        run = _request(reference,job["arm"],job["start"],job["last"],ids,locked,screen,
                       folder/"fields.npz",max_seconds=job["cap_s"],defer_scoring=True,timing_event=timing,
                       output_observer=None if profile_interval is None else reference.lift,
                       memory_event=None if profile_interval is None else memory)
        if run["status"] == "completed":
            _validate_steps(run, job, reference.dt)
            if job["kind"] == "cold":
                scoring = perf_counter()
                scores = rescore(reference, screen, _verified(folder/run["archive"],run["sha256"]), run["scores"])
                run["accuracy_passed"] = all(r["accuracy_passed"] for r in scores)
                run["independent_scores"] = scores
                run["first_sustained_exceedance_at_s"] = _sustained_errors(
                    run["rows"],run["errors"],screen,original["sustained_samples"])
                run["stages"]["independent_rescore_s"] = perf_counter()-scoring
        run["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        run["runtime"] = runtime
        if profile_interval is not None:
            run["scoped_reference"] = reference_memory
        run["revision"] = source["code_revision"]
        run["source_sha256"] = source["source_sha256"]
        run["started_utc"] = job["started_utc"]
        run["finished_utc"] = _utc()
        _atomic(folder/"request.json",run)
        return 0
    except Exception as error:
        _atomic(folder/"error.json",dict(error_type=type(error).__name__, reason=str(error)))
        raise


def _system_sample():
    samples = {}
    frequencies = []
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            frequencies.append(int(path.read_text()))
        except (OSError,ValueError):
            continue
    if frequencies:
        samples["frequency_khz_range"] = [min(frequencies),max(frequencies)]
    temps = {}
    for path in Path("/sys/class/hwmon").glob("hwmon*/temp*_input"):
        try:
            temps[str(path)] = int(path.read_text())/1000
        except (OSError, ValueError):
            continue
    samples["temperature_c"] = temps
    return samples


def _available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("Linux available memory could not be measured")


def _rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])*1024
    except (ProcessLookupError, FileNotFoundError):
        pass
    return 0


def _to_summary(result):
    if result["status"] == "failed":
        reason = result["failure"]["reason"]
        return "timeout" if "budget exhausted" in reason else "numerical_rejection"
    if result.get("accuracy_passed") is False:
        return "accuracy_failure"
    return "completed"


def _used(state):
    return sum(a.get("charged_s", a["cap_s"]) for a in state["attempts"] if a["kind"] != "smoke")


def _collect_attempt(state, entry, folder, process_rc, elapsed, stop=None):
    request = folder/"request.json"
    stamp = _json(folder/"timing.json") if (folder/"timing.json").is_file() else {}
    entry.update(finished_utc=_utc(), process_rc=process_rc, worker_process_s=elapsed)
    if request.is_file() and stop is None:
        result = _json(request)
        entry.update(status=_to_summary(result), charged_s=result["request_s"], request_s=result["request_s"],
                     peak_process_rss_bytes=result["peak_process_rss_bytes"],
                     stages=result["stages"], linear=result["linear"],
                     accuracy_passed=result.get("accuracy_passed"),
                     result_sha256=file_sha256(request), failure=result.get("failure"))
        if result["request_s"] > entry["cap_s"]:
            entry.update(status="timeout",failure="measured request exceeded its time cap")
    else:
        measured = stamp.get("measured_s")
        if measured is None and stamp.get("phase") == "measured":
            measured = max(0.,perf_counter()-stamp["monotonic_s"])
        charged = min(entry["cap_s"], elapsed if measured is None else measured)
        error_path = folder/"error.json"
        entry.update(status=stop or "infrastructure_interruption", charged_s=charged,
                     failure=_json(error_path) if error_path.is_file() else stop or "worker exited without a request manifest")
    entry["aggregate_charged_s"] = _used(state)


def _worker(state, entry, folder, job, save, ceiling=None, lease_fd=None, observe=None):
    entry.update(dir=folder.name,pid=None,status="running",system_before=_system_sample(),
                 started_utc=_utc(),memory_ceiling_bytes=ceiling)
    state["attempts"].append(entry)
    save()
    job.update(started_utc=entry["started_utc"],cpu_affinity=state["cpu_affinity"],
               source_sha256=state["source_sha256"],cap_s=entry["cap_s"])
    folder.mkdir()
    _atomic(folder/"job.json",job)
    env = os.environ | {name:"1" for name in THREADS}
    env.update(UCX_TLS="self",MPLBACKEND="Agg",PYTHONPATH=str(ROOT/"src"))
    start = perf_counter()
    stop = None
    with (folder/"worker.log").open("w") as log:
        process = subprocess.Popen([sys.executable,str(CLI),"worker",str(folder/"job.json")],
                                   cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   pass_fds=() if lease_fd is None else (lease_fd,))
        entry["pid"] = process.pid
        entry["worker_started_monotonic_s"] = start
        save()
        timer = folder/"timing.json"
        peak_sampled_rss = 0
        try:
            while process.poll() is None:
                stamp = _json(timer) if timer.is_file() else {}
                now = perf_counter()
                phase = stamp.get("phase")
                if observe is not None:
                    observe(process.pid,phase,ceiling)
                if ceiling is not None:
                    peak_sampled_rss = max(peak_sampled_rss,_rss(process.pid))
                    if peak_sampled_rss > ceiling:
                        stop = "memory_cap"
                if stop is None and phase == "measured" and now-stamp["monotonic_s"] >= entry["cap_s"]:
                    stop = "timeout"
                elif stop is None and phase != "measured" and now-stamp.get("monotonic_s",start) >= 180:
                    stop = "infrastructure_interruption"
                if stop is not None:
                    break
                sleep(.1)
        except BaseException:
            stop = "infrastructure_interruption"
            raise
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            _collect_attempt(state,entry,folder,process.returncode,perf_counter()-start,stop)
            entry["peak_sampled_worker_rss_bytes"] = peak_sampled_rss if ceiling is not None else None
            entry["system_after"] = _system_sample()
            save()
    print(f"{entry['key']} {entry['status']} {entry['charged_s']:.3f}s",flush=True)
    return entry["status"] == "completed"


def _pair_result(records, order, number):
    matched = {r["arm"]:r for r in records if r["status"] in ("completed","accuracy_failure")}
    result = dict(pair=number, order=order, matched=matched, complete=len(matched)==2)
    if result["complete"]:
        first, second = (matched[a]["request_s"] for a in ("N1","Nstar"))
        result.update(ratio=second/first, saved_s=second-first)
    return result


def _range(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def level8_gate(state, cfg):
    pairs = [_pair_result([a for a in state["attempts"] if a["kind"]=="cold" and a["pair"]==i],order,i)
             for i,order in enumerate(cfg["pair_order"],1)]
    result = dict(pairs=pairs,passed=False,complete=all(p["complete"] for p in pairs))
    if not result["complete"]:
        return result
    ratios = [p["ratio"] for p in pairs]
    times = {a:[p["matched"][a]["request_s"] for p in pairs] for a in ("N1","Nstar")}
    other_order_delta = abs(ratios[1]-mean((ratios[0],ratios[2])))/median(ratios)
    spreads = {arm:(max(t)-min(t))/median(t) for arm,t in times.items()}
    timing_unstable = max(other_order_delta,*spreads.values()) > cfg["timing_spread_limit"]
    accuracy = all(r["accuracy_passed"] for p in pairs for r in p["matched"].values())
    result.update(accuracy_passed=accuracy,faster_each_pair=min(ratios)>1,two_x_any=max(ratios)>=2,
                  two_x_every=min(ratios)>=2,ratios=_range(ratios),times_s={k:_range(v) for k,v in times.items()},
                  timing_unstable=timing_unstable,per_arm_spread_fraction=spreads,
                  order_ratio_delta_fraction=other_order_delta,
                  passed=accuracy and min(ratios)>1 and not timing_unstable)
    return result


def resource_gate(records,cfg,memory_available,remaining,history):
    """Profiles represent nearest phase, with a separate upper envelope."""
    starts = [round(t/.005) for t in cfg["profile_start_s"]]
    centers = [t+cfg["profile_steps"]/2 for t in starts]
    bounds = [0]+[round((a+b)/2) for a,b in zip(centers,centers[1:])]+[1232]
    weights = [b-a for a,b in zip(bounds,bounds[1:])]
    margin = cfg["resource_margin"]
    by_arm = {}
    for arm in ("N1","Nstar"):
        runs = sorted((r for r in records if r["arm"]==arm), key=lambda r:r["start"])
        if [r["start"] for r in runs] != starts or any(r["status"]!="completed" for r in runs):
            raise ValueError("resource gate needs every successful phase profile")
        stage = [r["stages"] for r in runs]
        rates = [s["advance_s"]/cfg["profile_steps"] for s in stage]
        frames = [(s["native_fields_s"]+s["projection_s"]+s["physical_output_checks_s"])/
                  cfg["profile_steps"] for s in stage]
        # 441 emitted frames include only sixteen full fields. An extra profile
        # serialization margin covers that payload without discounting wake latency.
        serial = [s["serialization_s"]*(1+16) for s in stage]
        central = sum(n*r for n,r in zip(weights,rates,strict=True))+441*median(frames)
        central += median(s["setup_s"] for s in stage)+median(serial)
        envelope = margin*(1232*max(rates)+441*max(frames)+max(s["setup_s"] for s in stage)+max(serial))
        # Deferred dense arrays retain 441 candidates instead of 24 profile candidates.
        nominal_frame = (runs[0]["mesh"]["velocity_dofs"]+runs[0]["mesh"]["pressure_dofs"])*8
        peak = max(r["peak_process_rss_bytes"] for r in runs)
        rss = ceil(margin*(peak+(441-cfg["profile_steps"])*nominal_frame))
        by_arm[arm] = dict(central_s=central,conservative_s=envelope,timeout_s=ceil(envelope),
                           observed_rss_bytes=peak,conservative_rss_bytes=rss,
                           phase_advance_s_per_step=rates,phase_emit_s_per_frame=frames,
                           historical_level8=history[arm])
    ceiling = max(0,memory_available-cfg["memory_reserve_mib"]*MIB)
    caps = sum(r["timeout_s"] for r in by_arm.values())
    return dict(arms=by_arm,phase_steps=weights,remaining_s=remaining,
                memory_available_bytes=memory_available,memory_ceiling_bytes=ceiling,
                fixed_pair_timeouts_s=caps,passed=caps<=remaining and
                max(r["conservative_rss_bytes"] for r in by_arm.values())<=ceiling)


@contextmanager
def _exclusive(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another M3 controller is active") from error
        yield file.fileno()


def _preflight(state, archive, cfg, historical, save):
    state["reference"] = verify_reference(cfg, archive)
    if cfg["level"] == 8:
        old = _json(_verified(historical,HISTORICAL))
        reference, screen, _ = reference_for(cfg,archive)
        rows = old["metrics"]["from_rest"]
        state["historical_rescore"] = {
            arm:rescore(reference,screen,_verified(historical.parent/row["archive"],row["sha256"]),row["scores"])
            for arm,row in rows.items()
        }
        if not all(s["accuracy_passed"] for scores in state["historical_rescore"].values() for s in scores):
            raise ValueError("historical locked rescoring failed")
        state["historical_profile_calibration"] = {}
        for arm,row in rows.items():
            prediction = median(p["projection"]["estimated_1232_step_request_s"]
                                for p in old["metrics"]["profiles"][arm])
            state["historical_profile_calibration"][arm] = dict(
                estimated_s=prediction,measured_s=row["request_s"],estimate_to_actual=prediction/row["request_s"])
    save()


def _smoke_parity(state, root, historical):
    old = _json(_verified(historical,HISTORICAL))["metrics"]["from_rest"]
    differences = {}
    for record in state["attempts"]:
        if record["kind"] != "smoke" or record["status"] != "completed":
            continue
        arm = record["arm"]
        with (np.load(root/record["dir"]/"fields.npz",allow_pickle=False) as a,
              np.load(_verified(historical.parent/old[arm]["archive"],old[arm]["sha256"]),allow_pickle=False) as b):
            np.testing.assert_array_equal(a["field_times"],b["field_times"][:8])
            np.testing.assert_array_equal(a["times"],b["times"][:8])
            differences[arm] = {}
            for key in ("velocity","pressure","cylinder_pressure"):
                np.testing.assert_allclose(a[key], b[key][:8], rtol=0, atol=1e-12)
                differences[arm][key] = float(np.max(np.abs(a[key]-b[key][:8])))
    if set(differences) != {"N1","Nstar"}:
        raise ValueError("both short fresh-worker parity smokes must pass")
    return differences


def _plot(state, out, archive, cfg):
    reference,_,original = reference_for(cfg,archive)
    files = {}
    for pair in range(1,len(cfg["pair_order"])+1):
        runs = {}
        for a in state["attempts"]:
            if a["kind"]=="cold" and a["pair"]==pair and "result_sha256" in a:
                path = _verified(out/a["dir"]/"request.json",a["result_sha256"])
                row = _json(path)
                if row["status"]=="completed":
                    field = _verified(path.parent/row["archive"],row["sha256"]).resolve()
                    runs[a["arm"]] = dict(row,archive=str(field))
        prefix = f"pair_{pair}_plots"
        published = {p:d for p,d in state.get("plots_sha256",{}).items() if Path(p).parent==Path(prefix)}
        if published:
            for path,digest in published.items():
                _verified(out/path,digest)
        elif runs:
            staging = Path(mkdtemp(prefix=f".{prefix}.", dir=out))
            generated = _plot_runs(staging,reference,original,runs,prefix)
            if (out/prefix).exists():
                (out/prefix).rename(staging/"previous_attempt")
            (staging/prefix).rename(out/prefix)
            if not (staging/"previous_attempt").exists():
                staging.rmdir()
            files.update({f:file_sha256(out/f) for f in generated})
    state.setdefault("plots_sha256",{}).update(files)


def run_controller(*, level, config, archive, output, historical=None, level8=None,
                   phase="run", max_requests=None, retry_interruption=False):
    cfg,digest = _configuration(config,level)
    output.mkdir(parents=True,exist_ok=True)
    with (_exclusive(Path("/tmp/physgraph-n1-m3-cpu.lock")) as lease_fd,
          _exclusive(output/"writer.lock")):
        path = output/"manifest.json"
        source = environment_manifest()
        identity = dict(level=level,protocol_sha256=digest,archive=str(archive.resolve()),
                        source_sha256=source["source_sha256"],
                        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None)
        if source["git_dirty"] is not False:
            raise ValueError("commit experiment source before running M3")
        state = _json(path) if path.exists() else dict(
            **identity,source=source,attempts=[],status="initialized",created_utc=_utc(),
            config=cfg,replay=dict(config=str(config.resolve()),output=str(output.resolve())))
        pinned = identity if phase!="plots" else {k:v for k,v in identity.items()
                                                   if k not in ("source_sha256","cpu_affinity")}
        if any(state[k]!=v for k,v in pinned.items()):
            raise ValueError("resume requires unchanged source, affinity, reference and protocol")

        def save():
            state["updated_utc"] = _utc()
            state["used_s"] = _used(state)
            _atomic(path,state)

        if level == 16:
            previous = _json(level8)
            if (previous["level"]!=8 or not previous.get("gate",{}).get("passed")
                    or (phase!="plots" and previous["source_sha256"] != identity["source_sha256"])):
                raise ValueError("verified M3 level-8 advancement evidence is required")
            calibration = previous["historical_profile_calibration"]
            state["level8_manifest_sha256"] = file_sha256(level8)
        if historical is None and level == 8:
            raise ValueError("level 8 requires the original science manifest")
        if phase == "plots":
            _plot(state,output,archive,cfg)
            state["plot_source"] = {k:source[k] for k in ("code_revision","source_sha256")}
            save()
            return state

        try:
            if "reference" not in state or (level==8 and "historical_profile_calibration" not in state):
                _preflight(state,archive,cfg,historical,save)
        except (OSError,ValueError,KeyError) as error:
            state.update(status="reference_blocked",blocker=str(error))
            save()
            return state

        unfinished = [a for a in state["attempts"] if a["status"]=="running"]
        for entry in unfinished:
            folder = output/entry["dir"]
            if (folder/"request.json").is_file():
                _collect_attempt(state,entry,folder,0,entry["cap_s"])
            else:
                entry.update(status="infrastructure_interruption",charged_s=entry["cap_s"],
                             failure="controller interrupted; reserved full attempt cap")
        save()
        jobs = []
        if level==8:
            jobs.extend(dict(key=f"smoke_{arm}",kind="smoke",arm=arm,start=0,last=cfg["smoke_steps"],limit=90)
                        for arm in ("Nstar","N1"))
        else:
            for t in cfg["profile_start_s"]:
                start = round(t/.005)
                jobs.extend(dict(key=f"profile_{start}_{arm}",kind="profile",arm=arm,start=start,
                                 last=start+cfg["profile_steps"],limit=cfg["profile_request_s"])
                            for arm in ("N1","Nstar"))
        for pair,order in enumerate(cfg["pair_order"],1):
            for arm in order:
                jobs.append(dict(key=f"pair_{pair}_{arm}",kind="cold",arm=arm,start=0,last=1232,pair=pair))

        count = 0
        for job in jobs:
            if phase=="preflight" and job["kind"]!="smoke":
                state["status"] = "preflight_complete"
                break
            attempts = [a for a in state["attempts"] if a["key"]==job["key"]]
            if attempts and attempts[-1]["status"]=="completed":
                continue
            if attempts and (attempts[-1]["status"]!="infrastructure_interruption" or
                             (level==16 and job["kind"]=="cold") or
                             not retry_interruption or len(attempts)>1):
                state["status"] = attempts[-1]["status"]
                break
            if max_requests is not None and count >= max_requests:
                state["status"] = "paused_after_request_limit"
                break

            if job["kind"]=="cold" and level==8 and "smoke_parity" not in state:
                state["smoke_parity"] = _smoke_parity(state,output,historical)
                save()
            remaining = cfg["aggregate_s"]-_used(state)
            ceiling = None
            if level==16:
                ceiling = max(0,_available_memory()-cfg["memory_reserve_mib"]*MIB)
                if job["kind"]=="cold":
                    if "resource_gate" not in state:
                        profiles = [a for a in state["attempts"] if a["kind"]=="profile" and a["status"]=="completed"]
                        state["resource_gate"] = resource_gate(profiles,cfg,_available_memory(),remaining,calibration)
                    gate = state["resource_gate"]
                    ceiling = min(ceiling,gate["memory_ceiling_bytes"])
                    if not gate["passed"] or gate["arms"][job["arm"]]["conservative_rss_bytes"] > ceiling:
                        state["status"] = "resources_blocked"
                        break
                    limit = gate["arms"][job["arm"]]["timeout_s"]
                    if limit > remaining:
                        state["status"] = "aggregate_budget_exhausted"
                        break
            if job["kind"]!="cold":
                limit = job["limit"]
            elif level==8:
                limit = cfg["request_s"][job["arm"]]
            cap = limit if job["kind"]=="smoke" else min(limit,remaining)
            if cap <= 0 or ceiling == 0:
                state["status"] = "aggregate_budget_exhausted" if cap<=0 else "resources_blocked"
                break
            entry = dict(job,cap_s=cap,attempt=len(attempts)+1,mesh=state["reference"],
                         retry_of=attempts[-1]["dir"] if attempts else None)
            folder = output/f"{job['key']}_attempt_{entry['attempt']}"
            args = dict(job,archive=str(archive.resolve()),config=str(config.resolve()),level=level,
                        protocol_sha256=digest)
            count += 1
            successful = _worker(state,entry,folder,args,save,ceiling,lease_fd)
            if not successful and (job["kind"]!="cold" or entry["status"]!="accuracy_failure"):
                state["status"] = entry["status"]
                break
        else:
            state["status"] = "requests_complete"

        if level==8:
            smokes = [a for a in state["attempts"] if a["kind"]=="smoke" and a["status"]=="completed"]
            if len(smokes)==2 and "smoke_parity" not in state:
                state["smoke_parity"] = _smoke_parity(state,output,historical)
            state["gate"] = level8_gate(state,cfg)
            if state["gate"]["passed"]:
                state["status"] = "level8_gate_passed"
            elif state["gate"]["complete"]:
                state["status"] = "level8_gate_failed"
        else:
            cold = [a for a in state["attempts"] if a["kind"]=="cold"]
            state["pair"] = _pair_result(cold,cfg["pair_order"][0],1)
            verdict = {a:next((r.get("accuracy_passed") if r["status"]!="numerical_rejection" else False
                              for r in cold if r["arm"]==a),None) for a in ("N1","Nstar")}
            ratio = state["pair"].get("ratio")
            state["accuracy_qualified_ratio"] = ratio if all(v is True for v in verdict.values()) else None
            state["verdict"] = verdict
            if state["pair"]["complete"] or (cold and all(v is not None for v in verdict.values())):
                state["status"] = "level16_pair_complete"
        save()
        return state
