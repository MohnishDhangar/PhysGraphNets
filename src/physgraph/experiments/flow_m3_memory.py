"""Bounded archive-residency diagnostic using the established M3 profile worker."""
import os
from math import ceil
from pathlib import Path

from physgraph.experiments.flow_n1_m3 import (
    MIB, _atomic, _available_memory, _configuration, _exclusive, _json, _worker,
)
from physgraph.experiments.flow_reference import _verified
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256


def _memory_headroom():
    available = _available_memory()
    limits = []
    with Path("/proc/self/cgroup").open() as proc:
        unified = next((line[3:].strip() for line in proc if line.startswith("0::")),None)
    if unified is not None:
        relative = Path(unified)
        for item in (relative,*relative.parents):
            group = Path("/sys/fs/cgroup")/item.relative_to("/")
            cap = group/"memory.max"
            if cap.is_file():
                raw = cap.read_text().strip()
                if raw!="max":
                    limits.append(max(0,int(raw)-int((group/"memory.current").read_text())))
    return available,min([available,*limits])


def run_profiles(plan, config, archive, prior_paths, output, max_requests):
    plan = plan.resolve()
    output = output.resolve()
    digest = file_sha256(plan)
    if plan.with_suffix(".sha256").read_text().split() != [digest,plan.name]:
        raise ValueError("memory diagnostic plan checksum mismatch")
    design = _json(plan)
    cfg,physical_hash = _configuration(config,16)
    if (design["schema"]!=1 or design["scope"]!="diagnostic_profiles_only"
            or physical_hash!=design["physical_protocol_sha256"]):
        raise ValueError("memory diagnostic must use the frozen physical profile protocol")
    prior = [_json(_verified(path,expected)) for path,expected in
             zip(prior_paths,design["prior_attempt_manifests_sha256"],strict=True)]
    reference = prior[-1]["reference"]
    for run in prior:
        if (run["status"]!="memory_cap" or run["protocol_sha256"]!=physical_hash
                or run["reference"]["archive_sha256"]!=cfg["archive_sha256"]
                or any(a["kind"]!="profile" or "charged_s" not in a for a in run["attempts"])):
            raise ValueError("prior attempts must be the archived profile stops")
    previous = sum(a["charged_s"] for run in prior for a in run["attempts"])
    prior_peaks = [a.get("peak_sampled_worker_rss_bytes") or 0 for run in prior for a in run["attempts"]]
    minimum_retry_ceiling = ceil(cfg["resource_margin"]*max(prior_peaks))
    source = environment_manifest()
    if source["git_dirty"] is not False:
        raise ValueError("commit the diagnostic revision before launching")
    affinity = sorted(os.sched_getaffinity(0))
    identity = dict(source_sha256=source["source_sha256"],protocol_sha256=physical_hash,
                    diagnostic_plan_sha256=digest,archive=str(archive.resolve()),cpu_affinity=affinity)
    output.mkdir(parents=True,exist_ok=True)
    with (_exclusive(Path("/tmp/physgraph-n1-m3-cpu.lock")) as lease,
          _exclusive(output/"writer.lock")):
        manifest = output/"manifest.json"
        state = _json(manifest) if manifest.exists() else dict(
            **identity,source=source,prior_charged_s=previous,scope=design["scope"],
            reference=reference,attempts=[],status="initialized")
        if any(state[k]!=v for k,v in identity.items()):
            raise ValueError("diagnostic continuation identity mismatch")

        def save():
            charged = sum(a.get("charged_s",a["cap_s"]) for a in state["attempts"])
            state["total_charged_s"] = previous+charged
            state["remaining_s"] = cfg["aggregate_s"]-state["total_charged_s"]
            _atomic(manifest,state)

        save()
        jobs = [(round(t/.005),arm) for t in cfg["profile_start_s"]
                for arm in ("N1","Nstar")]
        attempts = state["attempts"]
        if [(a["start"],a["arm"]) for a in attempts]!=jobs[:len(attempts)]:
            raise ValueError("stored attempt order differs from the diagnostic plan")
        if attempts and attempts[-1]["status"]!="completed":
            last = attempts[-1]
            if last["status"]=="running":
                last.update(status="infrastructure_interruption",charged_s=last["cap_s"],
                            failure="controller interrupted; reserved full attempt cap")
            state["status"] = last["status"]
            save()
            return state
        count = 0
        for start,arm in jobs[len(state["attempts"]):]:
            if count==max_requests:
                state["status"] = "paused_after_request_limit"
                break
            available,effective = _memory_headroom()
            ceiling = effective-cfg["memory_reserve_mib"]*MIB
            cap = cfg["profile_request_s"]
            if ceiling<=0 or ceiling<minimum_retry_ceiling or cap>state["remaining_s"]:
                state["status"] = "resources_blocked"
                state["blocked_launch"] = dict(host_available_bytes=available,ceiling_bytes=ceiling,
                    minimum_retry_ceiling_bytes=minimum_retry_ceiling,planned_cap_s=cap)
                break
            key = f"profile_{start}_{arm}"
            job = dict(key=key,kind="profile",arm=arm,start=start,last=start+cfg["profile_steps"],
                       level=16,config=str(config.resolve()),archive=str(archive.resolve()),
                       protocol_sha256=physical_hash,profile_reference_only=True)
            entry = dict(key=key,kind="profile",arm=arm,start=start,last=job["last"],cap_s=cap,
                         attempt=1,retry_of=None,host_available_bytes=available,effective_headroom_bytes=effective)
            count += 1
            ok = _worker(state,entry,output/f"{key}_attempt_1",job,save,ceiling,lease)
            if not ok:
                state["status"] = entry["status"]
                break
        else:
            state["status"] = "diagnostic_complete"
        save()
        return state
