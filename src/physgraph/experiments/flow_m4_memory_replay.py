"""Read-only replay of historical memory stops and instrumented startup parity."""

from hashlib import sha256
from statistics import median

from physgraph.experiments.flow_m4_memory_forensics import MIB, checksum, read, write


def traces(path):
    import json

    with path.open() as stream:
        return [json.loads(row) for row in stream]


def verify_artifacts(folder, checksums):
    for name, expected in checksums.items():
        if checksum(folder/name) != expected:
            raise ValueError(f"artifact checksum mismatch: {folder/name}")


def historical(root, evidence_path):
    if checksum(evidence_path)!="9ab1d1c8afbd6405bedcc6e462d05739ccb4657420197ac732025d3a9ac30ba7":
        raise ValueError("historical evidence index checksum mismatch")
    evidence = read(evidence_path)
    original_root = evidence_path.parent.parent
    results = {}
    samples = {}
    for campaign in ("M4-D1","M4-D2"):
        folder = root/campaign
        manifest = folder/"manifest.json"
        identity = str(manifest.relative_to(original_root))
        if checksum(manifest)!=evidence["artifacts"][identity]["sha256"]:
            raise ValueError(f"historical manifest checksum mismatch: {manifest}")
        ledger = read(manifest)
        attempt, = ledger["attempts"]
        archive = folder/attempt["dir"]
        verify_artifacts(archive,{k:v for k,v in attempt["artifacts_sha256"].items() if k!="memory.jsonl"})
        trace_path = archive/"memory.jsonl"
        prefix = evidence["verified_telemetry_prefixes"][str(trace_path.relative_to(original_root))]
        with trace_path.open("rb") as stream:
            original = stream.read(prefix["original_prefix_bytes"])
        if (not original.endswith(b"\n") or sha256(original).hexdigest()!=prefix["original_prefix_sha256"]
                or prefix["original_prefix_sha256"]!=attempt["artifacts_sha256"]["memory.jsonl"]
                or trace_path.stat().st_size!=prefix["final"]["bytes"]
                or checksum(trace_path)!=prefix["final"]["sha256"]):
            raise ValueError(f"historical flushed trace does not match both seals: {trace_path}")
        job = read(archive/"job.json")
        rows = traces(archive/"memory.jsonl")
        last = rows[-1]
        reserve = 512*MIB
        if (attempt["status"]!="memory_cap" or attempt["process_rc"]!=-9
                or last["worker"]["VmHWM"]!=attempt["peak_sampled_rss_bytes"]
                or last["worker"]["VmHWM"]<=job["memory_cap_bytes"]
                or min(row["host_available_bytes"] for row in rows)<=reserve):
            raise ValueError("archived termination does not reproduce the worker high-water stop")
        for row in rows:
            for group in row["cgroups"].values():
                if (isinstance(group["memory.max"],int) or
                        any((group["memory.events"] or {}).get(name,0)
                            for name in ("max","oom","oom_kill","oom_group_kill"))):
                    raise ValueError("historical cgroup evidence changed")
        outputs = {name:(archive/name).stat().st_size for name in attempt["artifacts_sha256"]
                   if name.endswith(".raw")}
        if not outputs or any(outputs.values()) or (archive/"request.json").exists():
            raise ValueError("historical failed-run output state changed")
        results[campaign] = dict(job=job, attempt=attempt, mesh=ledger["mesh"], fields=ledger["fields"],
                                 allocation_sha256=ledger["allocation_sha256"], last=last,
                                 session_median_sample_s=median(b["monotonic_s"]-a["monotonic_s"]
                                                                for a,b in zip(rows,rows[1:])),
                                 admission_host_bytes_inferred=job["memory_cap_bytes"]+reserve,
                                 first_observed_host_bytes=rows[0]["host_available_bytes"],
                                 measured_coarse_phase=read(archive/"timing.json"), raw_output_bytes=outputs,
                                 accepted_steps_recorded=None)
        samples[campaign] = rows
    return results,samples


def parity(measurement, split_ledger, cold_ledger):
    import numpy as np

    from physgraph.experiments.flow_n1_m3 import _validate_steps

    control = split_ledger.parent/"02_fixed_0"
    cold = cold_ledger.parent/"run_02_N1"
    for manifest, folder in ((split_ledger,control),(cold_ledger,cold)):
        entry = next(a for a in read(manifest)["attempts"] if a["dir"]==folder.name)
        verify_artifacts(folder,entry["artifacts_sha256"])
    receipt = read(measurement/"receipt.json")
    verify_artifacts(measurement,receipt["artifacts_sha256"])
    measured = read(measurement/"request.json")
    control_req = read(control/"request.json")
    _validate_steps(measured,{"start":0,"last":24,"arm":"N1"},.005)
    times = [r["time"] for r in read(cold/"request.json")["rows"]]
    differences = {}
    with (np.load(measurement/"fields_history.npz",allow_pickle=False) as observed,
          np.load(control/"fields_history.npz",allow_pickle=False) as expected):
        for key in ("step","dt","mesh_sha256","arm"):
            np.testing.assert_array_equal(observed[key],expected[key])
        for key in ("velocity","older","pressure"):
            differences[key] = float(np.max(np.abs(observed[key]-expected[key])))
    if (measured["history"]!=control_req["history"] or measured["history"]["pressure_available"]
            or measured["linear"]["iterations"]!=control_req["linear"]["iterations"]):
        raise ValueError("startup state or KSP iteration parity failure")
    output_rows = [(position,t) for position,t in enumerate(times) if 0<t<=.12]
    if not output_rows:
        raise ValueError("shared output frames are missing")
    compared = {}
    for field, elems in (("velocity",59888),("pressure",7651)):
        with ((cold/"scoring_spool"/f"{field}.raw").open("rb") as truth,
              (measurement/"scoring_spool"/f"{field}.raw").open("rb") as candidate):
            errors = []
            for position,t in output_rows:
                index = round(t/.005)-1
                if measured["rows"][index]["time"]!=t:
                    raise ValueError("output timestamps differ")
                truth.seek(position*elems*8)
                candidate.seek(index*elems*8)
                errors.append(float(np.max(np.abs(np.fromfile(truth,count=elems)-np.fromfile(candidate,count=elems)))))
            compared[field] = max(errors)
    if max((*differences.values(),*compared.values())) > 1e-9:
        raise ValueError("instrumented startup exceeds the sealed coefficient tolerance")
    return dict(checkpoint_linf=differences, projected_frames_linf=compared,
                shared_times_s=[t for _,t in output_rows], checkpoint_gate=1e-9,
                measured_checkpoint_sha256=checksum(measurement/"fields_history.npz"),
                baseline_checkpoint_sha256=checksum(control/"fields_history.npz"),
                cold_reverse_manifest_sha256=checksum(cold_ledger))


def make_plot(folder, archived, summary, destination):
    import matplotlib.pyplot as plt

    rows = traces(folder/"memory.jsonl")
    phases = traces(folder/"phases.jsonl")
    fig, (old,new) = plt.subplots(2,1,figsize=(10,8),layout="constrained")
    for key,samples in archived.items():
        start = samples[0]["monotonic_s"]
        t = [s["monotonic_s"]-start for s in samples]
        curve, = old.plot(t,[s["worker"].get("VmRSS",0)/MIB for s in samples],label=f"{key} RSS")
        old.plot(t,[s["worker"].get("VmHWM",0)/MIB for s in samples],ls=":",color=curve.get_color(),
                 label=f"{key} high water")
        old.axhline(summary[key]["job"]["memory_cap_bytes"]/MIB,ls="--",lw=.8,color=curve.get_color(),alpha=.6,
                    label=f"{key} controller cap")
    old.set(title="Level-32 N1 · terminated startup attempts",ylabel="Worker memory (MiB)",xlabel="Seconds after first sample")
    old.legend(loc="upper left",ncol=2)
    t = [r["elapsed_s"] for r in rows if r["process"]]
    for key,label in (("VmRSS","Current RSS"),("VmHWM","Sampled Linux high water")):
        new.plot(t,[r["process"][key]/MIB for r in rows if r["process"]],label=label)
    zero = rows[0]["monotonic_s"]-rows[0]["elapsed_s"]
    for name,label,y in (("solver_construct","Solver structures",250),("field_observer_construct","Output FE",405),
                         ("projection_lu_factor","Output LU",535),("ksp_setup","MUMPS",660),
                         ("serialization_start","Serialization",660)):
        phase = next(p for p in phases if p["phase"]==name)
        when = phase["monotonic_s"]-zero
        new.axvline(when,color=".55",lw=.65)
        new.annotate(label,(when,y),xytext=(4,0),textcoords="offset points",rotation=90,va="bottom",fontsize=8)
    new.set(title="Level-16 N1 · instrumented 24-step startup",ylabel="Worker memory (MiB)",xlabel="Seconds after launch",ylim=(0,1000))
    new.legend(loc="lower right")
    for axis in (old,new):
        axis.grid(alpha=.2)
        axis.set_axisbelow(True)
    fig.savefig(destination,dpi=155)
    plt.close(fig)


def replay(historical_root, evidence, measurement, split_ledger, cold_ledger, output):
    output.mkdir(parents=True,exist_ok=False)
    summary, archive = historical(historical_root,evidence)
    write(output/"historical.json",summary)
    write(output/"parity.json",parity(measurement,split_ledger,cold_ledger))
    make_plot(measurement,archive,summary,output/"startup_memory.png")
