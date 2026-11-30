"""Replay the sealed startup trace and render level-32 memory figures."""

from statistics import median

from physgraph.experiments.flow_m4_memory_forensics import MIB, read, write
from physgraph.experiments.flow_m4_memory_replay import traces, verify_artifacts


def _range(samples, begin, end):
    rows = [row for row in samples if begin <= row["monotonic_s"] < end]
    if not rows:
        return None
    return max(row["process"]["VmRSS"] for row in rows)


def _first(phases, name, position=None):
    return next((row for row in phases if row["phase"]==name
                 and (position is None or row["position"]==position)),None)


def summarize(receipt, samples, phases):
    start = _first(phases,"advance_start")
    serialize = _first(phases,"serialization_start")
    first_advance = start["monotonic_s"] if start else float("inf")
    finalization = serialize["monotonic_s"] if serialize else float("inf")
    ps = [row for row in samples if "VmRSS" in row["process"]]
    # Sampled high water can be registered at a later allocation marker.
    # Keep its first observed phase separate from the interval RSS maxima.
    highwater = max([row["process"]["VmHWM"] for row in ps]
                    + [row["VmHWM"] for row in phases] + [0])
    origin = next((row for row in ps if row["process"]["VmHWM"]==highwater),None)
    if origin is None:
        origin = next((row for row in phases if row["VmHWM"]==highwater),None)
    accepted = [row for row in phases if row["phase"]=="advance_complete"]
    named = ("native_mesh","dolfinx_mesh","function_space","form_setup","matrix_allocate",
             "solver_construct","field_observer_construct","diagnostic_fe_operators","projection_saddle",
             "projection_lu_factor","projection_construct","nonlinear_residual","jacobian_assemble",
             "preconditioner_operator","ksp_setup","ksp_solve","output_projection","output_diagnostics",
             "output_spool","serialization")
    selected = {}
    for name in named:
        begin,end = _first(phases,name,"before"),_first(phases,name,"after")
        if begin:
            selected[name] = dict(before=begin,after=end,
                rss_delta_bytes=end["VmRSS"]-begin["VmRSS"] if end else None,
                sampled_max_rss_bytes=_range(ps,begin["monotonic_s"],end["monotonic_s"] if end else float("inf")))
    timings = [b["monotonic_s"]-a["monotonic_s"] for a,b in zip(samples,samples[1:])]
    return dict(status=receipt["status"],controller_stop_reason=receipt["controller_stop_reason"],
                process_returncode=receipt["process_returncode"], charged_s=receipt["charged_s"],
                accepted_steps=len(accepted),first_accepted=accepted[0] if accepted else None,
                last_accepted=accepted[-1] if accepted else None,
                accepted_max_rss_bytes=max((row["VmRSS"] for row in accepted),default=None),
                accepted_min_rss_bytes=min((row["VmRSS"] for row in accepted),default=None),
                peak_initialization_sampled_rss_bytes=_range(ps,0.,first_advance),
                peak_integration_sampled_rss_bytes=_range(ps,first_advance,finalization),
                peak_finalization_sampled_rss_bytes=_range(ps,finalization,float("inf")),
                sampled_hwm_bytes=highwater,first_high_water_observation=origin,
                min_host_available_bytes=min((row["host"]["MemAvailable"] for row in samples),default=None),
                sample_count=len(samples),sample_period_median_s=median(timings) if timings else None,
                phase_details=selected)


def plot(out, samples, phases, summary, cap, reserve):
    import matplotlib.pyplot as plt

    ps = [row for row in samples if "VmRSS" in row["process"]]
    accepted = [row for row in phases if row["phase"]=="advance_complete"]
    fig, axes = plt.subplots(2,2,figsize=(12.5,8),layout="constrained")
    time_axis = [row["elapsed_s"] for row in ps]
    for attr,label in (("VmRSS","RSS"),("VmHWM","Linux VmHWM")):
        axes[0,0].plot(time_axis,[row["process"][attr]/MIB for row in ps],label=label)
    axes[0,0].axhline(cap/MIB,color="#a72537",ls="--",label="Worker cap")
    launch = samples[0]["monotonic_s"]-samples[0]["elapsed_s"]
    for phase, offset, label in (("field_observer_construct", (3,20), "Diagnostics"),
                                 ("projection_lu_factor", (3,20), "SuperLU"),
                                 ("ksp_setup", (-68,-32), "PETSc setup")):
        event = _first(phases,phase,"before")
        if event:
            axes[0,0].annotate(label, (event["monotonic_s"]-launch,event["VmRSS"]/MIB),
                               xytext=offset,textcoords="offset points",fontsize=8,
                               arrowprops=dict(arrowstyle="-",color=".4"))
    axes[0,0].set(title="Level-32 worker memory",xlabel="Seconds after launch",ylabel="MiB")
    axes[0,0].legend(loc="lower right")
    axes[0,1].plot([r["accepted"] for r in accepted],[r["VmRSS"]/MIB for r in accepted],"o-",ms=3)
    if not accepted:
        axes[0,1].text(.5,.5,"No accepted steps recorded",ha="center",va="center",
                       transform=axes[0,1].transAxes)
        axes[0,1].set(xlim=(1,24),xticks=(1,6,12,18,24),yticks=[])
    axes[0,1].set(title="RSS at acceptance",xlabel="Accepted timestep",ylabel="MiB")
    setup = summary["phase_details"]
    bars = {"Output diagnostics":setup.get("field_observer_construct",{}).get("rss_delta_bytes"),
            "Saddle assembly":setup.get("projection_saddle",{}).get("rss_delta_bytes"),
            "Slicing and CSC":None,"SuperLU":setup.get("projection_lu_factor",{}).get("rss_delta_bytes"),
            "First MUMPS setup":setup.get("ksp_setup",{}).get("rss_delta_bytes")}
    mumps = setup.get("ksp_setup",{})
    if not mumps.get("after") and mumps.get("sampled_max_rss_bytes") is not None:
        bars["MUMPS through cap stop"] = mumps["sampled_max_rss_bytes"]-mumps["before"]["VmRSS"]
        del bars["First MUMPS setup"]
    csc_end = setup.get("projection_lu_factor",{}).get("before")
    saddle_end = setup.get("projection_saddle",{}).get("after")
    if csc_end and saddle_end:
        bars["Slicing and CSC"] = csc_end["VmRSS"]-saddle_end["VmRSS"]
    seen = {key:value/MIB for key,value in bars.items() if value is not None}
    axes[1,0].barh(list(seen),list(seen.values()),color="#386e88")
    axes[1,0].invert_yaxis()
    axes[1,0].set(title="RSS change across setup boundaries",xlabel="MiB")
    axes[1,1].plot([r["elapsed_s"] for r in samples],[r["host"]["MemAvailable"]/MIB for r in samples],
                   color="#287e72",label="Linux MemAvailable")
    axes[1,1].axhline(reserve/MIB,color="#a72537",ls="--",label="Reserve")
    axes[1,1].set(title="Host memory availability",xlabel="Seconds after launch",ylabel="MiB")
    axes[1,1].legend(loc="upper right")
    for ax in axes.flat:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(out/"level32_memory.png",dpi=160)
    plt.close(fig)


def analyze(folder, out):
    out.mkdir(parents=True,exist_ok=False)
    receipt = read(folder/"receipt.json")
    if receipt.get("status")=="preflight_refused":
        write(out/"summary.json",receipt)
        return
    verify_artifacts(folder,receipt["artifacts_sha256"])
    samples = traces(folder/"memory.jsonl")
    phase_log = folder/"phases.jsonl"
    phases = traces(phase_log) if phase_log.is_file() else []
    summary = summarize(receipt,samples,phases)
    if summary["sampled_hwm_bytes"] < receipt["peak_sampled_rss_bytes"]:
        raise ValueError("worker receipt exceeds the retained telemetry")
    if (summary["controller_stop_reason"]=="worker_rss_cap"
            and summary["sampled_hwm_bytes"]<=receipt["envelope"]["rss_cap_bytes"]):
        raise ValueError("RSS stop lacks a high-water breach")
    summary["spool_bytes"] = {str(p.relative_to(folder)):p.stat().st_size
                              for p in sorted(folder.rglob("*.raw"))}
    summary["terminal_checkpoint_present"] = (folder/"fields_history.npz").is_file()
    summary["request_present"] = (folder/"request.json").is_file()
    write(out/"summary.json",summary)
    plot(out,samples,phases,summary,receipt["envelope"]["rss_cap_bytes"],536870912)
