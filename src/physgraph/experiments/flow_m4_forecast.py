"""Conservative M4 forecasts, with advance and output costs counted separately."""
from math import ceil
from statistics import median


def forecast(state, config, profiles):
    workload = state["workload"]
    starts = [round(t/workload["dt"]) for t in config["profile_times_s"]]
    end = workload["steps"]
    boundaries = [0, *((a+b)//2 for a,b in zip(starts,starts[1:])), end]
    counts = [b-a for a,b in zip(boundaries,boundaries[1:])]
    emitted, locked = state["fields"]
    n = config["profile_steps"]
    margin = max(config["minimum_forecast_margin"], state.get("prior_forecast_error_factor",1.))
    arms = {}
    for arm in ("N1","Nstar"):
        selected = [p for p in profiles if p["arm"]==arm]
        if [p["start"] for p in selected] != starts:
            raise ValueError("all four verified phase rates are required for each arm")
        stages = [p["stages"] for p in selected]
        advance = [s["advance_s"]/n for s in stages]
        output = [sum(s[k] for k in ("native_fields_s","projection_s","physical_output_checks_s","spool_write_s"))/n
                  for s in stages]
        setup = max(s["setup_s"] for s in stages)
        serialization = max(s["serialization_s"] for s in stages)
        emitted_baseline = max(s["spool_bytes"] for s in stages)
        if emitted_baseline <= 0:
            raise ValueError("profiles require the actual output path")
        locked_bytes = locked*8*(state["mesh"]["velocity_dofs"]+state["mesh"]["pressure_dofs"])
        # Profiles serialize 24 diagnostic traces and a checkpoint, plus the spool.
        scale = max(1.,emitted/n)
        finalization = serialization*(scale+locked_bytes/emitted_baseline)
        central = setup+sum(k*r for k,r in zip(counts,advance,strict=True))+emitted*median(output)+finalization
        upper = margin*(setup+end*max(advance)+emitted*max(output)+finalization)
        peak = max(p["peak_process_rss_bytes"] for p in selected)
        trace_bytes = emitted*4*16*workload["level"]*8
        finalization_memory = 2*locked_bytes+3*trace_bytes+end*8192
        arms[arm] = dict(central_s=central,conservative_s=upper,timeout_s=ceil(upper),
                         phase_steps=counts,advance_s_per_step=advance,output_s_per_frame=output,
                         setup_s=setup,serialization_envelope_s=finalization,
                         required_rss_bytes=ceil(margin*(peak+finalization_memory)),
                         finalization_memory_bytes=finalization_memory,margin=margin)
    return arms
