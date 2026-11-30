"""Separately authorized, bounded independent BDF2 reference generation."""
import resource
from time import perf_counter

from physgraph.experiments.cylinder_stream import run_streamed_cylinder
from physgraph.experiments.flow_m4 import CPU_LOCK, _claim, _exec_worker
from physgraph.experiments.flow_m4_workload import geometry, geometry_record, load_protocol
from physgraph.experiments.flow_n1_m3 import _atomic, _exclusive, _json, _runtime
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256


def _spec(config, target):
    if target == "C-spatial":
        return config["campaigns"]["M4-D2"] | {"level":16}
    if target == "C-temporal":
        return config["campaigns"]["M4-D2"] | {"dt":.005,"steps":1600}
    return config["campaigns"][target]


def generate_reference(target, output, allocation):
    cfg, digest = load_protocol()
    raw = _json(allocation)
    required = {"schema","id","target","protocol_sha256","authorization","cap_s","disk_budget_bytes",
                "disk_reserve_bytes","minimum_worker_rss_bytes","chunk_steps","retry_limit",
                "cost_estimate_s","cost_estimate_basis"}
    if (set(raw)!=required or raw["schema"]!=1 or raw["target"]!=target or raw["protocol_sha256"]!=digest
            or not raw["authorization"].strip() or not raw["id"].replace("-","").isalnum()
            or raw["retry_limit"]!=0 or not raw["cost_estimate_basis"].strip()
            or any(type(raw[k]) is not int or raw[k]<=0 for k in ("cap_s","disk_budget_bytes",
                   "disk_reserve_bytes","minimum_worker_rss_bytes","chunk_steps","cost_estimate_s"))
            or raw["cost_estimate_s"]>raw["cap_s"]):
        raise ValueError("a separately written reference allocation and viable estimate are required")
    spec = _spec(cfg,target)
    grid = geometry(spec,cfg)
    mesh = geometry_record(grid)
    # Native u, p and uneliminated reactions, with a restart state at each segment.
    count = spec["steps"]*(2*mesh["velocity_dofs"]+mesh["pressure_dofs"])
    restart = (spec["steps"]//raw["chunk_steps"]+1)*(3*mesh["velocity_dofs"]+mesh["pressure_dofs"])
    disk_required = int(1.15*8*(count+restart))
    if raw["disk_budget_bytes"]<disk_required:
        raise ValueError("reference allocation cannot preserve all native fields and restarts")
    source = environment_manifest()
    if source["git_dirty"] is not False:
        raise ValueError("commit reference-generation source before allocating compute")
    output.mkdir(parents=True,exist_ok=False)
    state = dict(stage="reference",target=target,workload=spec,protocol_sha256=digest,
                 allocation_sha256=file_sha256(allocation),written_authorization=raw,
                 source=source,mesh=mesh,required_disk_bytes=disk_required,charged_s=0.,
                 attempts=[],status="preflight")
    def save():
        state["charged_s"] = sum(a["charged_s"] for a in state["attempts"])
        _atomic(output/"manifest.json",state)
    save()
    with _exclusive(CPU_LOCK) as lease:
        _claim("reference",output,state,raw)
        folder = output/"reference"
        folder.mkdir()
        job = dict(arm="independent_BDF2", target=target, protocol_sha256=digest, mesh_sha256=mesh["mesh_sha256"],
                   runtime=_runtime(), revision=source["code_revision"], source_sha256=source["source_sha256"],
                   chunk_steps=raw["chunk_steps"])
        ok = _exec_worker(output,folder,job,raw["cap_s"],state,save,cfg,
                          raw | {"aggregate_s":raw["cap_s"]},"reference",raw["minimum_worker_rss_bytes"],lease)
        if ok:
            state["status"] = "reference_complete"
            state["trajectory"] = str(folder/"native/trajectory")
        elif state["status"]!="resources_blocked":
            state["status"] = "reference_failed"
    save()
    return state


def reference_worker(path):
    job = _json(path)
    source = environment_manifest()
    cfg, digest = load_protocol()
    if (source["git_dirty"] is not False or source["code_revision"]!=job["revision"]
            or source["source_sha256"]!=job["source_sha256"] or _runtime()!=job["runtime"]
            or digest!=job["protocol_sha256"]):
        raise ValueError("reference worker identity changed")
    from physgraph.experiments.flow_m4 import constrain_output_file

    constrain_output_file(job["disk_cap_bytes"])
    start = perf_counter()
    _atomic(path.parent/"timing.json",dict(phase="measured",monotonic_s=start))
    spec = _spec(cfg,job["target"])
    grid = geometry(spec,cfg)
    if geometry_record(grid)["mesh_sha256"]!=job["mesh_sha256"]:
        raise ValueError("reference mesh changed")
    record = run_streamed_cylinder(output=path.parent/"native",level=spec["level"],dt=grid.dt,
                                  final_time=grid.dt*grid.final,chunk_steps=job["chunk_steps"],
                                  external=True,linear_backend="mumps",mesh=grid.mesh,mesh_name=spec["mesh"])
    independently_verified = all(record["metrics"]["checks"].values())
    _atomic(path.parent/"request.json",dict(status="completed" if independently_verified else "failed",
            request_s=perf_counter()-start,stages=record["metrics"]["timings_seconds"],linear={},
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
