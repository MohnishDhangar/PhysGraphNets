"""D0 weight fitting behind its own immutable CPU allocation."""
from time import perf_counter

from physgraph.experiments.flow_m4 import CPU_LOCK, _claim, _exec_worker, constrain_output_file
from physgraph.experiments.flow_m4_workload import load_protocol
from physgraph.experiments.flow_n1_m3 import _atomic, _exclusive, _json, _runtime
from physgraph.io.manifest import environment_manifest
from physgraph.profiling.flow_linear import file_sha256
from physgraph.training.mixed_correction_smoke import train_smoke


def fit(output, allocation, diagnostic):
    cfg,digest = load_protocol()
    auth = _json(allocation)
    no_training = _json(diagnostic)
    source = environment_manifest()
    required = {"schema","id","purpose","authorization","cap_s","disk_budget_bytes","disk_reserve_bytes",
                "minimum_worker_rss_bytes","diagnostic_sha256","retry_limit"}
    if (set(auth)!=required or auth["schema"]!=1 or auth["purpose"]!="M5-D0-CPU"
            or not auth["id"].replace("-","").isalnum() or not auth["authorization"].strip()
            or auth["retry_limit"]!=0 or auth["diagnostic_sha256"]!=file_sha256(diagnostic)
            or no_training["status"]!="no_training_verified" or not no_training["tests"]["zero_guess_parity"]
            or no_training["environment"]["source_sha256"]!=source["source_sha256"]
            or source["git_dirty"] is not False
            or any(type(auth[k]) is not int or auth[k]<=0 for k in
                   ("cap_s","disk_budget_bytes","disk_reserve_bytes","minimum_worker_rss_bytes"))
            or auth["cap_s"]>120):
        raise ValueError("D0 requires a new written ≤120 s allocation and matched no-training evidence")
    output.mkdir(parents=True,exist_ok=False)
    state = dict(stage="M5-D0",allocation_sha256=file_sha256(allocation),authorization=auth,
                 source=source,protocol_sha256=digest,attempts=[],charged_s=0.,status="preflight")
    def save():
        state["charged_s"] = sum(a["charged_s"] for a in state["attempts"])
        _atomic(output/"manifest.json",state)
    save()
    with _exclusive(CPU_LOCK) as lease:
        _claim("training_smoke",output,state,auth)
        folder = output/"smoke"
        folder.mkdir()
        job = dict(arm="cpu",protocol_sha256=digest,runtime=_runtime(),
                   revision=source["code_revision"],source_sha256=source["source_sha256"])
        ok = _exec_worker(output,folder,job,auth["cap_s"],state,save,cfg,
                          auth|{"aggregate_s":auth["cap_s"]},"training_smoke",
                          auth["minimum_worker_rss_bytes"],lease)
    state["status"] = "training_smoke_complete" if ok else (
        "resources_blocked" if state["status"]=="resources_blocked" else "training_smoke_failed")
    save()
    return state


def fit_worker(path):
    job = _json(path)
    source = environment_manifest()
    _, protocol = load_protocol()
    if (source["git_dirty"] is not False or source["code_revision"]!=job["revision"]
            or source["source_sha256"]!=job["source_sha256"] or _runtime()!=job["runtime"]
            or job["protocol_sha256"]!=protocol or job["arm"]!="cpu"):
        raise ValueError("D0 worker environment changed")
    constrain_output_file(job["disk_cap_bytes"])
    start = perf_counter()
    _atomic(path.parent/"timing.json",dict(phase="measured",monotonic_s=start))
    result = train_smoke(path.parent,job["arm"])
    _atomic(path.parent/"request.json",dict(status=result["status"],request_s=perf_counter()-start,
            peak_process_rss_bytes=result["peak_rss_bytes"],stages={"fit_s":result["wall_s"]},linear={}))
