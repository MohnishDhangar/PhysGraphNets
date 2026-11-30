"""Isolated Linux RSS observer for the sealed M4 startup integrator."""

from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
from shutil import disk_usage
import signal
import subprocess
import sys
from time import perf_counter, sleep, time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT/"configs/experiments/flow_m4_memory_forensics_v1.json"
MIB = 1024**2


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2)+"\n")
    pending.replace(path)


def protocol():
    digest = checksum(CONFIG)
    cfg = read(CONFIG)
    if (CONFIG.with_suffix(".sha256").read_text().split() != [digest, CONFIG.name]
            or cfg["memory_reserve_bytes"] != 512*MIB or cfg["steps"] != 24 or cfg["schema"] != 1):
        raise ValueError("invalid memory audit protocol")
    return cfg, digest


def _text(path):
    try:
        return path.read_text()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None


def _kb_fields(path, keys):
    return {key: int(value.split()[0])*1024 for row in (_text(path) or "").splitlines()
            for key, _, value in [row.partition(":")] if key in keys}


def _cgroups(pid):
    memberships = (_text(Path(f"/proc/{pid}/cgroup")) or "").splitlines()
    v1 = next((row.split(":", 2)[2] for row in memberships if "memory" in row.split(":", 2)[1].split(",")), None)
    v2 = next((row[3:] for row in memberships if row.startswith("0::")), None)
    version, location = (1, v1) if v1 is not None else (2, v2)
    if location is None:
        return {"version": None, "groups": {}}
    fields = (("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes", "memory.soft_limit_in_bytes",
               "memory.failcnt", "memory.oom_control") if version == 1 else
              ("memory.max", "memory.current", "memory.peak", "memory.high", "memory.events", "memory.events.local"))
    mount = Path("/sys/fs/cgroup/memory" if version == 1 else "/sys/fs/cgroup")
    group = Path(location)
    data = {}
    for item in (group, *group.parents):
        values = {}
        for field in fields:
            raw = _text(mount/item.relative_to("/")/field)
            if raw is None:
                values[field] = None
            elif field in ("memory.events", "memory.events.local", "memory.oom_control"):
                values[field] = {key: int(value) for key, value in (line.split() for line in raw.splitlines())}
            else:
                values[field] = "max" if raw.strip() == "max" else int(raw)
        data[str(item)] = values
    return {"version": version, "groups": data}


def snapshot(pid):
    proc = Path(f"/proc/{pid}")
    return dict(utc_unix_s=time(), monotonic_s=perf_counter(),
                host=_kb_fields(Path("/proc/meminfo"), {"MemTotal","MemAvailable","SwapTotal","SwapFree"}),
                process=_kb_fields(proc/"status", {"VmRSS","VmHWM","RssAnon","RssFile","RssShmem","VmSwap"}),
                cgroups=_cgroups(pid),
                direct_children=(_text(proc/f"task/{pid}/children") or "").split())


def effective_available(sample):
    limits = [sample["host"]["MemAvailable"]]
    cgroups = sample["cgroups"]
    cap_key, used_key = (("memory.limit_in_bytes", "memory.usage_in_bytes") if cgroups["version"] == 1
                         else ("memory.max", "memory.current"))
    for group in cgroups["groups"].values():
        cap = group[cap_key]
        if isinstance(cap, int):
            if group[used_key] is None:
                raise ValueError("finite cgroup memory cap lacks usage telemetry")
            limits.append(cap-group[used_key])
    return min(limits)


def stop_reason(sample, rss_cap, reserve, elapsed, timeout):
    process = sample["process"]
    if max(process.get("VmHWM",0), process.get("VmRSS",0)) > rss_cap:
        return "worker_rss_cap"
    if effective_available(sample) < reserve:
        return "physical_or_cgroup_reserve"
    if elapsed >= timeout:
        return "timeout"
    return None


def launch(profile, directory, authorization=None):
    cfg, digest = protocol()
    spec = cfg["profiles"][profile]
    if profile == "level32":
        if authorization is None or read(authorization) != {
            "allocation_id": spec["authorization_id"],
            "approved": True, "protocol_sha256": digest
        }:
            raise ValueError("level-32 diagnostic requires a separate written allocation")
    directory.mkdir(parents=True, exist_ok=False)
    initial = snapshot(os.getpid())
    receipt = dict(profile=profile, protocol_sha256=digest, envelope=spec,
                   supervisor_before=initial, supervisor_limits=_text(Path("/proc/self/limits")),
                   supervisor_smaps=_text(Path("/proc/self/smaps_rollup")), swaps=_text(Path("/proc/swaps")),
                   cgroup_mounts=[line for line in (_text(Path("/proc/self/mountinfo")) or "").splitlines()
                                  if " - cgroup" in line], started_utc=datetime.now(timezone.utc).isoformat())
    with open(cfg["cpu_lock"], "a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_until = perf_counter()+cfg["headroom_wait_seconds"]
        with (directory/"admission.jsonl").open("w", buffering=1) as observations:
            while True:
                admission = snapshot(os.getpid())
                observations.write(json.dumps(admission)+"\n")
                if (effective_available(admission) >= cfg["memory_reserve_bytes"]+spec["rss_cap_bytes"]
                        and disk_usage(directory).free >= spec["disk_cap_bytes"]):
                    break
                if perf_counter() >= wait_until:
                    write(directory/"receipt.json", receipt | dict(status="preflight_refused",
                                                                   last_admission=admission, charged_s=0))
                    return 75
                sleep(2)
        if profile == "level32":
            claim = Path(cfg["cpu_lock"]).with_name(spec["authorization_id"]+".claim")
            with claim.open("x") as file:
                file.write(str(directory.resolve())+"\n")
        env = os.environ | {name:"1" for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}
        env.update(PYTHONPATH=str(ROOT/"src"), UCX_TLS="self", MPLBACKEND="Agg", GIT_OPTIONAL_LOCKS="0")
        command = [sys.executable, "-m", __name__, profile, str(directory.resolve()), str(os.getpid())]
        began = perf_counter()
        reason = None
        peak = 0
        last = None
        with (directory/"worker.log").open("w") as log, (directory/"memory.jsonl").open("w", buffering=1) as trace:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(lease.fileno(),), start_new_session=True)
            try:
                while child.poll() is None:
                    sample = snapshot(child.pid)
                    elapsed = perf_counter()-began
                    phase_path = directory/"phase.json"
                    sample.update(elapsed_s=elapsed, phase=read(phase_path) if phase_path.is_file() else None)
                    trace.write(json.dumps(sample)+"\n")
                    if sample["process"]:
                        last = sample
                        peak = max(peak, sample["process"].get("VmHWM",0), sample["process"].get("VmRSS",0))
                    reason = stop_reason(sample,spec["rss_cap_bytes"],cfg["memory_reserve_bytes"],elapsed,
                                         spec["time_cap_s"])
                    if reason is None and sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) > spec["disk_cap_bytes"]:
                        reason = "disk_cap"
                    if reason and child.poll() is None:
                        os.killpg(child.pid,signal.SIGKILL)
                        break
                    sleep(cfg["sample_seconds"])
            except BaseException:
                reason = "supervisor_interrupted"
                raise
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGKILL)
                code = child.wait()
                artifacts = {str(p.relative_to(directory)):checksum(p) for p in directory.rglob("*") if p.is_file()}
                write(directory/"receipt.json", receipt | dict(
                    process_returncode=code, controller_stop_reason=reason, process_s=perf_counter()-began,
                    charged_s=min(spec["time_cap_s"],perf_counter()-began), peak_sampled_rss_bytes=peak,
                    last_observation=last, command=command, admission=admission, artifacts_sha256=artifacts,
                    status="completed" if code==0 and reason is None else "retained_failure"))
    return int(code != 0 or reason is not None)


class Phases:
    def __init__(self, directory):
        self.directory = directory
        self.accepted = 0

    def mark(self, phase, position, **detail):
        row = dict(utc_unix_s=time(), monotonic_s=perf_counter(), phase=phase, position=position,
                   accepted=self.accepted, **detail, **_kb_fields(Path("/proc/self/status"),
                   {"VmRSS","VmHWM","RssAnon","RssFile","VmSwap"}))
        write(self.directory/"phase.json", row)
        with (self.directory/"phases.jsonl").open("a") as file:
            file.write(json.dumps(row)+"\n")

    def around(self, function, phase, details=None):
        def wrapped(*args, **kwargs):
            self.mark(phase,"before")
            result = function(*args, **kwargs)
            self.mark(phase,"after", **(details(args,result) if details else {}))
            return result
        return wrapped

    def request_event(self, phase, step=None):
        if phase == "advance_complete":
            self.accepted = step
        self.mark(phase,"event",step=step)


def _mat(mat):
    return dict(size=list(mat.getSize()), mat_type=mat.getType(), **mat.getInfo())


def sparse_payload(matrix):
    """Describe the existing sparse buffers without copying or unpacking them."""
    return dict(shape=list(matrix.shape), nnz=matrix.nnz, format=matrix.format,
                scalar_dtype=matrix.data.dtype.name, index_dtype=matrix.indices.dtype.name,
                indptr_dtype=matrix.indptr.dtype.name,
                payload_bytes=sum(array.nbytes for array in (matrix.data,matrix.indices,matrix.indptr)))


def observed_projection_factor(factor, stages):
    """Wrap the existing SuperLU call at the already-built reduced CSC boundary."""
    def run(matrix,*args,**kwargs):
        stages.mark("projection_lu_factor","before",input_csc=sparse_payload(matrix))
        result = factor(matrix,*args,**kwargs)
        stages.mark("projection_lu_factor","after",factor_reported_nnz=result.nnz)
        return result
    return run


class KspObserver:
    """Delegate to the existing KSP, recording its unmodified lifecycle."""
    def __init__(self, ksp, stages):
        self.ksp = ksp
        self.stages = stages

    def __getattr__(self, attr):
        return getattr(self.ksp, attr)

    def setOperators(self, matrix, pc):
        self.stages.mark("preconditioner_operator","before",jacobian=_mat(matrix),preconditioner=_mat(pc),
                         separate_operators=matrix.handle!=pc.handle)
        self.ksp.setOperators(matrix,pc)
        self.stages.mark("preconditioner_operator","after")

    def setUp(self):
        self.stages.mark("ksp_setup","before")
        self.ksp.setUp()
        pc = self.ksp.getPC()
        factor = pc.getFactorMatrix()
        info = {str(i):factor.getMumpsInfog(i) for i in (16,17,18,19,21,22,29)}
        self.stages.mark("ksp_setup","after",mumps_infog=info,ksp=self.ksp.getType(),
                         pc=pc.getType(),factor_solver=pc.getFactorSolverType())

    def solve(self, rhs, answer):
        return self.stages.around(self.ksp.solve,"ksp_solve")(rhs,answer)


def worker(profile, directory, parent):
    if (os.getppid()!=parent or ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent):
        raise RuntimeError("worker has no live supervisor")
    stages = Phases(directory)
    stages.mark("python_initialized","event")
    cfg, digest = protocol()
    spec = cfg["profiles"][profile]
    resource.setrlimit(resource.RLIMIT_FSIZE,(spec["disk_cap_bytes"],resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
    stages.mark("fenicsx_petsc_import","before")
    import dolfinx
    from dolfinx import fem
    from dolfinx.fem import petsc
    import numpy as np
    from petsc4py import PETSc
    import scipy.sparse.linalg

    from physgraph.experiments import flow_m4_workload as workload, flow_nonlinear_wake as wake
    from physgraph.experiments.flow_cold_frames import NativeFrameSpool
    from physgraph.experiments.flow_n1_m3 import _runtime, _validate_steps
    from physgraph.fem.flow_operators import FlowOperators
    from physgraph.fem.nonlinear_wake import PreparedWakeStep
    from physgraph.fem import velocity_projection
    from physgraph.io.manifest import environment_manifest

    stages.mark("fenicsx_petsc_import","after")
    limits = _text(Path("/proc/self/limits"))
    smaps = _text(Path("/proc/self/smaps_rollup"))
    write(directory/"environment.json",dict(limits=limits,smaps_after_import=smaps,
          runtime=_runtime(), python=sys.version, petsc_int_bytes=np.dtype(PETSc.IntType).itemsize))
    original_setup = PreparedWakeStep.__init__
    original_request = workload._request

    def setup(solver,*args,**kwargs):
        stages.mark("solver_construct","before")
        original_setup(solver,*args,**kwargs)
        solver.ksp = KspObserver(solver.ksp,stages)
        stages.mark("solver_construct","after",oseen_template=_mat(solver.matrix),jacobian_template=_mat(solver.jacobian))

    def request(*args,**kwargs):
        return original_request(*args,**kwargs,memory_event=stages.request_event)

    def operator_data(args,_):
        ops = args[0]
        arrays = {name:v.nbytes for name,v in vars(ops).items() if isinstance(v,np.ndarray)}
        sparse = {name:sum(a.nbytes for a in (v.data,v.indices,v.indptr))
                  for name,v in vars(ops).items() if scipy.sparse.issparse(v)}
        return dict(retained_dense_bytes=arrays,retained_csr_bytes=sparse)

    job = dict(kind="profile",campaign=spec["campaign"],arm="N1",start=0,last=cfg["steps"],
               mesh_sha256=spec["mesh_sha256"],protocol_sha256=cfg["solver_protocol_sha256"],cap_s=spec["time_cap_s"])
    source = environment_manifest()
    if source["git_dirty"] is not False:
        raise ValueError("reproduce from a clean measurement revision")
    write(directory/"job.json",job | dict(audit_protocol_sha256=digest,
          revision=source["code_revision"], source_sha256=source["source_sha256"], profile=profile))
    with ExitStack() as scopes:
        patches = [(workload,"geometry","native_mesh",None), (dolfinx.mesh,"create_mesh","dolfinx_mesh",None),
                   (fem,"functionspace","function_space",None), (fem,"form","form_setup",None),
                   (petsc,"create_matrix","matrix_allocate",lambda args,r: {"matrix":_mat(r)}),
                   (petsc,"assemble_matrix","jacobian_assemble",None),
                   (PreparedWakeStep,"_read_residual","nonlinear_residual",None),
                   (FlowOperators,"__init__","diagnostic_fe_operators",operator_data),
                   (wake.CylinderLift,"__init__","field_observer_construct",None),
                   (FlowOperators,"saddle","projection_saddle",
                    lambda args,result: {"saddle_csr":sparse_payload(result)}),
                   (velocity_projection.PrescribedTraceVelocityProjection,"__init__",
                    "projection_construct",None),
                   (velocity_projection.PrescribedTraceVelocityProjection,"project","output_projection",None),
                   (wake.CylinderLift,"row","output_diagnostics",None),
                   (NativeFrameSpool,"append","output_spool",None), (wake,"_save","serialization",None)]
        for target,name,phase,detail in patches:
            scopes.enter_context(patch.object(target,name,stages.around(getattr(target,name),phase,detail)))
        scopes.enter_context(patch.object(velocity_projection,"splu",
                                                observed_projection_factor(velocity_projection.splu,stages)))
        scopes.enter_context(patch.object(PreparedWakeStep,"__init__",setup))
        scopes.enter_context(patch.object(workload,"_request",request))
        result = workload.integrate(job,directory,lambda *_args:None,perf_counter())
    if result["status"] == "completed":
        _validate_steps(result,job,spec["dt"])
    write(directory/"request.json",result | dict(source=source,audit_protocol_sha256=digest))
    stages.mark("shutdown","event",smaps=_text(Path("/proc/self/smaps_rollup")))
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(worker(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3])))
