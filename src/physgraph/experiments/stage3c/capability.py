"""Inspect the current allocation and exercise CUDA FP64 sparse operations."""
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter


def textfile(name):
    p = Path(name)
    return p.read_text().strip() if p.is_file() else None


def allocation():
    packages = {}
    for package in ("numpy","scipy","cupy-cuda12x","cupy","fastrlock","petsc4py","fenics-dolfinx","mpi4py"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    data = dict(python=platform.python_version(), kernel=platform.release(), arch=platform.machine(),
                affinity=sorted(os.sched_getaffinity(0)), packages=packages,
                cpu_quota=textfile("/sys/fs/cgroup/cpu.max"),
                ram_limit=textfile("/sys/fs/cgroup/memory.max"),
                cpu_model=next((s.split(":",1)[-1].strip() for s in (textfile("/proc/cpuinfo") or "").splitlines()
                                if s.startswith("model name")),None),
                host_ram=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE"),
                threads={k:os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
                scratch_free=shutil.disk_usage(".").free)
    try:
        from petsc4py import PETSc
        data["petsc"] = dict(version=PETSc.Sys.getVersion(), scalar=str(PETSc.ScalarType),
                             packages={k:PETSc.Sys.hasExternalPackage(k) for k in ("mumps","cuda","hip","kokkos")})
    except ImportError:
        data["petsc"] = None
    for name in ("dolfinx","mpi4py.MPI"):
        try:
            from importlib import import_module
            mod = import_module(name)
            data[name] = mod.Get_library_version() if name.endswith(".MPI") else mod.__version__
        except (ImportError,RuntimeError,OSError) as exc:
            data[name] = str(exc)
    return data


def probe():
    data = allocation()
    data["gpu_ready"] = False
    start = perf_counter()
    try:
        from .block import Backend, BlockSolve
        import numpy as np
        from scipy import sparse
        dev = Backend(True)
        cp = dev.xp
        gpu = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(gpu.id)
        free,total = gpu.mem_info
        data.update(gpu_name=props["name"].decode(), gpu_bus=gpu.pci_bus_id,
                    compute_capability=gpu.compute_capability, vram_total=total, vram_free=free,
                    driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion())
        if shutil.which("nvidia-smi"):
            proc = subprocess.run(["nvidia-smi","--query-gpu=uuid,name,driver_version","--format=csv,noheader"],
                                  capture_output=True,text=True,timeout=15)
            data["nvidia_smi"] = proc.stdout.strip()
        # Exercise every sparse primitive used by the block preconditioner.
        f = sparse.diags(np.arange(2.,42.),format="csr")
        g = sparse.eye(40,10,format="csr")
        a = sparse.bmat([[f,g],[g.T,None]],format="csr")
        solver = BlockSolve(a,40,dev)
        sample = cp.arange(1.,51.,dtype=cp.float64)
        ans = solver.a @ solver.apply(sample)
        dev.barrier()
        if not bool(cp.isfinite(ans).all()) or ans.dtype != cp.float64:
            raise RuntimeError("invalid FP64 sparse result")
        data.update(gpu_ready=True, sparse_type=type(solver.a).__module__,vector_type=type(ans).__module__,
                    factor_type=type(solver.factor).__module__,probe="FP64 CSR/SpMV and Schur triangular application")
    except Exception as exc:
        data["gpu_reason"] = f"{type(exc).__name__}: {exc}"
    if data["gpu_ready"]:
        # Linux resolves SONAME symlinks in maps. Capture the selected stack
        # in the receipt/reuse identity, including host-provided libraries.
        prefixes = ("libcuda", "libcublas", "libcusparse", "libcusolver", "libnv", "libcurand", "libcufft")
        data["cuda_loaded_libraries"] = sorted({
            row.split()[-1] for row in (textfile("/proc/self/maps") or "").splitlines()
            if Path(row.split()[-1]).name.startswith(prefixes)
        })
    data["probe_context_and_smoke_s"] = perf_counter()-start
    return data


class DeviceMemory:
    """Sample whole-device usage, including non-pool allocations, during a task."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.peak = None

    def __enter__(self):
        if self.enabled:
            import cupy as cp
            from threading import Event, Thread
            dev = cp.cuda.Device()
            self.stop = Event()
            def sample():
                with cp.cuda.Device(dev.id):
                    free,total = cp.cuda.runtime.memGetInfo()
                    self.peak = max(self.peak or 0, total-free)
            self.sample = sample
            sample()
            def watch():
                while not self.stop.wait(.05):
                    sample()
            self.thread = Thread(target=watch,daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        if self.enabled:
            self.stop.set()
            self.thread.join()
            self.sample()
