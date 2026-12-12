"""Shared numerical invariants and environment evidence."""
import importlib.metadata as meta
import os
import platform
import resource
import shutil
import sys
from pathlib import Path

import numpy as np
from physgraph.experiments.stage3b.seals import digest, publish, read
from physgraph.teacher.case import identity

ARCHIVE = '7ee94921f5f90c821146111fa70cbc5f5a5368f901b84b2830985f5eca247e70'
PARENTS = {'F32':'b21ef5e5f1d3188b5d25766029ee14e4329e52581de3525afbd1d52101a297eb',
           'R32':'f23f12b07566fdab945881f28328cc49880cb26fd2094fa807d6d5c3dbcc3c82'}
PHYSICS = '049e3d9ab08ecaec4b169b6058dd019a3f9c0ea2c4bfecc6a9de2d243d379dc0'
PROBES = ('uy035','uy050','uy070')
DT = .00125
STEPS = 6400
STRIDE = 32
LIMITS = dict(trace=1e-12, signed_net_flux=1e-10, weak_divergence=1e-9)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def runtime():
    result = dict(python=platform.python_version())
    for name in ('numpy','scipy','matplotlib','fenics-dolfinx','fenics-ffcx',
                 'fenics-basix','petsc4py','mpi4py','ngsolve'):
        try:
            result[name] = meta.version(name)
        except meta.PackageNotFoundError:
            result[name] = None
    return result


def resources():
    cpu = [dict(line.split(': ',1) for line in block.splitlines() if ': ' in line)
           for block in Path('/proc/cpuinfo').read_text().strip().split('\n\n')]
    cpu = [{k.strip():v for k,v in c.items()} for c in cpu]
    cg = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().split('::')[-1].strip().lstrip('/')
    limits = {}
    for name in ('cpu.max','memory.max'):
        limits[name] = [(p/name).read_text().strip() for p in (cg,*cg.parents) if (p/name).is_file()]
    mem = {k:int(v.split()[0]) for k,v in (line.split(':') for line in Path('/proc/meminfo').read_text().splitlines())
           if k in ('MemTotal','MemAvailable','SwapTotal','SwapFree')}
    lib = Path(sys.prefix)/'lib'
    return dict(versions=runtime(), os=platform.system()+' '+platform.release(),
                cpu=cpu[0].get('model name'), logical=len(cpu),
                physical=len({(c.get('physical id'),c.get('core id')) for c in cpu}),
                affinity=sorted(os.sched_getaffinity(0)), limits=limits, memory_KiB=mem,
                disk_free_bytes=shutil.disk_usage('.').free, peak_KiB=resource.getrusage(0).ru_maxrss,
                threading={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS',
                          'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS')},
                libraries={k:(lib/k).resolve().name for k in ('libblas.so','liblapack.so','libpetsc.so')})


def fields_ok(d, data):
    for key, shape in [('velocity',d.space.points.shape),('older',d.space.points.shape),
                       ('pressure',(len(d.mesh.nodes),))]:
        a = data[key]
        require(a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all(),
                'invalid authoritative '+key)


def integrity(metrics):
    for k,v in LIMITS.items():
        require(abs(metrics[k]) <= v, 'teacher integrity failure '+k)


def check_steps(rows, start, end, dt):
    require(len(rows)==end-start, 'step coverage')
    for i,r in enumerate(rows,start+1):
        require(r['step']==i and r['time']==i*dt and r['status']=='accepted'
                and r['linear_status'][-1]=='accepted' and np.isfinite(r['nonlinear_residual']),
                f'bad solver step {i}')


def check_dense(rows, start, end, dt, probes=True):
    expected = range(max(start+1,round(5.5/dt)),end+1)
    require(len(rows)==len(expected), 'dense coverage')
    for i,r in zip(expected,rows,strict=True):
        require(r['step']==i and r['time']==i*dt and
                abs(r['pressure_lift']+r['viscous_lift']-r['lift'])<2e-13 and
                (not probes or np.isfinite([r[k] for k in PROBES]).all()), 'bad dense sample')
