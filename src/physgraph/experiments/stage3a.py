"""Resource-bounded probes around the unchanged Stage 1 numerical workers."""
import json
import os
from pathlib import Path
import subprocess
import sys

from physgraph.experiments.stage1_dfg import _spool, geometry, write_json
from physgraph.experiments.flow_cold_frames import reference_frames
from physgraph.io.flow_archive import _save
from physgraph.profiling.flow_linear import file_sha256

BASE = Path(__file__).resolve().parents[3]
LEVEL8_SHA = '88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071'
REFERENCE_SHA = '18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2'


def physical_cpus():
    """Pick an allowed logical CPU from each actual SMT sibling set."""
    seen, cpus = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        siblings = path.read_text().strip()
        if siblings not in seen:
            seen.add(siblings)
            cpus.append(cpu)
    return cpus


def prepare_wake(reference, output):
    """Seal a two-state archive seed so I/O is outside matched solver timing."""
    from physgraph.experiments.flow_reference import mesh_fingerprint

    if file_sha256(reference) != REFERENCE_SHA:
        raise ValueError('expected the original level-16 release trajectory')
    output.mkdir(parents=True)
    spec = dict(level=16, dt=.005, start=1200, last=1224)
    grid = geometry(spec)
    [(_, older, _), (_, velocity, pressure)] = reference_frames(reference, [1199, 1200])
    _save(output/'wake_history.npz', velocity=velocity, older=older, pressure=pressure,
          step=1200, dt=.005, arm='N1', mesh_sha256=mesh_fingerprint(grid.mesh))
    write_json(output/'seed.json', dict(kind='archive-seeded', step=1200, reference_sha256=REFERENCE_SHA,
                                       history_sha256=file_sha256(output/'wake_history.npz')))


def launch(out, name, jobs, *, cap, seconds, disk, external=()):
    """Run one admitted worker group with the shared Stage 1 resource monitor."""
    out.mkdir(parents=True, exist_ok=True)
    configuration = out/f'{name}.json'
    if configuration.exists():
        raise FileExistsError(configuration)
    env = os.environ | {'PYTHONPATH': str(BASE/'src'), 'MPLBACKEND': 'Agg',
                        'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'UCX_TLS': 'self'}
    workers = [dict(cpus=cores, argv=list(map(str, argv)), env={'OMP_NUM_THREADS': str(threads),
                    'OMP_PLACES': 'cores', 'OMP_PROC_BIND': 'close'}) for cores, threads, argv in jobs]
    write_json(configuration, dict(limits=dict(rss_mib=cap, disk_mib=disk, wall_s=seconds), workers=workers,
                                   additional_output_dirs=list(map(str,external))))
    result = subprocess.run([sys.executable, BASE/'scripts/run_stage1_workers.py', configuration, out/name], env=env)
    return result.returncode


def dfg(out, name, spec, cores, *, cap, seconds, disk, mode='integration'):
    path = out/f'{name}-spec.json'
    out.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, spec)
    request = out/name/'request'
    cmd = [sys.executable, BASE/'scripts/run_stage1_dfg.py', mode, path, request]
    return launch(out, name, [(cores, len(cores), cmd)], cap=cap, seconds=seconds, disk=disk)


def trajectory_group(output, name, *, workers, threads, cap, seconds, disk, level, last):
    """Benchmark bounded groups of autonomous DFG diagnostic replicas."""
    cpus = physical_cpus()
    if (workers not in (1,2) or threads not in (1,2,4,6) or workers*threads > len(cpus)
            or level not in (8,16) or not 1 <= last <= 1600 or seconds <= 10):
        raise ValueError('invalid trajectory group or insufficient independent physical cores')
    spec = dict(level=level,dt=.005,last=last,start=0,arm='N1',wall_s=seconds-10)
    output.mkdir(parents=True,exist_ok=True)
    options = output/f'{name}-spec.json'
    if options.exists():
        raise FileExistsError(options)
    write_json(options,spec)
    groups = []
    for i in range(workers):
        cores = cpus[i*threads:(i+1)*threads]
        request = output/name/f'worker-{i}'/'request'
        command = [sys.executable,BASE/'scripts/run_stage1_dfg.py','integrated',options,request]
        groups.append((cores,threads,command))
    return launch(output,name,groups,cap=cap,seconds=seconds,disk=disk)


def score(request, ref, output, *, projected=False):
    """Use the locked DFG score on the complete same-time diagnostic window."""
    from physgraph.evaluation.flow_model_screen import ScreenChecks
    from physgraph.experiments.flow_m3_reference import frozen_settings

    provenance = json.loads((request/'integration.json').read_text())
    spec = provenance['spec']
    source_sha = file_sha256(ref)
    if spec['dt'] != .005 or source_sha != {8:LEVEL8_SHA,16:REFERENCE_SHA}.get(spec['level']):
        raise ValueError('score requires a matching immutable same-grid reference')
    indices = range(spec['start']+1, spec['last']+1)
    grid = geometry(spec)
    if provenance['summary']['status'] != 'completed':
        raise ValueError('completed worker required')
    _, config = frozen_settings()
    hashes = provenance['native']
    if projected:
        report = request/'postprocess.json'
        hashes = json.loads(report.read_text())['projected'] if report.exists() else provenance['projected']
    spool = _spool(request, grid, 'projected' if projected else 'native', create=False)
    if {p.name: file_sha256(p) for p in spool.paths.values()} != hashes:
        raise ValueError('field spool seal mismatch')
    result = ScoreAccumulator(grid, config)
    stride = round(config['sample_dt']/grid.dt)
    locked = {}
    for start, end in config['horizons']:
        first = round(start/grid.dt)+stride
        last = round(end/grid.dt)
        if first >= indices.start and last < indices.stop:
            locked[(start,end)] = (range(first,last+1,stride), ScoreAccumulator(grid,config))
    checker = ScreenChecks(grid.space, grid.case)
    for (i,u,p), (j,ur,pr) in zip(spool.frames(indices), reference_frames(ref, list(indices)), strict=True):
        if i != j:
            raise ValueError('unaligned physical times')
        t = i*grid.dt
        row, target = checker.check(u,p,t), checker.check(ur,pr,t)
        result.add(u,p,ur,pr,row,target)
        for times, accumulator in locked.values():
            if i in times:
                accumulator.add(u,p,ur,pr,row,target)
    report = result.summary()
    historical = [dict(start_s=start,end_s=end,score=accumulator.summary())
                  for (start,end),(_,accumulator) in locked.items()]
    write_json(output, dict(scope=spec, score=report, projected=projected, reference_sha256=source_sha,
                            historical_windows=historical))


def compare_requests(candidate, control, output, *, projected=False, coefficient_only=False):
    """Compare sealed same-mesh fields by integer physical time, including restart overlap."""
    import numpy as np
    from physgraph.evaluation.flow_model_screen import ScreenChecks
    from physgraph.experiments.flow_m3_reference import frozen_settings

    def frames(request):
        record = json.loads((request/'integration.json').read_text())
        spec = record['spec']
        if record['summary']['status'] != 'completed':
            raise ValueError('comparison requires complete native integration')
        grid = geometry(spec)
        kind = 'projected' if projected else 'native'
        report = request/'postprocess.json'
        seals = json.loads(report.read_text())[kind] if projected and report.exists() else record[kind]
        spool = _spool(request, grid, kind, create=False)
        if {p.name: file_sha256(p) for p in spool.paths.values()} != seals:
            raise ValueError('comparison spool seal mismatch')
        return grid, ((round(i*grid.dt*1e9),u,p)
                      for i,u,p in spool.frames(range(spec['start']+1,spec['last']+1)))

    grid, current = frames(candidate)
    other, reference = frames(control)
    if grid.mesh.nodes.shape != other.mesh.nodes.shape or not np.array_equal(
            grid.mesh.triangles, other.mesh.triangles) or not np.array_equal(grid.mesh.nodes,other.mesh.nodes):
        raise ValueError('comparison requires identical meshes')
    _, config = frozen_settings()
    result = None if coefficient_only else ScoreAccumulator(grid,config)
    checker = None if coefficient_only else ScreenChecks(grid.space,grid.case)
    left, right = next(current,None), next(reference,None)
    times, maximum = [], [0.,0.]
    while left is not None and right is not None:
        if left[0] < right[0]:
            left = next(current,None)
        elif left[0] > right[0]:
            right = next(reference,None)
        else:
            time, u, p = left
            _, ur, pr = right
            times.append(time/1e9)
            maximum = [max(float(np.max(np.abs(a-b))),value)
                       for (a,b),value in zip(((u,ur),(p,pr)),maximum,strict=True)]
            if result is not None:
                result.add(u,p,ur,pr,checker.check(u,p,times[-1]),checker.check(ur,pr,times[-1]))
            left, right = next(current,None), next(reference,None)
    if not times:
        raise ValueError('no common solved physical times')
    write_json(output, dict(times_s=times, max_abs_velocity=maximum[0], max_abs_pressure=maximum[1],
                           score=None if result is None else result.summary(), projected=projected))


class ScoreAccumulator:
    """Accumulate the frozen mass and observable RMS sums in bounded memory."""
    def __init__(self, grid, cfg):
        import numpy as np

        from physgraph.evaluation.cylinder_flow import published_comparison
        from physgraph.fem.flow_transfer import field_mass

        self.mass = [field_mass(grid.space, i) for i in (2,1)]
        ref = published_comparison({}, grid.case, 0.)['reference']
        self.scale = dict(drag=ref['max_drag'], lift=ref['max_lift'],
                          pressure_difference=abs(ref['final_pressure_difference']))
        self.fields = np.zeros((2,2))
        self.observe = dict.fromkeys(self.scale,0.)
        self.maxima = dict.fromkeys(('boundary_error','net_flux','weak_divergence'),0.)
        self.count = 0
        self.cfg = cfg

    def add(self,u,p,ur,pr,row,target):
        for k,(value,truth,mass) in enumerate(zip((u,p),(ur,pr),self.mass,strict=True)):
            delta = value-truth
            self.fields[k,0] += (delta*(mass@delta)).sum()
            self.fields[k,1] += (truth*(mass@truth)).sum()
        for k,scale in self.scale.items():
            self.observe[k] += ((row[k]-target[k])/scale)**2
        for k in self.maxima:
            self.maxima[k] = max(self.maxima[k],abs(row[k]))
        self.count += 1

    def summary(self):
        import math

        field = {k:math.sqrt(a/b) for k,(a,b) in zip(('velocity','pressure'),self.fields,strict=True)}
        obs = {k:math.sqrt(v/self.count) for k,v in self.observe.items()}
        checks = dict(fields=max(field.values()) <= self.cfg['field_error_limit'],
                      observables=max(obs.values()) <= self.cfg['observable_error_limit'],
                      boundary=self.maxima['boundary_error'] <= self.cfg['max_boundary_error'],
                      flux=self.maxima['net_flux'] <= self.cfg['max_flux'],
                      divergence=self.maxima['weak_divergence'] <= self.cfg['max_weak_divergence'])
        return dict(fields=field, observables=obs, maxima=self.maxima, checks=checks, accuracy_passed=all(checks.values()))
