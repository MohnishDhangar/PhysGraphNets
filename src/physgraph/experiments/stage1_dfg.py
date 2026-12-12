"""Bounded DFG experiments using the frozen integrator and output projection."""
from functools import lru_cache
import json
from pathlib import Path
import platform
import os
import resource
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.experiments.flow_cold_frames import NativeFrameSpool, reference_frames
from physgraph.experiments.flow_m3_reference import frozen_settings
from physgraph.experiments.flow_m4_workload import geometry_record
from physgraph.experiments.flow_nonlinear_wake import _request
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256
from physgraph.profiling.stage3a_thread_time import ThreadTime


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def geometry(spec):
    if (type(spec['level']) is not int or spec['level'] < 1 or spec['dt'] not in (.005, .0025, .00125)
            or not 0 <= spec.get('start', 0) < spec['last'] <= round(8/spec['dt'])):
        raise ValueError('invalid DFG mesh level or physical-time window')
    case = CylinderFlowCase()
    variant = spec.get('mesh', 'original')
    if variant == 'original':
        mesh = cylinder_flow_mesh(case, spec['level'])
    else:
        from physgraph.experiments.flow_m4_workload import load_protocol
        from physgraph.mesh.cylinder_flow_remesh import cylinder_flow_remesh

        mesh = cylinder_flow_remesh(case, spec['level'], **load_protocol()[0]['remeshes'][variant])
    refinements = spec.get('refinements', 0)
    if type(refinements) is not int or not 0 <= refinements <= 2:
        raise ValueError('use zero to two controlled uniform refinements')
    if refinements:
        from physgraph.experiments.stage3b.geometry import refine

        for _ in range(refinements):
            mesh = refine(mesh)
    return SimpleNamespace(case=case, mesh=mesh, space=taylor_hood_space(mesh),
                           dt=spec['dt'], final=spec['last'], wake_ids=[round(5.5/spec['dt'])])


def _seal(paths):
    return {path.name: file_sha256(path) for path in paths}


@lru_cache(maxsize=1)
def _revision():
    return subprocess.check_output(
        ['git', '-C', str(Path(__file__).resolve().parents[3]), 'rev-parse', 'HEAD'], text=True).strip()


def _metadata(grid, started, phases):
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(python=platform.python_version(), rss_bytes=self_usage.ru_maxrss*1024,
                cpu_s=self_usage.ru_utime+self_usage.ru_stime, wall_s=perf_counter()-started,
                source=_revision(),
                experiment_sha256=file_sha256(Path(__file__)), mesh=geometry_record(grid),
                affinity=sorted(os.sched_getaffinity(0)),
                thread_env={name: os.environ.get(name) for name in
                            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                phases=phases)


def _spool(directory, grid, name, create=True):
    return NativeFrameSpool(directory/name, (len(grid.space.points), 2),
                            (len(grid.mesh.nodes),), create=create)


def _restore(grid, spec):
    path = Path(spec['history'])
    predecessors = spec['start'], spec['start']-1
    if file_sha256(path) != spec['history_sha256']:
        raise ValueError('history digest mismatch')
    if spec['history_kind'] == 'reference':
        frames = list(reference_frames(path, list(reversed(predecessors))))
        grid.u = {i: u for i, u, _ in frames}
        grid.p = {i: p for i, _, p in frames}
        return
    with np.load(path, allow_pickle=False) as data:
        if (int(data['step']) != spec['start'] or float(data['dt']) != grid.dt
                or str(data['arm']) != spec['arm']
                or str(data['mesh_sha256']) != mesh_fingerprint(grid.mesh)):
            raise ValueError('native checkpoint contract mismatch')
        grid.u = dict(zip(predecessors, (data['velocity'], data['older']), strict=True))
        grid.p = {spec['start']: data['pressure']}


def integrate(spec, directory, *, deferred, step_observer=None):
    started = perf_counter()
    _revision()
    grid = geometry(spec)
    phases = []

    def phase(name, step=None):
        if name not in ('advance_start', 'advance_complete') or step == spec['start']+1:
            phases.append(dict(name=name, step=step, elapsed_s=perf_counter()-started,
                               peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))

    phase('native_mesh_and_spaces')
    if spec['start']:
        _restore(grid, spec)
        phase('history_loaded')
    _, screen = frozen_settings()
    indices = list(range(spec['start']+1, spec['last']+1))
    raw = _spool(directory, grid, 'native')
    outputs = raw if deferred else _spool(directory, grid, 'projected')
    measurement = ThreadTime() if spec.get('thread_phase_accounting') else None
    summary = _request(grid, spec['arm'], spec['start'], spec['last'], indices, [], screen,
                       directory/'fields.npz', max_seconds=spec['wall_s'], frame_spool=outputs,
                       step_archive=None if deferred else raw, setup_start=started, memory_event=phase,
                       seeded_profile=bool(spec['start']), defer_profile_output=deferred,
                       step_observer=step_observer,
                       configure_solver=None if measurement is None else measurement.install)
    identity = dict(spec=spec, mode='integration' if deferred else 'integrated',
                    **_metadata(grid, started, phases))
    identity.update(summary=summary, native=_seal(raw.paths.values()))
    if measurement is not None:
        identity['phase_thread_time'] = measurement.rows
    if not deferred:
        identity.update(projected=_seal(outputs.paths.values()))
    write_json(directory/'integration.json', identity)
    return summary['status'] == 'completed'


def postprocess(spec, directory, *, projector_factory=PrescribedTraceVelocityProjection):
    started = perf_counter()
    # Capture provenance before allocating factors so a fork cannot inflate summed RSS.
    _revision()
    grid = geometry(spec)
    integrated = json.loads((directory/'integration.json').read_text())
    if (integrated['spec'] != spec or integrated['mode'] != 'integration'
            or integrated['summary']['status'] != 'completed'
            or integrated['mesh']['mesh_sha256'] != mesh_fingerprint(grid.mesh)):
        raise ValueError('incompatible integration manifest')
    indices = list(range(spec['start']+1, spec['last']+1))
    raw = _spool(directory, grid, 'native', create=False)
    if _seal(raw.paths.values()) != integrated['native']:
        raise ValueError('native spool digest mismatch')
    phases = []
    observer = CylinderLift(grid.space, grid.case)
    phases.append(dict(name='field_observer_ready', elapsed_s=perf_counter()-started,
                       peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    projector = projector_factory(observer.monitor.ops, np.concatenate(list(observer.monitor.fixed.values())))
    phases.append(dict(name='output_projection_ready', elapsed_s=perf_counter()-started,
                       peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    spool = _spool(directory, grid, 'projected')
    rows, traces = [], []
    timing = dict(projection_s=0., diagnostics_s=0., serialization_s=0.)
    iterations = []
    for (index, u, p), native in zip(raw.frames(indices), integrated['summary']['rows'], strict=True):
        time = index*grid.dt
        if native['time'] != time:
            raise ValueError('native chronology mismatch')
        tick = perf_counter()
        velocity = projector.project(u)
        timing['projection_s'] += perf_counter()-tick
        if hasattr(projector, 'iterations'):
            iterations.append(dict(step=index, iterations=projector.iterations,
                                   true_residual=projector.true_residual))
        tick = perf_counter()
        row, trace = observer.row(time, velocity, p)
        row['internal_weak_divergence'] = native['internal_weak_divergence']
        rows.append(row)
        traces.append(trace)
        timing['diagnostics_s'] += perf_counter()-tick
        tick = perf_counter()
        spool.append(velocity, p)
        timing['serialization_s'] += perf_counter()-tick
    _save(directory/'projected_fields.npz', times=np.asarray(indices)*grid.dt,
          theta=observer.theta, cylinder_pressure=np.asarray(traces),
          field_times=np.asarray([], dtype=float), velocity=np.asarray([]), pressure=np.asarray([]))
    write_json(directory/'postprocess.json', dict(projected=_seal(spool.paths.values()), rows=rows, timing=timing,
                                                  projection_iterations=iterations,
                                                  **_metadata(grid, started, phases)))
    return True


def compare(integrated, staged):
    first = json.loads((integrated/'integration.json').read_text())
    second = json.loads((staged/'integration.json').read_text())
    post = json.loads((staged/'postprocess.json').read_text())
    with np.load(integrated/'fields.npz', allow_pickle=False) as a, np.load(
            staged/'projected_fields.npz', allow_pickle=False) as b:
        arrays_match = set(a.files) == set(b.files) and all(np.array_equal(a[key], b[key]) for key in a.files)
    a = integrated/first['summary']['checkpoint']
    b = staged/second['summary']['checkpoint']
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        checkpoint_match = left.files == right.files and all(np.array_equal(left[k], right[k]) for k in left.files)
    return dict(native_match=first['native'] == second['native'], projected_match=first['projected'] == post['projected'],
                diagnostics_match=first['summary']['rows'] == post['rows'], arrays_match=arrays_match,
                checkpoint_match=checkpoint_match, integrated_peak_bytes=first['rss_bytes'],
                staged_peak_bytes=max(second['rss_bytes'], post['rss_bytes']))


def setup_only(spec, directory):
    """Construct the native solver without advancing or allocating output factors."""
    from physgraph.fem.nonlinear_wake import PreparedWakeStep

    started = perf_counter()
    _revision()
    directory.mkdir()
    grid = geometry(spec)
    solver = PreparedWakeStep(grid.mesh, grid.case, grid.dt, spec['arm'])
    u, p = solver.fields()
    if solver.step_number != 0 or np.any(u) or p is not None:
        raise ValueError('invalid cold solver setup')
    write_json(directory/'setup.json', dict(spec=spec, accepted_steps=0,
               initial_pressure_available=False, **_metadata(grid, started, [])))
    return True
