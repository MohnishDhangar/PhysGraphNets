"""Memory-bounded evidence replay for the Stage 1 DFG intake."""
from hashlib import sha256
import json
import zipfile

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen
from physgraph.experiments.flow_cold_frames import reference_frames
from physgraph.experiments.flow_m3_reference import frozen_settings
from physgraph.experiments.stage1_dfg import geometry
from physgraph.fem.flow_transfer import field_mass
from physgraph.profiling.flow_linear import file_sha256, iter_array_frames


def _relative(mass, actual, expected):
    difference = actual-expected
    return float(np.sqrt(np.sum(difference*(mass@difference))/np.sum(expected*(mass@expected))))


def rescore_candidate(candidate, reference):
    _, config = frozen_settings()
    dt = .005
    grid = geometry(dict(level=16, dt=dt, last=1600))
    monitor = ScreenChecks(grid.space, grid.case)
    mu, mp = (field_mass(grid.space, degree) for degree in (2, 1))
    with np.load(candidate, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        steps = data['sample_steps'].tolist()
    if (steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != 1600
            or meta['dt'] != dt or meta['level'] != 16 or meta['steps_requested'] != 1600
            or meta['arm'] != 'N1' or not meta['no_reference_inputs']
            or meta['mesh_sha256'] != sha256(grid.mesh.nodes.tobytes()+grid.mesh.triangles.tobytes()).hexdigest()):
        raise ValueError('candidate metadata or coverage differs')
    with zipfile.ZipFile(candidate) as archive, archive.open('sample_p.npy') as pressure:
        if np.lib.format.read_magic(pressure) != (1, 0):
            raise ValueError('unexpected candidate NPY version')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(pressure)
        if fortran or dtype != np.float64 or shape != (len(steps), len(grid.mesh.nodes)):
            raise ValueError('unexpected candidate pressure layout')
        if not np.isnan(np.frombuffer(pressure.read(shape[1]*8), dtype=dtype)).all():
            raise ValueError('rest state must omit physical pressure')
    if np.any(next(iter_array_frames(candidate, 'sample_u', [0]))[1]):
        raise ValueError('initial velocity is not at rest')
    a = iter_array_frames(candidate, 'sample_u', range(1, len(steps)))
    b = iter_array_frames(candidate, 'sample_p', range(1, len(steps)))
    locked = [[round(t/dt)+4*i for i in range(1, 9)] for t, _ in config['horizons']]
    records, selected = [], {}
    for (step, ur, pr), (_, u), (_, p) in zip(reference_frames(reference, steps[1:]), a, b, strict=True):
        time = step*dt
        actual, expected = monitor.check(u, p, time), monitor.check(ur, pr, time)
        records.append(dict(step=step, time_s=time, velocity_fe=_relative(mu, u, ur),
                            pressure_fe=_relative(mp, p, pr), actual=actual, reference=expected))
        if any(step in ids for ids in locked):
            selected[step] = u, p, ur, pr, actual, expected
    scores = {}
    for name, ids in zip(('startup', 'wake'), locked, strict=True):
        u, p, ur, pr, actual, expected = zip(*(selected[i] for i in ids), strict=True)
        scores[name] = score_screen(grid.space, grid.case,
                                    dict(velocity=np.stack(u), pressure=np.stack(p)),
                                    dict(velocity=np.stack(ur), pressure=np.stack(pr)), actual, expected, config)
    return dict(candidate_sha256=file_sha256(candidate), reference_sha256=file_sha256(reference), metadata=meta,
                locked_sample_scores=scores, complete_dense_phase_coverage=False, samples=records)


def ngsolve_checkpoint(checkpoint, reference, producer):
    with np.load(checkpoint, allow_pickle=False) as data:
        if 'contract' not in data:
            return dict(checkpoint_sha256=file_sha256(checkpoint), method='experimental two corrections',
                        step=int(data['last_step']), corrections=int(data['corrections']),
                        sampled_steps=data['ids'].tolist(),
                        arrays={key: list(data[key].shape) for key in data.files})
        contract = json.loads(str(data['contract']))
        rows = json.loads(str(data['rows']))
        steps = list(range(1, contract['completed_step']+1))
        if (steps != [row['step'] for row in rows] or contract['arm'] != 'full_newton'
                or file_sha256(producer) != contract['experiment_sha256']
                or file_sha256(reference) != contract['reference_sha256']):
            raise ValueError('checkpoint history, producer or reference identity mismatch')
        if any(not np.isfinite(data[key]).all() for key in ('state', 'previous', 'older')):
            raise ValueError('nonfinite checkpoint coefficients')
        lengths = {key: int(data[key].size) for key in ('state', 'previous', 'older')}
        if lengths != dict(state=67539, previous=59888, older=59888) or not np.array_equal(
                data['state'][:59888], data['previous']):
            raise ValueError('checkpoint state and BDF2 histories disagree')
    with np.load(reference, allow_pickle=False) as source:
        nodes = source['nodes']
        probes = [int(np.argmin(np.linalg.norm(nodes-point, axis=1))) for point in ((.15, .2), (.25, .2))]
    expected_times = np.asarray(steps)*contract['dt']
    if not np.array_equal(expected_times, [row['time'] for row in rows]):
        raise ValueError('checkpoint time history mismatch')
    errors = np.array([rows[i]['pressure_difference']-(p[probes[0]]-p[probes[1]])
                       for i, p in iter_array_frames(reference, 'pressure', range(len(rows)))])
    return dict(checkpoint_sha256=file_sha256(checkpoint), contract=contract, arrays=lengths,
                signed_pressure_history_rms=float(np.sqrt(np.mean(errors**2))),
                signed_pressure_history_max=float(np.max(np.abs(errors))),
                maximum_nonlinear_residual=max(row['residual_after_newton'] for row in rows),
                runtime_s=sum(row['seconds'] for row in rows))


def score_saved_fields(candidate, reference, *, level=16):
    """Recompute the frozen FE comparison for exactly the saved sample times."""
    _, config = frozen_settings()
    grid = geometry(dict(level=level, dt=.005, last=1600))
    with np.load(candidate, allow_pickle=False) as data:
        times = data['times']
        fields = {name: data[name] for name in ('velocity', 'pressure')}
    indices = [int(round(time/grid.dt)) for time in times]
    if not np.allclose(times, np.array(indices)*grid.dt, rtol=0., atol=1e-14):
        raise ValueError('candidate does not lie on the locked physical-time grid')
    if any(not np.isfinite(field).all() for field in fields.values()):
        raise ValueError('nonfinite native sample')
    truth = list(reference_frames(reference, indices))
    expected = dict(velocity=np.stack([row[1] for row in truth]), pressure=np.stack([row[2] for row in truth]))
    checks = ScreenChecks(grid.space, grid.case)
    actual_rows, expected_rows = ([checks.check(u, p, t) for u, p, t in
                                   zip(pair['velocity'], pair['pressure'], times, strict=True)]
                                  for pair in (fields, expected))
    return dict(candidate_sha256=file_sha256(candidate), reference_sha256=file_sha256(reference),
                times_s=times.tolist(), results=score_screen(grid.space, grid.case, fields, expected,
                                                             actual_rows, expected_rows, config),
                actual=actual_rows, reference=expected_rows)


def precision_audit(candidate):
    """Quantify a float32 view against the exact native float64 parent."""
    _, config = frozen_settings()
    dt = .005
    grid = geometry(dict(level=16, dt=dt, last=1600))
    checks = ScreenChecks(grid.space, grid.case)
    with np.load(candidate, allow_pickle=False) as data:
        steps = data['sample_steps'].tolist()
    records = {}
    for name, requested in dict(startup=range(4,33,4), wake=range(1204,1233,4), late=range(1572,1601,4)).items():
        indices = [steps.index(i) for i in requested]
        u = np.stack([value for _, value in iter_array_frames(candidate, 'sample_u', indices)])
        p = np.stack([value for _, value in iter_array_frames(candidate, 'sample_p', indices)])
        times = np.asarray(list(requested))*dt
        expanded_u = u.astype(np.float32).astype(np.float64)
        expanded_p = p.astype(np.float32).astype(np.float64)
        before = [checks.check(a,b,t) for a,b,t in zip(expanded_u,expanded_p,times,strict=True)]
        for at, time in enumerate(times):
            for tag, indices in checks.fixed.items():
                expanded_u[at,indices] = grid.case.boundary_velocity[tag](grid.space.points[indices],time)
        after = [checks.check(a,b,t) for a,b,t in zip(expanded_u,expanded_p,times,strict=True)]
        reference_rows = [checks.check(a,b,t) for a,b,t in zip(u,p,times,strict=True)]
        records[name] = dict(raw_cast_max_trace=max(row['boundary_error'] for row in before),
                             corrected_trace_score=score_screen(grid.space, grid.case,
                               dict(velocity=expanded_u, pressure=expanded_p),
                               dict(velocity=u, pressure=p), after, reference_rows, config))
    return dict(parent_sha256=file_sha256(candidate), status='diagnostic round-trip only', windows=records)
