"""Controlled heat refinement, independent comparisons and viewer fixtures."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.thermal import compare_levels, nodal_errors
from physgraph.fem.error import field_errors
from physgraph.fem.navier_stokes import solve_navier_stokes
from physgraph.fem.thermal import FlowVelocity, solve_thermal
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.io.thermal_archive import read_thermal_archive, thermal_archive_probe, write_thermal_archive
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.thermal_cases import (
    CHANNEL_LENGTH, CHANNEL_VISCOSITY, channel_force, channel_outlet_traction,
    channel_thermal, channel_velocity, heated_channel_mesh, manufactured_thermal, thermal_reference,
)
from physgraph.verification.thermal import verify_thermal
from physgraph.visualization.thermal import plot_thermal_archive


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def _peak_rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if platform.system() == 'Darwin' else 1024)


def _mesh_stats(mesh):
    p = mesh.nodes[mesh.triangles]
    edges = np.linalg.norm(p-np.roll(p, 1, axis=1), axis=2)
    twice_area = (p[:, 1, 0]-p[:, 0, 0])*(p[:, 2, 1]-p[:, 0, 1])-(p[:, 1, 1]-p[:, 0, 1])*(p[:, 2, 0]-p[:, 0, 0])
    return dict(vertices=len(mesh.nodes), triangles=len(mesh.triangles),
                h_min=float(edges.min()), h_max=float(edges.max()), minimum_area=float(twice_area.min()/2.))


def _channel_flow(mesh, dt, steps):
    return solve_navier_stokes(mesh, channel_force, channel_velocity,
        lambda points: channel_velocity(points, 0.), dt=dt, steps=steps,
        viscosity=CHANNEL_VISCOSITY, dirichlet_tags=('left', 'top', 'bottom'),
        tractions={'right': channel_outlet_traction}, viscous_form='laplacian',
        quadrature_order=4)


def _archive_probes(path, mesh, thermal, flow):
    meta, arrays = read_thermal_archive(path)
    probes = mesh.nodes[mesh.triangles[:5]].mean(axis=1)
    expected = thermal.temperature[-1, mesh.triangles[:5]].mean(axis=1)
    actual = thermal_archive_probe(meta, arrays, 'temperature', -1, probes)
    times_error = float(np.max(np.abs(arrays['temperature_time']-thermal.times)))
    values = dict(temperature=float(np.max(np.abs(actual-expected))), temperature_time=times_error)
    if flow is not None:
        cells = flow.space.cells[:5]
        phi = np.array([-1/9, -1/9, -1/9, 4/9, 4/9, 4/9])
        velocity = np.einsum('i,cid->cd', phi, flow.velocity[-1, cells])
        sampled = thermal_archive_probe(meta, arrays, 'velocity', -1, probes)
        pressure = flow.pressure[-1, mesh.triangles[:5]].mean(axis=1)
        p_sampled = thermal_archive_probe(meta, arrays, 'pressure', -1, probes)
        values.update(velocity=float(np.max(np.abs(sampled-velocity))),
                      pressure=float(np.max(np.abs(p_sampled-pressure))),
                      pressure_time=float(np.max(np.abs(arrays['pressure_time']-flow.times[1:]))))
    return values


def _run_case(row, order, provenance, output, reference):
    case, n, dt, steps = (row[key] for key in ('case', 'n', 'dt', 'steps'))
    mode = row.get('velocity')
    supg = row.get('supg', False)
    mesh = heated_channel_mesh(n) if case == 'channel' else tagged_unit_square_mesh(n)
    flow = None
    start = perf_counter()
    if case == 'channel':
        problem = channel_thermal()
        velocity = channel_velocity
        if mode == 'numerical':
            flow = _channel_flow(mesh, dt, steps)
            velocity = FlowVelocity(flow)
    else:
        problem, velocity = manufactured_thermal(case)
    velocity_seconds = perf_counter()-start
    thermal = solve_thermal(mesh, problem, dt=dt, steps=steps, quadrature_order=order, velocity=velocity, supg=supg)
    history = thermal.diagnostics
    result = dict(**row, **_mesh_stats(mesh), temperature_dofs=len(mesh.nodes),
        velocity_dofs=0 if flow is None else 2*len(flow.space.points),
        pressure_dofs=0 if flow is None else len(mesh.nodes),
        thermal_setup_seconds=thermal.setup_seconds, thermal_advance_seconds=thermal.advance_seconds,
        velocity_setup_and_solve_seconds=velocity_seconds, factorizations=thermal.factorizations,
        peak_process_rss_bytes=_peak_rss(), reference='not_requested',
        final_time=float(thermal.times[-1]),
        min_temperature=float(thermal.temperature.min()), max_temperature=float(thermal.temperature.max()),
        max_prescribed_error=max(d['prescribed_error'] for d in history),
        max_absolute_heat_balance=max(abs(d['heat_balance_defect']) for d in history),
        max_transport_form_difference=max(abs(d['transport_form_difference']) for d in history),
        max_free_residual=max(d['free_residual'] for d in history),
        max_peclet=max(d['peclet_max'] for d in history), median_step_peclet=float(np.median(
            [d['peclet_p50'] for d in history])),
        final_top_outward_gradient=history[-1]['outward_conductive_gradient'].get('top', 0.),
        final_top_outward_reaction=history[-1]['outward_dirichlet_reaction'].get('top', 0.))
    if case != 'channel':
        result['analytic'] = field_errors(mesh, thermal.temperature[-1], thermal_reference(case, thermal.times[-1]))
    else:
        upper = 300+10*thermal.times/(.1+thermal.times)
        result['undershoot'] = float(max(0., 300-thermal.temperature.min()))
        result['overshoot'] = float(max(0., (thermal.temperature-upper[:, None]).max()))
        if flow is not None:
            result['flow_max_abs_velocity_error'] = max(float(np.max(np.abs(u-channel_velocity(flow.space.points, t))))
                for t, u in zip(flow.times, flow.velocity))
            p = 8*CHANNEL_VISCOSITY*.8*(1+.25*np.sin(flow.times[-1]))*(CHANNEL_LENGTH-mesh.nodes[:, 0])
            result['flow_final_max_abs_pressure_error'] = float(np.max(np.abs(p-flow.pressure[-1])))
            result['flow_max_weak_divergence'] = max(d["weak_divergence_residual"] for d in flow.diagnostics)
    _json(output/'history.json', [dict(time=t, **d) for t, d in zip(thermal.times[1:], history)])
    if reference:
        start = perf_counter()
        external, fluxes = verify_thermal(mesh, case, dt=dt, steps=steps, flow=velocity if flow else None, supg=supg)
        result.update(reference='fenicsx', reference_seconds=perf_counter()-start,
            reference_max_nodal_error=float(np.max(np.abs(thermal.temperature-external))),
            reference_final=nodal_errors(mesh, thermal.temperature[-1], external[-1]),
            reference_max_flux_error=max(abs(d[key][tag]-external_step[key][tag])
                for d, external_step in zip(history, fluxes)
                for key in ('outward_advective', 'outward_conductive_gradient') for tag in external_step[key]),
            reference_max_reaction_error=max(abs(sum(d['outward_dirichlet_reaction'].values())
                -ext['total_dirichlet_reaction']) for d, ext in zip(history, fluxes)))
    if case == 'channel':
        archive = output/'trajectory'
        write_thermal_archive(archive, mesh, thermal, flow, {**provenance, 'run': row,
            'flow_velocity_order': 2 if flow else None, 'thermal_scheme': 'backward_euler', 'supg': supg})
        result['archive_probe_max_abs_errors'] = _archive_probes(archive, mesh, thermal, flow)
    _json(output/'result.json', result)
    return result, mesh, thermal


def _max_shared_comparison(coarse, fine):
    rc, mc, tc = coarse
    rf, mf, tf = fine
    samples = []
    if not np.isclose(tc.times[-1], tf.times[-1], rtol=0., atol=1e-12):
        raise ValueError('refinement levels must end at the same physical time')
    for i, t in enumerate(tc.times[1:], 1):
        j = np.argmin(abs(tf.times-t))
        if not np.isclose(tf.times[j], t, rtol=0., atol=1e-12):
            raise ValueError('refinement levels must share all coarser physical times')
        samples.append(dict(time=t, **compare_levels(
            mc, mf, tc.temperature[i], tf.temperature[j], prescribed_tags=('left', 'bottom', 'top'))))
    return dict(coarse=rc['id'], fine=rf['id'], samples=samples,
                maximum_l2=max(s['direct']['l2'] for s in samples),
                maximum_h1=max(s['direct']['h1'] for s in samples),
                maximum_near_wall_l2=max(s['near_wall_l2'] for s in samples),
                maximum_prescribed_transfer_error=max(s['prescribed_transfer_error'] for s in samples),
                maximum_top_reaction=max(abs(tc.diagnostics[i-1]['outward_dirichlet_reaction']['top']
                    -tf.diagnostics[np.argmin(abs(tf.times-t))-1]['outward_dirichlet_reaction']['top'])
                    for i, t in enumerate(tc.times[1:], 1)))


def _assess(rows, comparisons, gates):
    checks = {}
    for run, _, _ in rows.values():
        checks[run['id']] = dict(
            boundary=run['max_prescribed_error'] <= gates['absolute_boundary'],
            heat_balance=run['max_absolute_heat_balance'] <= gates['absolute_heat_balance'],
            positive_cells=run['minimum_area'] > 0,
            independent_field=run.get('reference_max_nodal_error', float('inf')) <= gates['reference_nodal'],
            independent_flux=max(run.get('reference_max_flux_error', float('inf')),
                                 run.get('reference_max_reaction_error', float('inf'))) <= gates['reference_flux'])
        if run['case'] == 'channel':
            checks[run['id']]['temperature_bounds'] = max(run['undershoot'], run['overshoot']) <= gates['temperature_bound_error']
            if run.get('fine_space'):
                checks[run['id']]['fine_temperature_bounds'] = max(run['undershoot'], run['overshoot']) <= gates['fine_temperature_bound_error']
            checks[run['id']]['archive'] = max(run['archive_probe_max_abs_errors'].values()) <= gates['archive_probe']
            if run.get('velocity') == 'numerical':
                checks[run['id']]['flow_divergence'] = run['flow_max_weak_divergence'] <= gates['flow_weak_divergence']
    for case in ('diffusion', 'advection', 'temporal'):
        ladder = sorted([r for r, _, _ in rows.values() if r['case'] == case], key=lambda r: (r['n'], -r['dt']))
        if len(ladder) < 3:
            checks[case+'_order'] = {'complete': False}
            continue
        def rate(metric):
            previous, finest = ladder[-2:]
            return float(np.log2(previous['analytic'][metric]/finest['analytic'][metric]))
        if case == 'temporal':
            checks[case+'_order'] = dict(l2=rate('absolute_l2') >= gates['minimum_time_order'])
        else:
            checks[case+'_order'] = dict(l2=rate('absolute_l2') >= gates['minimum_space_l2_order'],
                                      h1=rate('absolute_h1_seminorm') >= gates['minimum_space_h1_order'])
    mixed = [r for r, _, _ in rows.values() if r['case'] == 'mixed']
    checks['mixed_patch'] = {'l2': bool(mixed) and all(r['analytic']['absolute_l2'] <= gates['mixed_l2'] for r in mixed)}
    for name in ('channel_space', 'channel_time', 'control_space'):
        pairs = comparisons.get(name, [])
        contains_both = len(pairs) == 2
        checks[name] = dict(complete=contains_both)
        if contains_both:
            first, last = pairs
            checks[name].update(l2=last['maximum_l2'] <= gates[name+'_l2'],
                top_flux=last['maximum_top_reaction'] <= gates[name+'_top_flux'],
                decreasing_l2=last['maximum_l2'] < first['maximum_l2'],
                transferred_trace=max(p['maximum_prescribed_transfer_error'] for p in pairs) <= gates['absolute_boundary'])
    checks['supg_comparison'] = {'complete': all(len(comparisons.get(key, [])) == 1
        for key in ('coarse_plain_to_fine', 'coarse_supg_to_fine'))}
    return checks


def run_thermal_study(config_path, output, *, pilot=False):
    config_path, output = Path(config_path), Path(output)
    raw = config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    config = json.loads(raw)
    if not pilot:
        expected = config_path.with_suffix('.sha256').read_text().split()[0]
        if digest != expected or not config.get('criteria'):
            raise ValueError('pinned thermal study config checksum or criteria are invalid')
    env = environment_manifest()
    if env['git_dirty'] is not False or not env['code_revision']:
        raise ValueError('thermal studies require a clean committed checkout')
    if len(set(r['id'] for r in config['runs'])) != len(config['runs']):
        raise ValueError('thermal run identifiers must be unique')
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    import dolfinx
    import ufl
    from petsc4py import PETSc

    source = dict(code_revision=env['code_revision'], source_sha256=env['source_sha256'],
                  config_sha256=digest, python=env['python'])
    rows, failures = {}, {}
    for run in config['runs']:
        path = output/run['id']
        path.mkdir()
        try:
            rows[run['id']] = _run_case(run, config['quadrature_order'], source, path, reference=True)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            failures[run['id']] = str(exc)
            _json(path/'failure.json', {'case': run, 'error': str(exc)})
            print(f"{run['id']}: ERROR {exc}", flush=True)
            continue
        result = rows[run['id']][0]
        print(f"{run['id']}: {result['triangles']} triangles, maximum heat imbalance "
              f"{result['max_absolute_heat_balance']:.3e} W/m, independent temperature difference "
              f"{result['reference_max_nodal_error']:.3e} K", flush=True)
    comparisons = {}
    for name, ladder in config.get('comparisons', {}).items():
        try:
            comparisons[name] = [_max_shared_comparison(rows[a], rows[b]) for a, b in zip(ladder, ladder[1:])
                                 if a in rows and b in rows]
        except ValueError as exc:
            failures[name] = str(exc)
    checks = {} if pilot else _assess(rows, comparisons, config['criteria'])
    status = 'pass' if not failures and all(all(cell.values()) for cell in checks.values()) else 'failed'
    if pilot and status == 'pass':
        status = 'pilot_completed'
    results = [value[0] for value in rows.values()]
    if results:
        scalar_keys = sorted({key for run in results for key, value in run.items() if not isinstance(value, dict)})
        with (output/'runs.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, scalar_keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
    showcase = config.get('showcase')
    if showcase and all(name in rows for name in showcase):
        plot_thermal_archive(*(output/name/'trajectory' for name in showcase), output/'heated_channel.png')
    manifest = write_manifest(output/'manifest.json', {**config, 'config_sha256': digest}, dict(
        status=status, runs=results, failures=failures, checks=checks, comparisons=comparisons,
        peak_process_rss_bytes=_peak_rss(), rss_scope='cumulative process high-water mark',
        cpu=next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                  if line.startswith('model name')), platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),
        threads={key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'UCX_TLS')},
        dolfinx=dolfinx.__version__, ufl=ufl.__version__, petsc=list(PETSc.Sys.getVersion())),
        perf_counter()-start)
    files = sorted(path for path in output.rglob('*') if path.is_file())
    (output/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output)}\n' for path in files))
    return manifest
