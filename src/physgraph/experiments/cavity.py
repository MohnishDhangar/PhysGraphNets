"""Pinned CPU de Vahl Davis cavity qualification."""
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.cavity import cavity_observables, field_rate
from physgraph.fem.assembly import assemble
from physgraph.fem.boussinesq import solve_boussinesq
from physgraph.fem.flow_operators import FlowOperators
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.base import EllipticProblem
from physgraph.physics.boundary import BoundaryConditions
from physgraph.physics.cavity import SideHeatedCavity
from physgraph.verification.boussinesq import boussinesq_reference, reference_errors
from physgraph.visualization.cavity import plot_cavity


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def _case(row, config, case, output):
    mesh = tagged_unit_square_mesh(row['n'])
    result = solve_boussinesq(mesh, case.problem(), dt=row['dt'], steps=row['steps'],
                             quadrature_order=config['quadrature_order'])
    flow, heat = result.flow, result.thermal
    vertices = mesh.nodes[mesh.triangles]
    a, b = np.moveaxis(vertices[:, 1:]-vertices[:, :1], 1, 0)
    twice_area = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    metrics = dict(**row, triangles=len(mesh.triangles), vertices=len(mesh.nodes),
        velocity_dofs=2*len(flow.space.points), final_time=float(heat.times[-1]),
        minimum_triangle_area=float(.5*np.min(twice_area)),
        max_heat_balance=max(abs(d['heat_balance_defect']) for d in heat.diagnostics),
        max_momentum_balance=max(d['algebraic_force_balance'] for d in flow.diagnostics),
        max_weak_divergence=max(d['weak_divergence_residual'] for d in flow.diagnostics),
        max_net_wall_flux=max(abs(d['boundary_flux']) for d in flow.diagnostics),
        max_pressure_mean=max(abs(d['pressure_mean']) for d in flow.diagnostics),
        max_boundary_error=max(max(d['max_boundary_error'] for d in flow.diagnostics),
                               max(d['prescribed_error'] for d in heat.diagnostics)),
        min_temperature=float(heat.temperature.min()), max_temperature=float(heat.temperature.max()),
        final_rate=field_rate(result), observables=cavity_observables(result),
        setup_seconds=heat.setup_seconds, advance_seconds=heat.advance_seconds)
    if row.get('external'):
        start = perf_counter()
        external = boussinesq_reference(mesh, case, row['dt'], row['steps'])
        metrics.update(external=reference_errors(result, external), external_seconds=perf_counter()-start)
    _json(output/'metrics.json', metrics)
    _json(output/'history.json', dict(flow=flow.diagnostics, thermal=heat.diagnostics))
    np.savez_compressed(output/'trajectory.npz', nodes=mesh.nodes, cells=mesh.triangles,
        boundary_edges=mesh.boundary_edges, boundary_tags=mesh.boundary_edge_tags,
        p2_nodes=flow.space.points, p2_cells=flow.space.cells, velocity=flow.velocity,
        temperature=heat.temperature, pressure=flow.pressure, times=heat.times,
        pressure_times=flow.times[1:], coordinate_scale='L', time_scale='L^2/alpha',
        velocity_scale='alpha/L', temperature_scale='wall temperature difference', pressure_gauge='mean_zero',
        p2_order='vertices then edge (0,1), (1,2), (2,0)')
    return metrics, result


def _history_differences(coarse, fine, mass_u, mass_t):
    # Study meshes are identical in this ladder. Match solved times exactly up to roundoff.
    tc, tf = coarse.thermal.times, fine.thermal.times
    if not np.isclose(tc[-1], tf[-1], rtol=0., atol=1e-12):
        raise ValueError('cavity time ladders require equal horizons')
    rows = []
    for i, t in enumerate(tc[1:], 1):
        j = int(np.argmin(np.abs(tf-t)))
        if not np.isclose(tf[j], t, rtol=0., atol=1e-12):
            raise ValueError('cavity time ladders require nested physical timestamps')
        u = coarse.flow.velocity[i]-fine.flow.velocity[j]
        temp = coarse.thermal.temperature[i]-fine.thermal.temperature[j]
        rows.append(dict(time=float(t), velocity_l2=float(np.sqrt(np.sum(u*(mass_u@u)))),
                         temperature_l2=float(np.sqrt(temp@(mass_t@temp)))))
    return dict(velocity_l2=max(d['velocity_l2'] for d in rows),
                temperature_l2=max(d['temperature_l2'] for d in rows), shared_times=rows)


def _relative_observables(row, reference):
    observables = row['observables']
    return {name: abs(observables[name]-value)/abs(value) for name, value in reference.items()}


def _assess(config, rows):
    limits = config['criteria']
    reference = config['reference']
    checks = {}
    for name, (row, _) in rows.items():
        checks[name] = dict(boundary=row['max_boundary_error'] <= limits['boundary'],
            heat_balance=row['max_heat_balance'] <= limits['balance'],
            momentum_balance=row['max_momentum_balance'] <= limits['balance'],
            continuity=max(row['max_weak_divergence'], row['max_net_wall_flux']) <= limits['continuity'],
            pressure_mean=row['max_pressure_mean'] <= limits['continuity'],
            steady_velocity=row['final_rate']['velocity'] <= limits['steady_velocity'],
            steady_temperature=row['final_rate']['temperature'] <= limits['steady_temperature'],
            positive_geometry=row['minimum_triangle_area'] > 0.,
            temperature_bounds=(row['min_temperature'] >= -limits['bound_slack']
                                and row['max_temperature'] <= 1+limits['bound_slack']))
    finest = config['time_ladder'][-1]
    checks['published'] = {'complete': finest in rows}
    checks['independent'] = {'complete': finest in rows and 'external' in rows[finest][0]}
    if finest in rows:
        values = rows[finest][0]
        for name, error in _relative_observables(values, reference).items():
            if name in ('u_y', 'v_x'):
                checks['published'][name] = error*abs(reference[name]) <= limits['published_location']
            else:
                checks['published'][name] = error <= limits['published_relative']
        obs = values['observables']
        checks['published']['gradient_reaction_gap'] = max(
            abs(obs[f'nu_{wall}_gradient']-obs[f'nu_{wall}_reaction']) for wall in ('hot', 'cold')
        ) <= limits['wall_gradient_reaction_gap']
        checks['published']['wall_heat_balance'] = abs(obs['nu_hot_reaction']-obs['nu_cold_reaction']) <= limits['balance']
    if checks['independent']['complete']:
        checks['independent'].update({field: value <= limits['independent_coefficient']
                                      for field, value in rows[finest][0]['external'].items()})

    space, time = config['space_ladder'], config['time_ladder']
    checks['space'] = {'complete': all(name in rows for name in space)}
    checks['time'] = {'complete': all(name in rows for name in time)}
    spatial, temporal = [], []
    if checks['space']['complete']:
        names = ('u_max', 'v_max', 'nu_domain', 'nu_midplane', 'nu_hot_gradient', 'nu_cold_gradient')
        for a, b in zip(space, space[1:]):
            before, after = (rows[label][0]['observables'] for label in (a, b))
            spatial.append(dict(coarse=a, fine=b, relative={name: abs(before[name]-after[name])/abs(reference[name])
                                                           for name in names}))
        for name in names:
            checks['space'][name] = spatial[-1]['relative'][name] <= limits['space_relative']
        for name in ('nu_hot_gradient', 'nu_cold_gradient'):
            checks['space'][name+'_decreasing'] = spatial[-1]['relative'][name] < spatial[0]['relative'][name]
    if checks['time']['complete']:
        flow = rows[finest][1].flow
        mass_u = FlowOperators(flow.space, flow.viscosity, config['quadrature_order']).mass_scalar
        def zeros(points):
            return np.zeros(len(points))

        heat_mass_problem = EllipticProblem('cavity mass quadrature',
            lambda points: np.ones(len(points)), zeros, zeros, BoundaryConditions(zeros))
        mass_t = assemble(flow.space.mesh, heat_mass_problem, 2).mass
        for a, b in zip(time, time[1:]):
            temporal.append(dict(coarse=a, fine=b, **_history_differences(
                rows[a][1], rows[b][1], mass_u, mass_t)))
        for field, metric in (('velocity', 'velocity_l2'), ('temperature', 'temperature_l2')):
            checks['time'][field] = temporal[-1][metric] <= limits['time_'+metric]
            checks['time'][field+'_decreasing'] = temporal[-1][metric] < temporal[0][metric]
        steady0, steady1 = (rows[k][0]['observables'] for k in time[-2:])
        checks['time']['steady_observables'] = max(
            abs(steady0[name]-steady1[name])/abs(reference[name]) for name in
            ('u_max', 'v_max', 'nu_domain', 'nu_hot_gradient')) <= limits['time_steady_relative']
    return checks, spatial, temporal


def run_cavity_study(config_path, destination):
    config_path, output = Path(config_path), Path(destination)
    raw = config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != config_path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('cavity protocol checksum mismatch')
    config = json.loads(raw)
    if not config['criteria'] or not config['reference']:
        raise ValueError('cavity protocol requires populated criteria and reference')
    before = environment_manifest()
    if before['git_dirty'] is not False:
        raise ValueError('cavity qualification requires a clean committed checkout')
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    import dolfinx
    from petsc4py import PETSc

    case = SideHeatedCavity(config['rayleigh'], config['prandtl'])
    rows, failures = {}, {}
    for run in config['runs']:
        name = run['id']
        folder = output/name
        folder.mkdir()
        try:
            rows[name] = _case(run, config, case, folder)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            failures[name] = str(exc)
            _json(folder/'failure.json', {'run': run, 'message': str(exc)})
            print(f'{name}: failed {exc}', flush=True)
            continue
        row = rows[name][0]
        print(f"{name}: grids {row['n']}x{row['n']}, dt={row['dt']}, "
              f"Nu_hot={row['observables']['nu_hot_gradient']:.6f}, "
              f"u_max={row['observables']['u_max']:.6f}, v_max={row['observables']['v_max']:.6f}", flush=True)
    checks, spatial, temporal = _assess(config, rows)
    finest = config['time_ladder'][-1]
    if finest in rows:
        plot_cavity(rows[finest][1], config['reference'], output/'side_heated_cavity.png')
    after = environment_manifest()
    checks['source'] = dict(unchanged=all(before[k] == after[k] for k in ('code_revision', 'source_sha256', 'git_dirty')))
    status = 'pass' if not failures and all(all(v.values()) for v in checks.values()) else 'failed'
    manifest = write_manifest(output/'manifest.json', {**config, 'sha256': digest}, dict(
        status=status, failures=failures, checks=checks,
        runs=[{**row, 'published_relative_errors': _relative_observables(row, config['reference'])}
              for row, _ in rows.values()],
        spatial_differences=spatial, temporal_differences=temporal,
        dolfinx=dolfinx.__version__, petsc=list(PETSc.Sys.getVersion()),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads={key: os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UCX_TLS')}),
        perf_counter()-started)
    files = sorted(f for f in output.rglob('*') if f.is_file())
    (output/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(output)}\n' for f in files))
    return manifest
