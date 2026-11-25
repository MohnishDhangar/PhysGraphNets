"""Manufactured coupled study and zero-buoyancy control."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.evaluation.stokes import stokes_errors
from physgraph.fem.boussinesq import BoussinesqTrajectory, solve_boussinesq
from physgraph.fem.error import field_errors
from physgraph.fem.navier_stokes import solve_navier_stokes
from physgraph.fem.thermal import FlowVelocity, solve_thermal
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.boussinesq import ManufacturedBoussinesq
from physgraph.verification.boussinesq import boussinesq_reference, reference_errors


def _write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def _fields_difference(trajectory, reference, final_only=False):
    a, b = trajectory.flow, reference.flow
    c, d = trajectory.thermal, reference.thermal
    values = {'velocity': (a.velocity, b.velocity), 'pressure': (a.pressure, b.pressure),
              'temperature': (c.temperature, d.temperature)}
    if final_only:
        values = {name: (x[-1], y[-1]) for name, (x, y) in values.items()}
    return {name: float(np.max(np.abs(x-y))) for name, (x, y) in values.items()}


def _one_way(mesh, case, **options):
    problem = case.problem()
    flow = solve_navier_stokes(mesh, problem.forcing, problem.boundary_velocity,
        problem.initial_velocity, viscosity=problem.viscosity, scheme='be', **options)
    heat = solve_thermal(mesh, problem.thermal, velocity=FlowVelocity(flow), **options)
    return BoussinesqTrajectory(flow, heat)


def _case_run(row, order, output):
    mesh = tagged_unit_square_mesh(row['n'])
    case = ManufacturedBoussinesq(buoyancy=row['buoyancy'])
    options = dict(dt=row['dt'], steps=row['steps'], quadrature_order=order)
    coupled = solve_boussinesq(mesh, case.problem(), **options)
    flow, heat = coupled.flow, coupled.thermal
    reference_begin = perf_counter()
    external = boussinesq_reference(mesh, case, row['dt'], row['steps'])
    reference_seconds = perf_counter()-reference_begin
    final = stokes_errors(flow.frame(row['steps']), case.flow.at(flow.times[-1]))
    thermal = field_errors(mesh, heat.temperature[-1], case.exact_thermal(heat.times[-1]))
    status = dict(row, triangles=len(mesh.triangles), nodes=len(mesh.nodes),
        velocity_dofs=2*len(flow.space.points), final_time=float(flow.times[-1]),
        temperature_l2=thermal['absolute_l2'], temperature_h1=thermal['absolute_h1_seminorm'],
        velocity_l2=final['velocity_l2'], velocity_h1=final['velocity_h1_seminorm'],
        pressure_l2=final['pressure_l2'], strong_divergence_l2=final['divergence_l2'],
        max_heat_balance=max(abs(d['heat_balance_defect']) for d in heat.diagnostics),
        max_force_balance=max(d['algebraic_force_balance'] for d in flow.diagnostics),
        temperature_boundary_error=max(d['prescribed_error'] for d in heat.diagnostics),
        velocity_boundary_error=max(d['max_boundary_error'] for d in flow.diagnostics),
        weak_divergence=max(d['weak_divergence_residual'] for d in flow.diagnostics),
        max_boundary_flux=max(abs(d['boundary_flux']) for d in flow.diagnostics),
        max_pressure_mean=max(abs(d['pressure_mean']) for d in flow.diagnostics),
        max_buoyancy=max(d['buoyancy_load_norm'] for d in flow.diagnostics),
        max_residual=max(d['relative_residual'] for d in flow.diagnostics),
        max_newton_iterations=max(d['newton_iterations'] for d in flow.diagnostics),
        reference=reference_errors(coupled, external), reference_seconds=reference_seconds,
        setup_seconds=heat.setup_seconds, advance_seconds=heat.advance_seconds)
    if case.buoyancy == 0.:
        status['one_way_parity'] = _fields_difference(coupled, _one_way(mesh, case, **options))
    _write(output/'metrics.json', status)
    _write(output/'history.json', dict(flow=flow.diagnostics, heat=heat.diagnostics))
    np.savez_compressed(output/'final_fields.npz', nodes=mesh.nodes, cells=mesh.triangles,
                       velocity_nodes=flow.space.points, velocity_cells=flow.space.cells,
                       time=flow.times[-1], velocity=flow.velocity[-1], pressure=flow.pressure[-1],
                       temperature=heat.temperature[-1])
    return status, coupled


def _assess(results, config):
    limits = config['criteria']
    checks = {}
    for name, (row, _) in results.items():
        checks[name] = dict(
            independent_fields=max(row['reference'].values()) <= limits['reference_nodal'],
            boundary=max(row['temperature_boundary_error'], row['velocity_boundary_error']) <= limits['boundary'],
            heat_balance=row['max_heat_balance'] <= limits['balance'],
            momentum_balance=row['max_force_balance'] <= limits['balance'],
            pressure_gauge=row['max_pressure_mean'] <= limits['pressure_gauge'],
            continuity=max(row['weak_divergence'], row['max_boundary_flux']) <= limits['continuity'])
        if 'one_way_parity' in row:
            checks[name]['one_way_parity'] = max(row['one_way_parity'].values()) <= limits['reference_nodal']
            checks[name]['buoyancy_vanishes'] = row['max_buoyancy'] == 0.
        else:
            checks[name]['nonzero_buoyancy'] = row['max_buoyancy'] > 0.
    mesh, time = config['space_ladder'], config['time_ladder']
    rates = {}
    checks['space'] = {'complete': all(name in results for name in mesh)}
    checks['time'] = {'complete': all(name in results for name in time)}
    if checks['space']['complete']:
        for field, minimum in limits['space_rates'].items():
            values = [results[name][0][field] for name in mesh]
            rates[field] = [float(np.log2(a/b)) for a, b in zip(values, values[1:])]
            checks['space'][field] = rates[field][-1] >= minimum
    time_errors = {}
    if checks['time']['complete']:
        reference = results[time[-1]][1]
        time_errors = {name: _fields_difference(results[name][1], reference, final_only=True) for name in time[:-1]}
        for field in ('velocity', 'pressure', 'temperature'):
            a, b = (time_errors[name][field] for name in time[:2])
            rates['time_'+field] = float(np.log2(a/b))
            checks['time'][field] = rates['time_'+field] >= limits['time_rate']
    return checks, rates, time_errors


def run_boussinesq_study(config_path, destination):
    raw = Path(config_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = Path(config_path).with_suffix('.sha256').read_text().split()[0]
    if digest != expected:
        raise ValueError('Boussinesq study config checksum mismatch')
    config = json.loads(raw)
    before = environment_manifest()
    if before['git_dirty'] is not False:
        raise ValueError('coupled study requires a clean committed checkout')
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    import dolfinx
    from petsc4py import PETSc

    rows, failures = {}, {}
    for row in config['runs']:
        name = row['id']
        folder = output/name
        folder.mkdir()
        try:
            rows[name] = _case_run(row, config['quadrature_order'], folder)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            failures[name] = str(exc)
            _write(folder/'failure.json', dict(case=row, error=str(exc)))
            print(f'{name} failed with {exc}', flush=True)
            continue
        values = rows[name][0]
        print(f"{name}: {values['triangles']} triangles, independent max "
              f"{max(values['reference'].values()):.3e}, heat balance {values['max_heat_balance']:.3e}",
              flush=True)
    checks, rates, time_errors = _assess(rows, config)
    after = environment_manifest()
    checks['source'] = dict(unchanged=all(before[key] == after[key]
        for key in ('code_revision', 'source_sha256', 'git_dirty')))
    status = 'pass' if not failures and all(all(gate.values()) for gate in checks.values()) else 'failed'
    manifest = write_manifest(output/'manifest.json', {**config, 'config_sha256': digest}, dict(
        status=status, runs=[row for row, _ in rows.values()], failures=failures, checks=checks,
        rates=rates, time_errors=time_errors, dolfinx=dolfinx.__version__, petsc=list(PETSc.Sys.getVersion()),
        threads={name: os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UCX_TLS')}),
        perf_counter()-start)
    files = sorted(f for f in output.rglob('*') if f.is_file())
    (output/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(output)}\n' for f in files))
    return manifest
