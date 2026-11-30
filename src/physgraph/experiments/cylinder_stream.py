"""Resumable DFG trajectory runner using the existing streamed BDF2 integrator."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.evaluation.cylinder_flow import cylinder_history, published_comparison, summarize_cylinder_rows
from physgraph.experiments.flow_stream import stream_navier_stokes
from physgraph.fem.flow_linear_solver import backend_identity
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase


def run_streamed_cylinder(*, output, level, dt, chunk_steps, final_time=8.,
                          external=False, resume=False, linear_backend='scipy', mesh=None, mesh_name='original'):
    case = CylinderFlowCase()
    if not np.isfinite([dt, final_time]).all() or not (0 < dt <= final_time <= case.duration):
        raise ValueError('invalid DFG time grid')
    steps = int(round(final_time/dt))
    if not np.isclose(steps*dt, final_time, rtol=0., atol=1e-12):
        raise ValueError('final time must be an integer multiple of dt')
    output = Path(output)
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('DFG output must be empty, or explicitly resumed')
    archived = (output/'trajectory'/'index.json').is_file()
    if resume and not archived:
        existing = {entry.name for entry in output.iterdir()} if output.exists() else set()
        if not existing <= {'manifest.json', 'trajectory'}:
            raise ValueError('no committed DFG archive in the requested directory')
        pending = output/'trajectory'
        if pending.exists() and any(path.name != 'writer.lock' for path in pending.iterdir()):
            raise ValueError('uncommitted DFG archive contains unexpected files')
    output.mkdir(parents=True, exist_ok=True)
    config = dict(case=asdict(case), level=level, dt=dt, steps=steps, final_time=final_time,
                  linear_backend=backend_identity(linear_backend), chunk_steps=chunk_steps,
                  external=external, resume=resume)
    if mesh is not None:
        config['mesh_name'] = mesh_name
    begin = perf_counter()
    source = environment_manifest()['source_sha256']
    status_path = output/'progress.json'

    def progress(record):
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, allow_nan=False)+'\n')
        temporary.replace(status_path)

    metrics = dict(status='running', timings_seconds={})
    write_manifest(output/'manifest.json', config, metrics, 0.)
    try:
        mesh = cylinder_flow_mesh(case, level) if mesh is None else mesh
        metrics['mesh_quality'] = mesh_quality(mesh)
        tick = perf_counter()
        archive = stream_navier_stokes(mesh, case.zero, case.boundary_velocity, case.zero,
            output=output/'trajectory', total_steps=steps, chunk_steps=chunk_steps, resume=resume and archived,
            chunk_callback=lambda row: progress(dict(row, phase='local')),
            problem_id='dfg_2d3/v1', viscosity=case.viscosity, dt=dt, dirichlet_tags=case.dirichlet_tags,
            tractions=case.tractions, viscous_form='laplacian', quadrature_order=4, linear_backend=linear_backend)
        metrics['timings_seconds']['local_solve_and_archive'] = perf_counter()-tick
        first, rows = None, []
        for segment in archive.iter_segments():
            if first is None:
                first = segment.initial_diagnostics
            rows.extend(cylinder_history(segment, case)['rows'])
        if len(rows) != steps:
            raise RuntimeError('DFG archive has incomplete solved histories')
        metrics['archive'] = archive.validate()
        metrics['history'] = summarize_cylinder_rows(rows)
        metrics['checks'] = dict(
            residual=max(row['relative_residual'] for row in rows) <= 5e-11,
            initial_projection=first['projection_residual'] <= 1e-10,
            weak_divergence=max(row['weak_divergence_residual'] for row in rows) <= 1e-10,
            boundary=max(row['max_boundary_error'] for row in rows) <= 1e-12,
            no_slip=max(row['max_obstacle_speed'] for row in rows) <= 1e-12,
            flux=max(abs(row['net_flux']) for row in rows) <= 1e-10,
            momentum=max(row['algebraic_force_balance'] for row in rows) <= 1e-9)
        if external:
            from physgraph.verification.navier_stokes import compare_archived_navier_stokes
            progress(dict(phase='independent', completed_steps=steps, total_steps=steps))
            tick = perf_counter()
            metrics['fenicsx'] = compare_archived_navier_stokes(archive, case)
            metrics['checks']['fenicsx'] = metrics['fenicsx']['passed']
            metrics['timings_seconds']['independent'] = perf_counter()-tick
        metrics['checks']['source_unchanged'] = environment_manifest()['source_sha256'] == source
        metrics['published'] = published_comparison(metrics['history'], case, final_time)
        metrics['status'] = ('failed_discrete_checks' if not all(metrics['checks'].values())
            else {'passed': 'benchmark_candidate_passed', 'failed_acceptance': 'failed_benchmark_acceptance',
                  'not_assessed': 'passed_discrete_checks'}[metrics['published']['status']])
        progress(dict(phase=metrics['status'], completed_steps=steps, total_steps=steps))
    except Exception as exc:
        metrics.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        write_manifest(output/'manifest.json', config, metrics, perf_counter()-begin)
        raise
    return write_manifest(output/'manifest.json', config, metrics, perf_counter()-begin)
