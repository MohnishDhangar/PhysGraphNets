"""Run and measure a contiguous DFG pressure-split trajectory."""
from dataclasses import asdict
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.cylinder_flow import published_comparison, summarize_cylinder_rows
from physgraph.evaluation.split_flow import SplitCylinderDiagnostics
from physgraph.fem.split_flow import OSEEN_SCHEME, SCHEME, SplitFlow
from physgraph.io.flow_archive import exclusive_directory_writer
from physgraph.io.flow_checkpoint import mesh_fingerprint
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.io.split_flow_archive import SplitFlowArchive, _write_index
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase


def _runtime_identity():
    import dolfinx
    from petsc4py import PETSc

    cpu_model = Path('/proc/cpuinfo')
    model = next((line.split(':', 1)[1].strip() for line in cpu_model.read_text().splitlines()
                  if line.startswith('model name')), None) if cpu_model.is_file() else None
    return dict(dolfinx=dolfinx.__version__, petsc=list(PETSc.Sys.getVersion()), numpy=np.__version__,
                ranks=1, cpu_model=model, cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                thread_env={k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                     'MKL_NUM_THREADS', 'UCX_TLS')})


def run_split_cylinder(*, output, level, dt, chunk_steps, final_time=8., resume=False,
                       monolithic=False, direct=False, oseen=False, lagged_factor=False, scalar_momentum=False, protocol_sha256=None):
    start = perf_counter()
    if monolithic:
        from physgraph.fem.prepared_bdf2 import SCHEME as bdf2_scheme, PreparedBDF2
    scheme = bdf2_scheme if monolithic else (OSEEN_SCHEME if oseen else SCHEME)
    linear_solver = 'newton-fgmres-hypre-schur' if monolithic else ('mumps-cholesky' if direct else 'cg-amg')
    if scalar_momentum:
        linear_solver = 'component-gmres-oseen/shared-mumps-lu-per-chunk'
    elif lagged_factor:
        linear_solver = 'gmres-oseen/mumps-lu-per-chunk'
    elif oseen:
        linear_solver = 'gmres-oseen/'+linear_solver
    pressure_datum = 'natural zero traction' if monolithic else 'zero outlet trace'
    case = CylinderFlowCase()
    if not np.isfinite([dt, final_time]).all() or not 0 < dt <= final_time <= case.duration:
        raise ValueError('invalid DFG time range')
    steps = round(final_time/dt)
    if not np.isclose(dt*steps, final_time, rtol=0., atol=1e-12) or type(chunk_steps) is not int or chunk_steps < 1:
        raise ValueError('requires a uniform grid and a positive archive chunk size')
    source = environment_manifest()
    output = Path(output)
    runtime = _runtime_identity()
    with exclusive_directory_writer(output):
        if not resume and any(entry.name != 'writer.lock' for entry in output.iterdir()):
            raise ValueError('split output must be empty or explicitly resumed')
        timings = {}
        config = dict(scheme=scheme, linear_solver=linear_solver, level=level, case=asdict(case), dt=dt, final_time=final_time,
                      chunk_steps=chunk_steps, runtime=runtime, resume=resume, protocol_sha256=protocol_sha256)
        metrics = dict(status='running', timings_seconds=timings)
        if not resume:
            write_manifest(output/'manifest.json', config, metrics, 0.)
        try:
            mesh = cylinder_flow_mesh(case, level)
            metrics['mesh_quality'] = mesh_quality(mesh)
            solver = (PreparedBDF2(mesh, case, dt) if monolithic else
                      SplitFlow(mesh, dt=dt, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                                direct=direct, oseen=oseen, lagged_factor=lagged_factor,
                                scalar_momentum=scalar_momentum))
            timings['mesh_forms_and_boundary'] = solver.data_setup_s
            timings['operator_assembly_and_ksp_setup'] = solver.operator_setup_s
            if not monolithic:
                metrics['operator_timings_seconds'] = {
                    name: dict(assembly_s=getattr(solver, name).operator_assembly_s,
                               ksp_setup_s=getattr(solver, name).ksp_setup_s)
                    for name in ('momentum_be', 'momentum_bdf2', 'poisson', 'correction')}
            metrics['dofs'] = dict(velocity=2*len(solver.space.points), pressure=len(mesh.nodes))
            diagnostics = SplitCylinderDiagnostics(solver.layout if monolithic else solver, case, monolithic=monolithic)
            timings['cold_setup'] = perf_counter()-start
            contract = dict(scheme=scheme, linear_solver=linear_solver, case=dict(asdict(case), center=list(case.center)),
                            dt=dt, mesh=mesh_fingerprint(solver.space), runtime=runtime,
                            protocol_sha256=protocol_sha256,
                            source_sha256=source['source_sha256'], code_revision=source['code_revision'],
                            velocity_degree=2, pressure_degree=1, pressure_datum=pressure_datum,
                            initial_pressure='unavailable', pressure_timestamp='solved integer step')
            if lagged_factor:
                contract['preconditioner_refresh_chunk_steps'] = chunk_steps
            archive = SplitFlowArchive(output, contract, solver.space.points, mesh, resume=resume)
            rows = []
            if resume:
                tick = perf_counter()
                if archive.index['completed_steps'] > steps:
                    raise ValueError('requested end precedes the committed archive')
                for archived, u, p in archive.committed():
                    rows.extend(archived)
                if rows:
                    solver.load_history(rows[-1]['step'], u[-1], u[-2], p[-1])
                timings['resume_validation'] = perf_counter()-tick
            tick = perf_counter()
            archive_s = 0.
            while solver.step_number < steps:
                initial = solver.fields()[0]
                chunk, velocities, pressures = [], [], []
                count = min(chunk_steps, steps-solver.step_number)
                for offset in range(count):
                    def measure():
                        velocity, pressure = solver.fields()
                        velocities.append(velocity)
                        pressures.append(pressure)
                        return diagnostics.measure(velocity, pressure)

                    try:
                        if lagged_factor:
                            chunk.append(solver.step(diagnostics=measure, refresh_preconditioner=offset == 0))
                        else:
                            chunk.append(solver.step(diagnostics=measure))
                    except Exception as exc:
                        metrics['failure_step'] = solver.step_number+1
                        metrics['last_uncommitted_step'] = chunk[-1] if chunk else None
                        raise RuntimeError(f'failed update at step {solver.step_number+1}: {exc}') from exc
                archive_tick = perf_counter()
                archive.append(chunk, initial, velocities, pressures)
                _write_index(output/'progress.json', dict(completed_steps=solver.step_number, total_steps=steps))
                archive_s += perf_counter()-archive_tick
                rows.extend(chunk)
            timings['advance_diagnostics_and_output'] = perf_counter()-tick
            timings['serialization_and_progress'] = archive_s
            metrics['archive_bytes'] = sum(path.stat().st_size for path in output.glob('*.npz'))
            metrics['runtime_checks'] = dict(
                exact_velocity_trace=max(row['boundary_error'] for row in rows) == 0.,
                no_slip=max(row['max_obstacle_speed'] for row in rows) == 0.,
                source_unchanged=environment_manifest()['source_sha256'] == source['source_sha256'])
            if monolithic:
                metrics['runtime_checks']['weak_divergence'] = max(row['weak_divergence'] for row in rows) <= 1e-9
            else:
                metrics['runtime_checks']['zero_pressure_outlet'] = max(row['outlet_pressure'] for row in rows) == 0.
            metrics['history'] = summarize_cylinder_rows(rows)
            metrics['published'] = published_comparison(metrics['history'], case, final_time)
            metrics['promotion'] = dict(eligible=False, timing_scope='resume segment' if resume else 'cold solve',
                                        reason='Independent and refinement assessment required.')
            metrics['status'] = ('failed_runtime_checks' if not all(metrics['runtime_checks'].values()) else
                                 'failed_benchmark_acceptance' if metrics['published']['status'] == 'failed_acceptance'
                                 else 'development_complete')
        except Exception as exc:
            if not resume or 'archive' in locals():
                metrics.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
                write_manifest(output/'manifest.json', config, metrics, perf_counter()-start)
            raise
        metrics['peak_host_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        return write_manifest(output/'manifest.json', config, metrics, perf_counter()-start)


def run_prepared_protocol(*, config, variant, trajectory, output, resume):
    """Validate protocol identity and thread settings before starting a run."""
    import hashlib
    import json

    content = config.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    expected = config.with_suffix('.sha256').read_text().split()
    if expected != [digest, config.name]:
        raise ValueError('prepared-cylinder protocol checksum mismatch')
    protocol = json.loads(content)
    if environment_manifest()['git_dirty'] is not False:
        raise ValueError('prepared protocol requires a clean committed checkout')
    if protocol['schema_version'] != 1 or protocol['scheme'] != OSEEN_SCHEME:
        raise ValueError('unsupported prepared cylinder protocol')
    variants = ('ipcs-oseen', 'ipcs-oseen-cholesky', 'ipcs-oseen-lagged', 'ipcs-oseen-scalar')
    if variant not in protocol['variants'] or variant not in variants:
        raise ValueError('prepared scheme is outside the protocol')
    if not 0 <= trajectory < len(protocol['trajectories']):
        raise ValueError('trajectory is outside the frozen protocol')
    if any(os.getenv(key) != str(value) for key, value in protocol['threads'].items()):
        raise ValueError('thread settings do not match the protocol')
    return run_split_cylinder(**protocol['trajectories'][trajectory], output=output, resume=resume,
                              chunk_steps=protocol['chunk_steps'], oseen=True,
                              direct=variant != 'ipcs-oseen', lagged_factor=variant in ('ipcs-oseen-lagged', 'ipcs-oseen-scalar'),
                              scalar_momentum=variant == 'ipcs-oseen-scalar',
                              protocol_sha256=digest)
