"""Matched bounded comparisons against verified archived BDF2 seed windows."""
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.evaluation.split_flow import SplitCylinderDiagnostics
from physgraph.fem.flow_transfer import fe_error, field_mass
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.split_flow import SplitFlow
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import write_manifest
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256


PREPARED_MODES = ('ipcs', 'bdf2-schur', 'ipcs-oseen-lagged', 'ipcs-oseen-scalar')


def benchmark_prepared_flow(*, seed, output, repeats, modes=('ipcs', 'bdf2-schur')):
    begin = perf_counter()
    seed, output = Path(seed), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not modes or len(set(modes)) != len(modes) or set(modes)-set(PREPARED_MODES):
        raise ValueError('require unique supported prepared modes')
    if any(output.iterdir()) or repeats < 1:
        raise ValueError('require an empty output and a positive repeat count')
    with np.load(seed, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        history = {key: data[key] for key in ('previous', 'older', 'previous_pressure')}
        nodes, triangles = data['nodes'], data['triangles']
        edges, tags = data['boundary_edges'], data['boundary_edge_tags']
        expected_u, expected_p = data['expected_velocity'], data['expected_pressure']
    mesh = Mesh2D(nodes, triangles, np.isin(np.arange(len(nodes)), edges), edges, tags)
    case = CylinderFlowCase(**(meta['case'] | {'center': tuple(meta['case']['center'])}))
    config = dict(seed=str(seed.resolve()), seed_sha256=file_sha256(seed), metadata=meta,
                  repeats=repeats, modes=list(modes), runtime=_runtime_identity())
    rows = []
    for repeat in range(repeats):
        for mode in (modes if repeat % 2 == 0 else reversed(modes)):
            tick = perf_counter()
            attempt = dict(mode=mode, repeat=repeat)
            try:
                monolithic = mode == 'bdf2-schur'
                if monolithic:
                    solver = PreparedBDF2(mesh, case, meta['dt'])
                    layout = solver.layout
                else:
                    oseen = mode.startswith('ipcs-oseen')
                    solver = layout = SplitFlow(mesh, dt=meta['dt'], viscosity=case.viscosity,
                                                boundary_velocity=case.boundary_velocity, oseen=oseen,
                                                direct=oseen, lagged_factor=oseen,
                                                scalar_momentum=mode == 'ipcs-oseen-scalar')
                diagnostics = SplitCylinderDiagnostics(layout, case, monolithic=monolithic)
                attempt['setup_s'] = perf_counter()-tick
                attempt['forms_s'] = solver.data_setup_s
                attempt['operators_and_ksp_s'] = solver.operator_setup_s
                attempt['dofs'] = dict(velocity=2*len(layout.space.points), pressure=len(nodes))
                restore = perf_counter()
                p0 = history['previous_pressure'].copy()
                if not monolithic:
                    p0[layout.pressure_to_native[layout.outlet_dofs]] = 0.
                attempt['seed_pressure_max_change'] = float(np.max(np.abs(p0-history['previous_pressure'])))
                solver.load_history(meta['start_step'], history['previous'], history['older'], p0)
                attempt['seed_conversion_s'] = perf_counter()-restore
                us, ps, step_rows = [history['previous']], [], []
                advance = perf_counter()
                for _ in range(meta['steps']):
                    def measure():
                        u, p = solver.fields()
                        us.append(u)
                        ps.append(p)
                        return diagnostics.measure(u, p)

                    step_rows.append(solver.step(diagnostics=measure))
                attempt['advance_and_diagnostics_s'] = perf_counter()-advance
                target = output/f'{mode}_{repeat}.npz'
                serialization = perf_counter()
                _save(target, velocity=us, pressure=ps,
                      velocity_times=np.array([meta['start_step']*meta['dt']]+[r['time'] for r in step_rows]),
                      pressure_times=np.array([r['pressure_time'] for r in step_rows]))
                attempt['serialization_s'] = perf_counter()-serialization
                attempt['archive_bytes'] = target.stat().st_size
                attempt['online_elapsed_s'] = perf_counter()-tick
                velocity_mass, pressure_mass = field_mass(layout.space, 2), field_mass(layout.space, 1)
                attempt['per_step'] = step_rows
                attempt['errors'] = [dict(time=row['time'], velocity=fe_error(velocity_mass, u, eu),
                                          pressure=fe_error(pressure_mass, p, ep),
                                          velocity_max=float(np.max(np.abs(u-eu))),
                                          pressure_max=float(np.max(np.abs(p-ep))))
                                     for row, u, eu, p, ep in zip(step_rows, us[1:], expected_u[1:], ps, expected_p)]
                attempt['peak_process_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
                attempt['status'] = 'completed'
            except Exception as exc:
                attempt.update(status='failed', reason=f'{type(exc).__name__}: {exc}',
                               elapsed_until_failure_s=perf_counter()-tick)
            rows.append(attempt)
            write_manifest(output/'manifest.json', config,
                           dict(status='development_segments', mesh_quality=mesh_quality(mesh), attempts=rows),
                           perf_counter()-begin)
    return rows
