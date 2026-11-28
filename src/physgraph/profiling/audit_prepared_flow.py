"""Offline accuracy and resource accounting for prepared DFG trajectories."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.evaluation.cylinder_flow import published_comparison, summarize_cylinder_rows
from physgraph.evaluation.cylinder_study import compare_cylinder_histories, refinement_acceptance
from physgraph.fem.flow_transfer import fe_error, field_mass
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import FlowArchive, _load
from physgraph.io.flow_checkpoint import mesh_fingerprint
from physgraph.io.manifest import write_manifest
from physgraph.io.split_flow_archive import SplitFlowArchive
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import array_frames, file_sha256


def _prepared(path):
    fields = _load(path/'mesh.npz')
    edges = fields['boundary_edges']
    mesh = Mesh2D(fields['nodes'], fields['triangles'], np.isin(np.arange(len(fields['nodes'])), edges),
                  edges, fields['boundary_edge_tags'])
    space = taylor_hood_space(mesh)
    index = json.loads((path/'index.json').read_text())
    if mesh_fingerprint(space) != index['contract']['mesh']:
        raise ValueError('prepared archive mesh does not match its index')
    archive = SplitFlowArchive(path, index['contract'], space.points, mesh, resume=True)
    return archive, space


def _statistics(rows):
    aggregate = {}
    for name, subset in [('all', rows), ('startup', [r for r in rows if r['time'] <= 1.]),
                         ('developed', [r for r in rows if r['time'] >= 6.])]:
        if not subset:
            continue
        timing = {metric: float(np.mean([r[metric] for r in subset]))
                  for metric in ('integrator_s', 'rhs_s') if metric in subset[0]}
        for key in ('momentum', 'pressure', 'correction'):
            if key in subset[0]:
                timing[key] = {metric: float(np.mean([r[key][metric] for r in subset]))
                               for metric in ('assembly_s', 'solve_s', 'iterations', 'residual_s', 'pc_setup_s')
                               if metric in subset[0][key]}
        if 'newton' in subset[0]:
            timing['newton_work'] = {
                metric: float(np.mean([sum(stage[metric] for stage in r['newton']) for r in subset]))
                for metric in ('assembly_s', 'solve_s', 'iterations', 'residual_s')}
        aggregate[name] = dict(steps=len(subset), interval=[subset[0]['time'], subset[-1]['time']],
                               average_per_step=timing)
    return aggregate


def _reference_comparison(path, space, observed, steps, rows, dt):
    target = Path(path)
    velocity_mass, pressure_mass = field_mass(space, 2), field_mass(space, 1)
    if target.is_dir():
        source = FlowArchive(target)
        if mesh_fingerprint(source.space) != mesh_fingerprint(space):
            raise ValueError('reference mesh differs from prepared mesh')
        ref_u, ref_p = {}, {}
        for segment in source.iter_segments():
            for index, row in enumerate(segment.diagnostics):
                step = row['step']
                if step*dt != segment.times[index+1]:
                    raise ValueError('reference and prepared archive times differ')
                if step in steps:
                    ref_u[step] = segment.velocity[index+1]
                    ref_p[step-1] = segment.pressure[index]
        identity = target/'index.json'
    else:
        with np.load(target, allow_pickle=False) as data:
            if not all(np.array_equal(data[key], getattr(space.mesh, key))
                       for key in ('nodes', 'triangles', 'boundary_edges', 'boundary_edge_tags')):
                raise ValueError('reference mesh differs from prepared mesh')
            times = data['times']
            if not np.array_equal(times[:len(rows)+1], dt*np.arange(len(rows)+1)):
                raise ValueError('reference and prepared archive times differ')
        ref_u = array_frames(target, 'velocity', steps)
        ref_p = array_frames(target, 'pressure', [i-1 for i in steps])
        identity = target
    report = json.loads((target.parent/'manifest.json').read_text())
    reference_rows = report['metrics']['history']['rows'][:len(rows)]
    if len(reference_rows) != len(rows) or any(a['time'] != b['time'] for a, b in zip(rows, reference_rows)):
        raise ValueError('reference histories do not cover the requested matched times')
    if set(ref_u) != set(steps) or set(ref_p) != {i-1 for i in steps}:
        raise ValueError('required independent field sample is missing')
    observed_history = summarize_cylinder_rows(rows)
    exact_history = summarize_cylinder_rows(reference_rows)
    comparison = compare_cylinder_histories(observed_history, exact_history)
    criteria = dict(summary=.03, peak_times=.05, history_rms=.05)
    return dict(reference_data_digest=file_sha256(identity), digest_path=str(identity.resolve()), reference_source_sha256=report['source_sha256'],
                reference_revision=report['code_revision'], observables=comparison,
                compared_full_horizon=bool(rows[-1]['time'] == 8.),
                history_checks=refinement_acceptance(comparison, criteria),
                samples=[dict(step=i, time=dt*i, velocity=fe_error(velocity_mass, observed[i][0], ref_u[i]),
                              pressure=fe_error(pressure_mass, observed[i][1], ref_p[i])) for i in steps])


def audit_prepared_flow(*, directory, output, reference=None, stride=160):
    start = perf_counter()
    directory = Path(directory)
    output = Path(output)
    if output.exists() or stride < 1:
        raise ValueError('require a new manifest destination and positive sampling stride')
    archive, space = _prepared(directory)
    steps = archive.index['completed_steps']
    if steps < 2:
        raise ValueError('prepared audit needs at least two committed solved frames')
    selected = set(range(stride, steps, stride)) | {1, steps}
    rows, observed = [], {}
    for batch, u, p in archive.committed():
        for i, row in enumerate(batch):
            if row['step'] in selected:
                observed[row['step']] = (u[i+1].copy(), p[i].copy())
        rows.extend(batch)
    manifest = json.loads((directory/'manifest.json').read_text())
    original = manifest['metrics']
    peak = {f'max_{name}': float(max(abs(row[name]) for row in rows))
            for name in ('net_flux', 'weak_divergence', 'boundary_error', 'reconstructed_momentum_defect')}
    summaries = summarize_cylinder_rows(rows)
    final_time = rows[-1]['time']
    benchmark = published_comparison(summaries, CylinderFlowCase(), final_time)
    sizes = [directory/item['file'] for item in archive.index['chunks']]
    resumed = bool(manifest['config']['resume'])
    elapsed = manifest['elapsed_seconds'] or None
    timing = _statistics(rows)
    if len(sizes) > 1:
        seconds = sizes[-1].stat().st_mtime-sizes[0].stat().st_mtime
        count = steps-archive.index['chunks'][0]['last']
        rate = seconds/count
        timings = dict(elapsed_between_first_and_last_chunk_s=seconds, inter_chunk_steps=count,
                       archived_seconds_per_step=rate, projected_3200_seconds=3200*rate,
                       projection_scope='Observed capacity estimate; includes archive cadence and any concurrent jobs.')
    else:
        timings = {}
    metrics = dict(status='prefix_audited' if final_time < 8. else 'full_horizon_audited',
                   completed_steps=steps, last_time=final_time, timings=timing, wall_time_observation=timings,
                   measured_writer_elapsed_s=elapsed, resumed_writer_segment=resumed, archive_bytes=sum(item.stat().st_size for item in sizes),
                   writer_peak_host_rss_bytes=original.get('peak_host_rss_bytes'), published=benchmark,
                   mesh_quality=mesh_quality(space.mesh), dofs=dict(velocity=2*len(space.points), pressure=len(space.mesh.nodes)),
                   aggregate=peak, summaries={key: value for key, value in summaries.items() if key != 'rows'})
    if reference is not None:
        metrics['reference'] = _reference_comparison(reference, space, observed, sorted(selected), rows,
                                                      archive.contract['dt'])
    return write_manifest(output, dict(archive=str(directory.resolve()), contract=archive.contract,
                                       archived_index_sha256=file_sha256(directory/'index.json'),
                                       reference=None if reference is None else str(Path(reference).resolve()),
                                       stride=stride), metrics, perf_counter()-start)
