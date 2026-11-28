"""Cavity pressure-defect diagnosis and matched pressure-only retraining."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np

from physgraph.datasets.cavity_pairs import digest, physical_identity, write_pairs
from physgraph.experiments.cavity_learning import _cavity_metrics, _kind_passes, _prepare, _summarize
from physgraph.fem.pressure_patch import PressurePatch
from physgraph.fem.quadrature import triangle_rule
from physgraph.fem.thermal import _ThermalAssembly
from physgraph.fem.velocity_projection import NoSlipVelocityProjection
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.cavity import SideHeatedCavity, conduction_temperature


@dataclass
class PressureFrame:
    identity: str
    step: int
    graph_args: tuple
    target: object
    features: object
    scale: float
    target_defect: object
    triangles: object
    basis: object
    weights: object
    integrals: object


def _frames(examples, cases):
    import torch

    patches, tensors = {}, {}
    for identity, (metadata, fine, ops, _) in cases.items():
        coarse = tagged_unit_square_mesh(metadata['coarse'])
        patches[identity] = PressurePatch(coarse, fine.space.mesh.nodes)
        basis, _ = triangle_rule(ops.quadrature_order)
        tensors[identity] = tuple(torch.from_numpy(a) for a in (
            fine.space.mesh.triangles, basis, ops.weights, ops.pressure_integrals))
    result = {}
    for split, rows in examples.items():
        result[split] = []
        for identity, step, args, target in rows:
            metadata, fine, _, _ = cases[identity]
            patch = patches[identity]
            count = len(fine.space.mesh.nodes)
            current = args[-2][:count, 2]
            triangles, basis, weights, integrals = tensors[identity]
            scale = patch.spacing**2
            conditioning = np.broadcast_to([metadata['rayleigh']/1000., metadata['prandtl'],
                fine.times[step+1], np.log(patch.spacing)], (count, 4))
            features = torch.from_numpy(np.column_stack((fine.space.mesh.nodes, current.numpy(), conditioning,
                patch.sample(args[-3][:len(patch.node_area), 2].numpy()))))
            target_defect = (target[:count, 2]-current)/scale
            target_defect -= torch.dot(integrals, target_defect)/integrals.sum()
            result[split].append(PressureFrame(identity, step, args, target, features, scale,
                target_defect, triangles, basis, weights, integrals))
    return result


def _archive_config(prior, expected):
    path = prior/'manifest.json'
    if digest(path) != expected:
        raise ValueError('historical cavity manifest checksum mismatch')
    return json.loads(path.read_text())


def _archived_model(prior, historical, seed):
    import torch
    from physgraph.models.cavity import CavityReconstruction

    run, = [r for r in historical['metrics']['runs'] if r['kind'] == 'two_level' and r['seed'] == seed]
    path = prior/run['checkpoint']
    if path.parent != prior or digest(path) != run['sha256']:
        raise ValueError('historical graph checkpoint checksum mismatch')
    weights = torch.load(path, map_location='cpu', weights_only=True)
    config = historical['config']
    model = CavityReconstruction(config['width'], config['depth'], two_level=True,
        field_scale=weights['field_scale'], correction_scale=weights['correction_scale'])
    model.load_state_dict(weights)
    return model.eval(), run['sha256']


def _pressure_defect(frame, pressure):
    n = len(frame.integrals)
    triangles, basis, weights = (a.numpy() for a in (frame.triangles, frame.basis, frame.weights))
    baseline = frame.graph_args[-2][:n, 2].numpy()
    defect = (frame.target[:n, 2].numpy()-baseline)[triangles] @ basis.T
    correction = (pressure-baseline)[triangles] @ basis.T
    defect_norm = float(np.sqrt(np.sum(weights*defect**2)))
    correction_norm = float(np.sqrt(np.sum(weights*correction**2)))
    inner = float(np.sum(weights*defect*correction))
    cosine = inner/(defect_norm*correction_norm) if defect_norm*correction_norm else None
    return dict(defect_l2=defect_norm, correction_l2=correction_norm, mass_inner_product=inner,
                cosine=cosine, pressure_l2=float(np.sqrt(np.sum(weights*(defect-correction)**2))))


def diagnose_cavity_pressure(prior, correction_config, output):
    import torch

    prior, correction_config, output = map(Path, (prior, correction_config, output))
    config = _pinned_config(correction_config)
    historical = _archive_config(prior, config['prior_manifest_sha256'])
    if digest(prior/'pairs'/'dataset.json') != historical['metrics']['dataset_sha256']:
        raise ValueError('historical cavity dataset manifest checksum mismatch')
    torch.set_num_threads(1)
    start = perf_counter()
    examples, cases = _prepare(prior/'pairs')
    frames = _frames(examples, cases)['development']
    rows = []
    with torch.no_grad():
        for seed in historical['config']['seeds']:
            model, checkpoint = _archived_model(prior, historical, seed)
            for frame in frames:
                meta, fine, _, _ = cases[frame.identity]
                n = len(frame.integrals)
                base = frame.graph_args[-2][:n, 2]
                raw = model(*frame.graph_args)[:n, 2]-base
                ratio = (config['training_coarse']/meta['coarse'])**config['orders'][2]
                rows.append(dict(identity=frame.identity, seed=seed, checkpoint_sha256=checkpoint,
                    rayleigh=meta['rayleigh'], prandtl=meta['prandtl'], coarse=meta['coarse'], fine=meta['fine'],
                    pressure_dofs=n, triangles=len(fine.space.mesh.triangles),
                    time=float(fine.times[frame.step+1]), raw=_pressure_defect(frame, (base+raw).numpy()),
                    scaled=_pressure_defect(frame, (base+ratio*raw).numpy())))
    return write_manifest(output/'manifest.json', config, dict(status='diagnostic', rows=rows,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), perf_counter()-start)


def _pinned_config(path):
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('cavity pressure protocol checksum mismatch')
    return {**json.loads(raw), 'sha256': sha256}


def _features(frame, use_patch):
    if use_patch:
        return frame.features
    features = frame.features.clone()
    features[:, -3:] = 0
    return features


def _loss(model, frame, use_patch):
    residual = model(_features(frame, use_patch), frame.integrals)-frame.target_defect
    at_points = residual[frame.triangles] @ frame.basis.T
    return (at_points.square()*frame.weights).sum()/frame.weights.sum()


def _fit(frames, seed, config, use_patch, path):
    import torch
    from physgraph.models.cavity_pressure import CavityPressureHead

    torch.manual_seed(seed)
    training, development = frames['train'], frames['development']
    features = torch.cat([_features(frame, use_patch) for frame in training])
    model = CavityPressureHead(config['width'], config['depth'], features.mean(0),
                               features.std(0, unbiased=False).clamp_min(1e-8))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    start = perf_counter()
    best, history = float('inf'), []
    for epoch in range(1, config['epochs']+1):
        losses = []
        for index in torch.randperm(len(training)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, training[index], use_patch)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite pressure training loss')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            score = float(np.mean([float(_loss(model, frame, use_patch)) for frame in development]))
        if not np.isfinite(score):
            raise RuntimeError('nonfinite pressure development loss')
        history.append(dict(epoch=epoch, train=float(np.mean(losses)), development=score))
        if score < best:
            best, selected = score, epoch
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval(), dict(checkpoint=path.name, sha256=digest(path), selected_epoch=selected,
        parameters=sum(p.numel() for p in model.parameters()), train_seconds=perf_counter()-start,
        learning_curves=history)


def _measure(frame, fine, ops, wall, heat, previous, prediction, timings, metadata):
    n = len(frame.integrals)
    time = float(fine.times[frame.step+1])
    velocity, temperature = prediction[:, :2], prediction[:n, 3]
    volume = heat.volume_phi2 @ velocity[ops.space.cells]
    edge = heat.edge_phi2 @ velocity[ops.space.cells[heat.edge_cells]]
    rhs, source, flux, stabilization = heat.load(time)
    heat_stats = heat.diagnostics(temperature, previous, heat.temperature_data(time),
        fine.times[frame.step+1]-fine.times[frame.step], heat.transport(volume), volume, edge,
        rhs, source, flux, stabilization)
    row = dict(identity=frame.identity, time=time, coarse=metadata['coarse'], fine=metadata['fine'],
        **_cavity_metrics(prediction, frame.target.numpy(), ops, wall), **timings,
        pressure_defect=_pressure_defect(frame, prediction[:n, 2]),
        heat_balance_defect=heat_stats['heat_balance_defect'], heat_free_residual=heat_stats['free_residual'])
    return row, temperature.copy()


def _evaluate(frames, cases, historical_model, heads):
    import torch

    stamp = perf_counter()
    active = {frame.identity for frame in frames}
    projection = {key: NoSlipVelocityProjection(data[2]) for key, data in cases.items() if key in active}
    projection_setup = perf_counter()-stamp
    heats = {key: _ThermalAssembly(fine.space.mesh,
        SideHeatedCavity(meta['rayleigh'], meta['prandtl']).problem().thermal, ops.quadrature_order)
        for key, (meta, fine, ops, _) in cases.items() if key in active}
    kinds = ('interpolation', 'projected_interpolation', 'archived_scaled_projected', *heads)
    rows, fields = {kind: [] for kind in kinds}, {kind: {} for kind in kinds}
    previous = {(kind, key): conduction_temperature(cases[key][1].space.mesh.nodes)
                for kind in kinds for key in active}
    with torch.no_grad():
        for frame in frames:
            key = frame.identity
            meta, fine, ops, wall = cases[key]
            n = len(frame.integrals)
            baseline = frame.graph_args[-2].numpy()
            tick = perf_counter()
            historical = historical_model(*frame.graph_args).numpy()
            archived_seconds = perf_counter()-tick
            scale = (4/meta['coarse'])**np.array([3, 3, 2, 2])
            archived = baseline+(historical-baseline)*scale
            control = baseline.copy()
            tick = perf_counter()
            control[:, :2] = projection[key].project(control[:, :2])
            control_seconds = perf_counter()-tick
            tick = perf_counter()
            archived[:, :2] = projection[key].project(archived[:, :2])
            projection_seconds = perf_counter()-tick
            archived[:n, 2] -= ops.pressure_integrals@archived[:n, 2]/ops.pressure_integrals.sum()
            estimates = {'interpolation': (baseline, 0., 0.),
                         'projected_interpolation': (control, 0., control_seconds),
                         'archived_scaled_projected': (archived, archived_seconds, projection_seconds)}
            for kind, head in heads.items():
                tick = perf_counter()
                prediction = archived.copy()
                p = frame.graph_args[-2][:n, 2]+frame.scale*head(_features(frame, kind == 'pressure_patch'), frame.integrals)
                prediction[:n, 2] = (p-torch.dot(frame.integrals, p)/frame.integrals.sum()).numpy()
                estimates[kind] = prediction, archived_seconds+perf_counter()-tick, projection_seconds
            for kind, (prediction, seconds, projection_time) in estimates.items():
                row, previous[kind, key] = _measure(frame, fine, ops, wall, heats[key], previous[kind, key],
                    prediction, dict(inference_seconds=seconds, projection_seconds=projection_time), meta)
                rows[kind].append(row)
                fields[kind][key, frame.step] = prediction[:n, 2].copy()
    return rows, fields, projection_setup


def run_cavity_pressure(config_path, prior, output):
    import torch
    from physgraph.visualization.cavity_pressure import plot_pressure_comparison

    path, prior, output = map(Path, (config_path, prior, output))
    config = _pinned_config(path)
    seeds = config['seeds']
    if config['schema'] != 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('pressure development requires a supported schema and unique seeds')
    if min(config['width'], config['depth'], config['epochs']) < 1:
        raise ValueError('pressure development requires positive model and training sizes')
    training_pairs = {(r['coarse'], r['fine']) for r in config['cases'] if r['split'] == 'train'}
    development_pairs = {(r['coarse'], r['fine']) for r in config['cases'] if r['split'] == 'development'}
    if (not training_pairs or not development_pairs & training_pairs
            or not any(fine > max(pair[1] for pair in training_pairs) for _, fine in development_pairs)):
        raise ValueError('pressure development requires seen pairs and a strictly finer pair')
    historical = _archive_config(prior, config['prior_manifest_sha256'])
    protected = {physical_identity(c['rayleigh'], c['prandtl']) for c in historical['config']['cases']}
    protected.add(physical_identity(1000, .71))
    if any(physical_identity(c['rayleigh'], c['prandtl']) in protected for c in config['cases']):
        raise ValueError('pressure study overlaps a previously used cavity identity')
    before = environment_manifest()
    if before['git_dirty'] is not False:
        raise ValueError('cavity pressure study requires committed source')
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    write_pairs(config['cases'], dt=config['dt'], steps=config['steps'], output=output/'pairs')
    solve_seconds = perf_counter()-start
    tick = perf_counter()
    examples, cases = _prepare(output/'pairs')
    frames = _frames(examples, cases)
    transfer_seconds = perf_counter()-tick
    kinds = ('archived_scaled_projected', 'pressure_control', 'pressure_patch')
    records, controls, plot_examples, projections = [], {}, {}, {}
    for seed in config['seeds']:
        archived, archived_hash = _archived_model(prior, historical, seed)
        heads, fits = {}, {}
        for kind in kinds[1:]:
            heads[kind], fits[kind] = _fit(frames, seed, config, kind == 'pressure_patch', output/f'{kind}_{seed}.pt')
        rows, fields, projections[seed] = _evaluate(frames['development'], cases, archived, heads)
        controls = {key: rows[key] for key in ('interpolation', 'projected_interpolation')}
        records.extend(dict(kind=kind, seed=seed, rows=rows[kind], archived_checkpoint_sha256=archived_hash,
                            label_class='C + supervised', **fits.get(kind, {})) for kind in kinds)
        plot_examples[seed] = fields
    summary = _summarize(records, controls['projected_interpolation'], cases,
                         kinds=kinds, seeds=config['seeds'], **config['criteria'])
    plot_pressure_comparison(output, summary, plot_examples, cases)
    after = environment_manifest()
    if any(before[key] != after[key] for key in ('source_sha256', 'code_revision', 'git_dirty')):
        raise RuntimeError('source changed during cavity pressure study')
    return write_manifest(output/'manifest.json', config, dict(
        status='development_pass' if _kind_passes(summary, 'pressure_patch') else 'development_failed',
        controls=controls, runs=records, summary=summary, historical_manifest_sha256=config['prior_manifest_sha256'],
        dataset_sha256=digest(output/'pairs'/'dataset.json'), solve_and_archive_seconds=solve_seconds,
        transfer_and_feature_setup_seconds=transfer_seconds, projection_setup_seconds=projections,
        meshes={identity: dict(triangles=len(fine.space.mesh.triangles), velocity_dofs=2*len(fine.space.points),
                               pressure_temperature_dofs=len(fine.space.mesh.nodes))
                for identity, (_, fine, _, _) in cases.items()},
        torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
        cpu=platform.processor(), threads={key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope='coarse-solve-conditioned supervised reconstruction'), perf_counter()-start)
