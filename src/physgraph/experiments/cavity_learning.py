"""Bounded CPU FEM interpolation and graph reconstruction comparison."""
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.datasets.cavity_pairs import digest, load_pairs, prolongation, write_pairs
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.quadrature import triangle_rule
from physgraph.fem.geometry import element_geometry
from physgraph.fem.stokes_boundary import stokes_facets
from physgraph.io.manifest import environment_manifest, write_manifest


def _prepare(directory):
    import torch
    from physgraph.models.cavity import cavity_graph

    examples, cases = {'train': [], 'development': []}, {}
    for row, coarse, fine in load_pairs(directory):
        coarse_graph, fine_graph = cavity_graph(coarse.space), cavity_graph(fine.space)
        matrix = prolongation(coarse.space, fine.space.points).tocoo()
        mapping = torch.sparse_coo_tensor(np.vstack((matrix.row, matrix.col)), matrix.data, matrix.shape).coalesce()
        ops = FlowOperators(fine.space, row['prandtl'], 4)
        mesh = fine.space.mesh
        wall_extract = np.zeros(len(mesh.nodes))
        for facet in stokes_facets(mesh):
            if facet.tag == 'left':
                tri = mesh.triangles[facet.cell]
                _, gradients = element_geometry(mesh.nodes[tri])
                wall_extract[tri] += facet.length*(gradients @ facet.normal)
        cases[row['identity']] = (row, fine, ops, wall_extract)
        for i, time in enumerate(fine.times[1:]):
            fields = torch.from_numpy(coarse.p2_fields(i))
            baseline = torch.sparse.mm(mapping, fields)
            target = torch.from_numpy(fine.p2_fields(i))
            parameters = torch.tensor([row['rayleigh']/1000., row['prandtl'], time], dtype=torch.float64)
            examples[row['split']].append((row['identity'], i, (coarse_graph, fine_graph,
                                                            mapping, fields, baseline, parameters), target))
    return examples, cases


def _norm(values, mass):
    if values.ndim == 1:
        return float(np.sqrt(max(0., values @ (mass @ values))))
    return float(np.sqrt(max(0., np.sum(values*(mass @ values)))))


def _cavity_metrics(prediction, target, ops, wall_extract):
    mesh = ops.space.mesh
    count = len(mesh.nodes)
    velocity = prediction[:, :2]
    delta = prediction-target
    du = delta[:, :2]
    scalar = {}
    basis, _ = triangle_rule(ops.quadrature_order)
    for name, component in (('pressure', 2), ('temperature', 3)):
        # P2 quadrature coordinates with an exactly linear P1 reconstruction.
        values = delta[:count, component][mesh.triangles]
        norm = np.sqrt(np.sum(ops.weights*(values @ basis.T)**2))
        scalar[name+'_l2'] = float(norm)
    return dict(velocity_l2=_norm(du, ops.mass_scalar), **scalar,
                weak_divergence=float(np.linalg.norm(ops.divergence@velocity.T.ravel())),
                max_wall_velocity=float(np.max(np.abs(velocity[ops.space.boundary]))),
                max_wall_temperature_error=float(np.max(np.abs(delta[:count, 3][
                    np.isclose(mesh.nodes[:, 0], 0.) | np.isclose(mesh.nodes[:, 0], 1.)]))),
                pressure_mean=float(ops.pressure_integrals@prediction[:count, 2]/ops.pressure_integrals.sum()),
                absolute_hot_wall_nusselt_error=float(abs(wall_extract@delta[:count, 3])))


def _evaluate(model, development, cases):
    import torch

    history = []
    with torch.no_grad():
        for identity, i, args, target in development:
            metadata, fine, ops, wall = cases[identity]
            start = perf_counter()
            prediction = args[-2] if model is None else model(*args)
            prediction = prediction.numpy()
            elapsed = perf_counter()-start
            history.append(dict(identity=identity, coarse=metadata['coarse'], fine=metadata['fine'],
                                time=float(fine.times[i+1]),
                                inference_seconds=elapsed,
                                **_cavity_metrics(prediction, target.numpy(), ops, wall)))
    return history


def _train(kind, seed, examples, cases, config, directory):
    import torch
    from physgraph.models.cavity import CavityReconstruction

    torch.manual_seed(seed)
    training, development = examples['train'], examples['development']
    fields = torch.cat([args[-2] for _, _, args, _ in training])
    residual = torch.cat([target-args[-2] for _, _, args, target in training])
    rms = lambda array: torch.sqrt(torch.mean(array**2, dim=0)).clamp_min(1e-8)
    model = CavityReconstruction(config['width'], config['depth'], two_level=kind == 'two_level',
                                 field_scale=rms(fields), correction_scale=rms(residual))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    start = perf_counter()
    curves, best = [], float('inf')
    path = directory/f'{kind}_seed{seed}.pt'
    for epoch in range(1, config['epochs']+1):
        train_loss = []
        for i in torch.randperm(len(training)).tolist():
            _, _, args, answer = training[i]
            optimizer.zero_grad(set_to_none=True)
            score = torch.mean(((model(*args)-answer)/model.correction_scale)**2)
            if not torch.isfinite(score):
                raise RuntimeError('nonfinite cavity model loss')
            score.backward()
            optimizer.step()
            train_loss.append(float(score.detach()))
        with torch.no_grad():
            validation = float(np.mean([float(torch.mean(((model(*args)-y)/model.correction_scale)**2))
                                        for _, _, args, y in development]))
        curves.append(dict(epoch=epoch, train=float(np.mean(train_loss)), development=validation))
        if validation < best:
            best, selected = validation, epoch
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return dict(kind=kind, seed=seed, label_class='C + supervised', selected_epoch=selected,
                epochs=curves, train_seconds=perf_counter()-start,
                parameters=sum(p.numel() for p in model.parameters()), checkpoint=path.name,
                sha256=digest(path), rows=_evaluate(model, development, cases))


_ERRORS = ('velocity_l2', 'pressure_l2', 'temperature_l2')
_MEANS = (*_ERRORS, 'weak_divergence', 'absolute_hot_wall_nusselt_error')
_REQUIRED = (*_MEANS, 'max_wall_velocity', 'max_wall_temperature_error', 'pressure_mean')


def _checked_frames(rows, expected_times, pair):
    if any((row.get('coarse'), row.get('fine')) != pair for row in rows):
        return 'unexpected mesh pair'
    times = [row.get('time') for row in rows]
    if len(times) != len(expected_times) or set(times) != set(expected_times):
        return 'missing, duplicate, or unexpected solved time'
    for key in _REQUIRED:
        values = [row.get(key) for row in rows]
        if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in values):
            return f'missing or nonfinite metric {key}'
        if key != 'pressure_mean' and any(value < 0 for value in values):
            return f'negative norm {key}'
    return None


def _summarize(records, baseline, cases, *, kinds, seeds, max_divergence, max_boundary, min_improvement):
    expected = {identity for identity, data in cases.items() if data[0]['split'] == 'development'}
    expected_runs = {(kind, seed) for kind in kinds for seed in seeds}
    if not expected or not expected_runs:
        raise ValueError('cavity development requires declared cases, variants and seeds')
    if any((r['kind'], r['seed']) not in expected_runs for r in records):
        raise ValueError('unexpected cavity variant or seed')
    if any(r.get('identity') not in expected for r in baseline):
        raise ValueError('unexpected cavity interpolation identity')
    summary = []
    for kind, seed in sorted(expected_runs):
        runs = [r for r in records if (r['kind'], r['seed']) == (kind, seed)]
        rows = runs[0]['rows'] if len(runs) == 1 else []
        unexpected = any(r.get('identity') not in expected for r in rows)
        for identity in sorted(expected):
            metadata, fine, *_ = cases[identity]
            pair = metadata['coarse'], metadata['fine']
            expected_times = fine.times[1:]
            field_rows = [r for r in rows if r.get('identity') == identity]
            control = [r for r in baseline if r.get('identity') == identity]
            errors = []
            if len(runs) != 1 or unexpected:
                errors.append('missing or duplicate variant/seed run' if len(runs) != 1
                              else 'unexpected prediction identity')
            else:
                reason = _checked_frames(field_rows, expected_times, pair)
                if reason:
                    errors.append(f'prediction: {reason}')
            reason = _checked_frames(control, expected_times, pair)
            if reason:
                errors.append(f'interpolation: {reason}')
            checks = dict(complete=not errors, accuracy=False, continuity=False, boundary=False)
            means, base, ratios = {}, {}, {}
            if checks['complete']:
                means = {key: float(np.mean([r[key] for r in field_rows])) for key in _MEANS}
                base = {key: float(np.mean([r[key] for r in control])) for key in _MEANS}
                ratios = {key: means[key]/base[key] if base[key] else None for key in _ERRORS}
                checks['accuracy'] = all(means[k] <= (1-min_improvement)*base[k] for k in _ERRORS)
                checks['continuity'] = max(r['weak_divergence'] for r in field_rows) <= max_divergence
                checks['boundary'] = max(max(r['max_wall_velocity'], r['max_wall_temperature_error'])
                                         for r in field_rows) <= max_boundary
                errors.extend(key for key, passed in checks.items() if not passed)
            summary.append(dict(kind=kind, seed=seed, identity=identity, coarse=pair[0], fine=pair[1],
                rayleigh=metadata['rayleigh'], prandtl=metadata['prandtl'], error_ratios=ratios,
                fine_error_means=means, interpolation_error_means=base, checks=checks, issues=errors))
    return summary


def _kind_passes(summary, kind):
    cells = [row for row in summary if row['kind'] == kind]
    return bool(cells) and all(all(row['checks'].values()) for row in cells)


def run_cavity_learning(config_path, output):
    import torch

    path, output = Path(config_path), Path(output)
    digest_value = digest(path)
    if digest_value != path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('cavity learning protocol checksum mismatch')
    config = json.loads(path.read_text())
    seeds = config['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or config['epochs'] < 1:
        raise ValueError('development comparison requires unique seeds and at least one epoch')
    source = environment_manifest()
    if source['git_dirty'] is not False:
        raise ValueError('cavity learning requires committed source')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    begin = perf_counter()
    dataset = output/'pairs'
    write_pairs(config['cases'], dt=config['dt'], steps=config['steps'], output=dataset)
    data_seconds = perf_counter()-begin
    setup = perf_counter()
    examples, cases = _prepare(dataset)
    preparation_seconds = perf_counter()-setup
    baseline = _evaluate(None, examples['development'], cases)
    records = []
    kinds = ('single_level', 'two_level')
    for kind in kinds:
        for seed in config['seeds']:
            record = _train(kind, seed, examples, cases, config, output)
            records.append(record)
            print(f"{kind} seed {seed}: epoch {record['selected_epoch']}; {record['train_seconds']:.2f} s", flush=True)
    result = _summarize(records, baseline, cases, kinds=kinds, seeds=seeds, **config['criteria'])
    after = environment_manifest()
    if after['source_sha256'] != source['source_sha256'] or after['git_dirty'] is not False:
        raise RuntimeError('source changed during the cavity learning run')
    status = 'development_pass' if any(_kind_passes(result, kind) for kind in kinds) else 'development_failed'
    manifest = write_manifest(output/'manifest.json', dict(config, sha256=digest_value), dict(
        status=status, baseline=baseline, runs=records, summary=result,
        dataset_sha256=digest(dataset/'dataset.json'), dataset_seconds=data_seconds,
        preparation_seconds=preparation_seconds, peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_threads=torch.get_num_threads(), torch_version=torch.__version__,
        scope='coarse-solve-conditioned spacetime reconstruction, no autonomous learned rollout'),
        perf_counter()-begin)
    files = sorted(f for f in output.rglob('*') if f.is_file())
    (output/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.relative_to(output)}\n' for f in files))
    return manifest
