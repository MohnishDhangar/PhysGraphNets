"""Reproducible bounded scalar PIGNN development experiments, not qualification."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.fem.elliptic import solve
from physgraph.io.manifest import write_manifest, environment_manifest
from physgraph.io.source_snapshot import snapshot_source
from physgraph.datasets.pignn import build_instance
from physgraph.training.pignn import prepare_sample, train, predict


def run(config, output):
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('experiment output must be empty')
    started = perf_counter()
    snapshot = snapshot_source(dest/'source.zip')
    try:
        return _execute(config, dest, snapshot)
    except Exception as exc:
        write_manifest(dest/'failure_manifest.json', config,
                       {'status': 'FAILED', 'exception': f'{type(exc).__name__}: {exc}', **snapshot},
                       perf_counter()-started)
        raise


def resolution_schedules(config):
    resolution_keys = {'resolution', 'mesh_resolutions', 'train_resolutions', 'validation_resolutions'}
    if not set(config) & resolution_keys:
        raise ValueError('a mesh resolution or resolution schedule is required')
    if 'resolution' in config and set(config) & {'mesh_resolutions', 'train_resolutions', 'validation_resolutions'}:
        raise ValueError('resolution cannot be combined with resolution schedules')
    if 'mesh_resolutions' in config and set(config) & {'train_resolutions', 'validation_resolutions'}:
        raise ValueError('mesh_resolutions cannot be combined with split schedules')
    common = config.get('mesh_resolutions', [config.get('resolution')])
    schedules = {
        'train': config.get('train_resolutions', common),
        'validation': config.get('validation_resolutions', common),
    }
    for split, schedule in schedules.items():
        if (not isinstance(schedule, list) or not schedule
                or any(type(n) is not int or n < 2 for n in schedule)
                or len(set(schedule)) != len(schedule)):
            raise ValueError(f'{split} mesh resolution schedule must be distinct integers >= 2')
    return schedules


def _execute(config, dest, snapshot):
    """Keep analytical/FEM evaluation downstream of checkpoint selection."""
    config = json.loads(json.dumps(config, allow_nan=False))
    required = {'train_instances', 'validation_instances', 'training'}
    allowed = required | {'resolution', 'mesh_resolutions', 'train_resolutions',
                          'validation_resolutions', 'features', 'validation_categories', 'numerical_only_steps'}
    if not required <= set(config) or set(config)-allowed:
        raise ValueError(f'configuration requires {sorted(required)} and accepts only {sorted(allowed)}')
    schedules = resolution_schedules(config)
    features = config.get('features', {})
    if set(features)-{'geometry_normalization', 'quadrature_operator', 'boundary_lifting'}:
        raise ValueError('unknown feature ablation')
    geometry_features = features.get('geometry_normalization', False)
    operator_features = features.get('quadrature_operator', False)
    boundary_lifting = features.get('boundary_lifting', False)
    if any(type(flag) is not bool for flag in (geometry_features, operator_features, boundary_lifting)):
        raise ValueError('feature ablations must be boolean')
    started = perf_counter()
    (dest/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    config_sha = hashlib.sha256((dest/'config.json').read_bytes()).hexdigest()
    settings = config['training']
    mode = settings.get('mode', 'physics')
    norm = settings.get('norm', 'energy')
    validation_norm = settings.get('validation_norm') or norm
    numerical_steps = config.get('numerical_only_steps', settings.get('correction_steps', 0))
    if type(numerical_steps) is not int or numerical_steps < 0:
        raise ValueError('numerical_only_steps must be a nonnegative integer')
    categories = config.get('validation_categories', ['unspecified']*len(config['validation_instances']))
    if (not isinstance(categories, list) or len(categories) != len(config['validation_instances'])
            or any(not isinstance(label, str) or not label for label in categories)):
        raise ValueError('validation categories must be provided in validation instance order')
    sample_sets, cases, metadata = {}, {}, {}
    with cpu_runtime(1):
        for split in ('train', 'validation'):
            sample_sets[split], cases[split], metadata[split] = [], [], []
            for index, parameters in enumerate(config[f'{split}_instances']):
                for resolution in schedules[split]:
                    identity, mesh, case = build_instance(parameters, resolution)
                    target = None if mode == 'physics' else solve(mesh, case.problem).values
                    needs_energy = norm == 'energy' or (split == 'validation' and validation_norm == 'energy')
                    sample = prepare_sample(identity, mesh, case.problem, target=target,
                                            energy_limit=1024 if needs_energy else 0,
                                            geometry_features=geometry_features,
                                            operator_features=operator_features, boundary_lifting=boundary_lifting)
                    sample_sets[split].append(sample); cases[split].append(case)
                    metadata[split].append(dict(specification=parameters, resolution=resolution,
                                                family=parameters.get('family', 'square'),
                                                category=categories[index] if split == 'validation' else 'training'))
        preparation_seconds = perf_counter()-started
        train(**config['training'], training=sample_sets['train'], validation=sample_sets['validation'], output=dest/'training')
        selected = perf_counter()
        checkpoint = dest/'training/checkpoint.pt'
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        state = torch.load(checkpoint, weights_only=True)
        from physgraph.training.pignn import make_pignn_model
        model = make_pignn_model(state['config']['width'], state['config']['depth'], state['config']['architecture'],
                                 state['config'].get('correction_steps', 0),
                                 state['config'].get('coarse_size', 0),
                                 state['config'].get('node_feature_count', 9),
                                 state['config'].get('edge_feature_count', 8))
        model.coarse_size = state['config'].get('coarse_size', 0)
        model.load_state_dict(state['best_model']); model.eval()
        normal = [torch.tensor(a, dtype=torch.float64) for a in state['config']['normalization']]
        rows = []
        diagnostic_rows = []
        plot_candidates = []
        from physgraph.evaluation.pignn import evaluate_prediction
        from physgraph.visualization.pignn_diagnostics import diagnostic_figure
        for split in ('train', 'validation'):
            for index, (sample, case) in enumerate(zip(sample_sets[split], cases[split])):
                with torch.no_grad():
                    cold = perf_counter()
                    predicted = predict(model, sample, normal)
                    cold_seconds = perf_counter()-cold
                    times = []
                    for _ in range(5):
                        tick = perf_counter(); predict(model, sample, normal); times.append(perf_counter()-tick)
                measured, reference = evaluate_prediction(sample, case, predicted.numpy())
                measured['weak_loss'] = sample.operator.loss(predicted, norm).item()
                measured['normalized_weak_residual'] = sample.operator.loss(predicted, 'mass').sqrt().item()
                from physgraph.models.fem_messages import local_fem_correction, two_level_correction
                numerical_start = perf_counter()
                zero = torch.zeros_like(sample.operator.values)
                if 'numerical_only_steps' not in config and model.coarse_size:
                    numerical_only = two_level_correction(zero, sample.operator, sample.nodes, model.correction_steps, model.coarse_size)
                else:
                    numerical_only = local_fem_correction(zero, sample.operator, numerical_steps)
                numerical_seconds = perf_counter()-numerical_start
                numerical_metrics, _ = evaluate_prediction(sample, case, numerical_only.numpy(), reference=reference)
                measured['numerical_only'] = {k: numerical_metrics[k] for k in ('relative_fem_l2', 'relative_fem_h1', 'max_dirichlet_error')}
                measured['numerical_only_cached_seconds'] = numerical_seconds
                measured.update(metadata[split][index], split=split, identity=sample.identity,
                                case=case.problem.name, free_dofs=len(sample.operator.free),
                                cold_cached_input_seconds=cold_seconds, warm_cached_input_seconds=float(np.median(times)))
                residual = reference.assembly.stiffness @ predicted.numpy()-reference.assembly.load
                np.savez_compressed(dest/f'{split}_{index}_diagnostics.npz', nodes=sample.mesh.nodes,
                                    triangles=sample.mesh.triangles, prediction=predicted.numpy(),
                                    reference=reference.values, residual=residual, dirichlet_mask=sample.operator.prescribed.numpy())
                free_residual = residual.copy(); free_residual[sample.operator.prescribed.numpy()] = 0.
                if config['training'].get('seed', 0) == 0:
                    diagnostic_figure(dest/f'{split}_{index}_diagnostics.png', sample.mesh, predicted.numpy(), reference.values, free_residual)
                if split == 'validation':
                    plot_candidates.append((measured['relative_fem_h1'], sample.mesh, predicted.numpy(), reference.values, free_residual))
                diagnostic_rows.append(measured)
        worst = max(plot_candidates, key=lambda row: row[0])
        diagnostic_figure(dest/'worst_validation.png', *worst[1:])
        for measured in diagnostic_rows:
            if measured['split'] == 'validation':
                rows.append({key: measured[key] for key in ('identity', 'family', 'resolution', 'category',
                             'nodes', 'triangles', 'free_dofs', 'normalized_weak_residual',
                             'relative_fem_l2', 'relative_fem_h1', 'weak_loss',
                             'assembled_residual_absolute', 'max_dirichlet_error')})
        history = state['history']
        smoke_passed = (history[-1]['training_loss'] < history[0]['training_loss']
                        and all(r['max_dirichlet_error'] == 0 for r in rows))
    if environment_manifest()['source_sha256'] != snapshot['launch_source_sha256']:
        raise RuntimeError('source changed during experiment; preserve and rerun in a new directory')
    return write_manifest(dest/'manifest.json', config | {'config_sha256': config_sha,
                          'checkpoint_sha256': checkpoint_sha, **snapshot},
                          {'status': 'TESTED' if smoke_passed else 'FAILED',
                           'smoke_criteria': 'final training objective < initial; exact Dirichlet values',
                           'smoke_passed': smoke_passed, 'scientific_qualification': 'PENDING',
                           'validation': rows, 'test_evaluated': False,
                           'diagnostics': diagnostic_rows, 'numerical_only_steps': numerical_steps,
                           'preparation_seconds': preparation_seconds,
                           'training_and_export_seconds': selected-started-preparation_seconds,
                           'evaluation_seconds': perf_counter()-selected,
                           'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                           'memory_method': 'Linux process lifetime high-water RSS; includes imports and evaluation'},
                          perf_counter()-started)
