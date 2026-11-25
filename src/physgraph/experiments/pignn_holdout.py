"""One-time frozen-checkpoint evaluation on a separately checksummed protocol."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.core.types import Mesh2D
from physgraph.datasets.pignn import build_instance
from physgraph.evaluation.acceptance import error_statistics, qualification_values, validate_grouped_criteria
from physgraph.evaluation.pignn import evaluate_prediction
from physgraph.experiments.pignn import resolution_schedules
from physgraph.experiments.pignn_study import resolve_variant
from physgraph.fem.elliptic import solve
from physgraph.io.manifest import write_manifest, environment_manifest
from physgraph.io.source_snapshot import snapshot_source
from physgraph.training.pignn import prepare_sample, make_pignn_model, predict
from physgraph.models.fem_messages import (local_fem_correction, conjugate_gradient_correction,
    multilevel_fem_correction, multilevel_pcg_correction, prepare_multilevel_hierarchy)
from physgraph.visualization.pignn_diagnostics import diagnostic_figure


def assess_rows(rows, criteria):
    validate_grouped_criteria(criteria)
    result = {}
    for metric, thresholds in criteria.items():
        values = qualification_values(rows, metric)
        worst = int(values.argmax())
        statistics = error_statistics(values)
        result[metric] = statistics | {'passed': all(statistics[k] <= v for k, v in thresholds.items()),
                                       'worst_case': rows[worst].get('case'), 'worst_seed': rows[worst].get('seed')}
    return {'metrics': result, 'passed': all(value['passed'] for value in result.values())}


def evaluate_holdout(study, variant, protocol, expected_sha256, output):
    dest = Path(output)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('holdout output must be empty')
    started = perf_counter()
    try:
        return _evaluate_holdout(study, variant, protocol, expected_sha256, output)
    except Exception as exc:
        if (dest/'source.zip').exists():
            write_manifest(dest/'failure_manifest.json', {'study': str(study), 'variant': variant,
                           'protocol_sha256': expected_sha256},
                           {'status': 'FAILED', 'exception': f'{type(exc).__name__}: {exc}'}, perf_counter()-started)
        raise


def _evaluate_holdout(study, variant, protocol, expected_sha256, output):
    study, protocol, dest = Path(study), Path(protocol), Path(output)
    protocol_bytes = protocol.read_bytes()
    actual_sha = hashlib.sha256(protocol_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError('locked protocol checksum mismatch')
    config = json.loads(protocol_bytes)
    validate_grouped_criteria(config.get('criteria'))
    resolutions = config.get('resolutions')
    if (not isinstance(resolutions, list) or not resolutions
            or any(type(n) is not int or n < 2 for n in resolutions)
            or len(set(resolutions)) != len(resolutions)):
        raise ValueError('holdout requires distinct resolutions >= 2')
    cases = config.get('cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('holdout cases must be nonempty')
    names = [case.get('name') for case in cases]
    if (any(not isinstance(name, str) or not name or Path(name).name != name or name in {'.', '..'}
            for name in names) or len(set(names)) != len(names)):
        raise ValueError('holdout case names must be unique filename components')
    development = json.loads((study/'config.json').read_text())
    seeds = config['seeds']
    if (seeds != development['seeds'] or not isinstance(seeds, list) or len(seeds) < 5
            or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('holdout requires all declared development seeds')
    if variant not in development['variants']:
        raise ValueError('variant not declared in development study')
    known = set()
    for overrides in development['variants'].values():
        resolved = resolve_variant(development['experiment'], overrides)
        schedules = resolution_schedules(resolved)
        for split in ('train', 'validation'):
            known.update(build_instance(spec, schedules[split][0])[0]
                         for spec in resolved[f'{split}_instances'])
    holdout_ids = [build_instance(case['instance'], resolutions[0])[0] for case in cases]
    if len(set(holdout_ids)) != len(holdout_ids) or known & set(holdout_ids):
        raise ValueError('holdout physical identities overlap or duplicate development identities')
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('holdout output must be empty')
    source = snapshot_source(dest/'source.zip')
    (dest/'protocol.json').write_bytes(protocol_bytes)
    started = perf_counter(); rows = []; worst_fields = {}
    prepared = {}
    solver_settings = config.get('solver_comparison')
    with cpu_runtime(1):
        for seed in config['seeds']:
            path = study/variant/f'seed_{seed}'/'training/checkpoint.pt'
            construction_start = perf_counter()
            state = torch.load(path, weights_only=True, map_location='cpu')
            cfg = state['config']
            model = make_pignn_model(cfg['width'], cfg['depth'], cfg['architecture'],
                                     cfg.get('correction_steps', 0), cfg.get('coarse_size', 0),
                                     cfg.get('node_feature_count', 9), cfg.get('edge_feature_count', 8))
            model.load_state_dict(state['best_model']); model.eval()
            model_construction_seconds = perf_counter()-construction_start
            normalization = [torch.tensor(a, dtype=torch.float64) for a in cfg['normalization']]
            training_manifest = path.parent/'manifest.json'
            training_seconds = (json.loads(training_manifest.read_text()).get('elapsed_seconds')
                                if training_manifest.exists() else None)
            for n in config['resolutions']:
                for case_config in config['cases']:
                    key = (n, case_config['name'])
                    if key not in prepared:
                        mesh_start = perf_counter()
                        identity, mesh, case = build_instance(case_config['instance'], n)
                        mesh_construction_seconds = perf_counter()-mesh_start
                        tick = perf_counter()
                        sample = prepare_sample(identity, mesh, case.problem, energy_limit=0,
                                                geometry_features=cfg.get('geometry_features', False),
                                                operator_features=cfg.get('operator_features', False),
                                                boundary_lifting=cfg.get('boundary_lifting', False))
                        operator_preparation_seconds = perf_counter()-tick
                        preparation_seconds = mesh_construction_seconds+operator_preparation_seconds
                        reference_start = perf_counter()
                        reference = solve(mesh, case.problem)
                        reference_solve_seconds = perf_counter()-reference_start
                        prepared[key] = (sample, case, preparation_seconds, mesh_construction_seconds,
                                         operator_preparation_seconds, reference, reference_solve_seconds)
                    (sample, case, preparation_seconds, mesh_construction_seconds,
                     operator_preparation_seconds, reference, reference_solve_seconds) = prepared[key]
                    with torch.no_grad():
                        tick = perf_counter(); raw_prediction = predict(model, sample, normalization,
                                                                         apply_correction=False)
                        raw_inference_seconds = perf_counter()-tick
                        tick = perf_counter(); prediction = predict(model, sample, normalization)
                        first_seconds = perf_counter()-tick
                        timings = []
                        for _ in range(5):
                            tick = perf_counter(); predict(model, sample, normalization); timings.append(perf_counter()-tick)
                    metrics, _ = evaluate_prediction(sample, case, prediction.numpy(), reference=reference)
                    raw_metrics, _ = evaluate_prediction(sample, case, raw_prediction.numpy(), reference=reference)
                    metrics['raw_neural_prediction'] = {
                        'relative_fem_l2': raw_metrics['relative_fem_l2'],
                        'relative_fem_h1': raw_metrics['relative_fem_h1'],
                        'relative_analytical_l2': raw_metrics['analytical_prediction']['relative_l2'],
                        'relative_analytical_h1': raw_metrics['analytical_prediction']['relative_h1_seminorm'],
                        'max_dirichlet_error': raw_metrics['max_dirichlet_error']}
                    metrics['corrected_pignn_output'] = {
                        'relative_fem_l2': metrics['relative_fem_l2'],
                        'relative_fem_h1': metrics['relative_fem_h1'],
                        'relative_analytical_l2': metrics['analytical_prediction']['relative_l2'],
                        'relative_analytical_h1': metrics['analytical_prediction']['relative_h1_seminorm'],
                        'max_dirichlet_error': metrics['max_dirichlet_error']}
                    solver_results, solver_fields = {}, {}
                    if solver_settings is not None:
                        rtol = float(solver_settings['rtol'])
                        atol = float(solver_settings['atol'])
                        zero = torch.zeros_like(sample.operator.values)
                        def record_solver(name, function):
                            solve_start = perf_counter()
                            field, solver_stats = function()
                            seconds = perf_counter()-solve_start
                            measured, _ = evaluate_prediction(sample, case, field.detach().numpy(),
                                                              reference=reference)
                            solver_fields[name] = field.detach().numpy()
                            solver_results[name] = {**solver_stats, 'seconds': seconds,
                                'relative_fem_l2': measured['relative_fem_l2'],
                                'relative_fem_h1': measured['relative_fem_h1'],
                                'max_dirichlet_error': measured['max_dirichlet_error']}
                        steps = int(solver_settings['fixed_jacobi_steps'])
                        record_solver('jacobi_zero', lambda: (local_fem_correction(
                            zero, sample.operator, steps), {'steps': steps, 'initialization': 'zero'}))
                        record_solver('jacobi_neural', lambda: (local_fem_correction(
                            raw_prediction, sample.operator, steps), {'steps': steps, 'initialization': 'PIGNN'}))
                        record_solver('cg_zero', lambda: conjugate_gradient_correction(
                            zero, sample.operator, rtol=rtol, atol=atol))
                        record_solver('cg_neural', lambda: conjugate_gradient_correction(
                            raw_prediction, sample.operator, rtol=rtol, atol=atol))
                        misses_before = prepare_multilevel_hierarchy.cache_info().misses
                        hierarchy_start = perf_counter()
                        hierarchy, coarsest = prepare_multilevel_hierarchy(
                            sample.operator, sample.nodes, int(solver_settings['coarse_size']),
                            float(solver_settings['coarse_fraction']))
                        hierarchy_seconds = (perf_counter()-hierarchy_start if
                            prepare_multilevel_hierarchy.cache_info().misses > misses_before else 0.)
                        solver_results['hierarchy'] = {'sizes': [int(a.shape[0]) for a, _ in hierarchy]+
                            [int(coarsest.shape[0])], 'construction_seconds': hierarchy_seconds}
                        record_solver('multigrid_zero', lambda: multilevel_fem_correction(
                            zero, sample.operator, sample.nodes, rtol=float(solver_settings['multigrid_rtol']),
                            atol=atol, max_cycles=int(solver_settings['max_vcycles']),
                            coarse_size=int(solver_settings['coarse_size']),
                            coarse_fraction=float(solver_settings['coarse_fraction'])))
                        record_solver('multilevel_pcg_zero', lambda: multilevel_pcg_correction(
                            zero, sample.operator, sample.nodes, rtol=rtol, atol=atol,
                            coarse_size=int(solver_settings['coarse_size']),
                            coarse_fraction=float(solver_settings['coarse_fraction'])))
                        record_solver('multilevel_pcg_neural', lambda: multilevel_pcg_correction(
                            raw_prediction, sample.operator, sample.nodes, rtol=rtol, atol=atol,
                            coarse_size=int(solver_settings['coarse_size']),
                            coarse_fraction=float(solver_settings['coarse_fraction'])))
                        metrics['solver_comparison'] = solver_results
                    repetitions = config.get('performance_repetitions', [1, 10, 100])
                    amortized = {}
                    if training_seconds is not None:
                        for count in repetitions:
                            pignn_cost = (training_seconds+preparation_seconds+model_construction_seconds+
                                          count*float(np.median(timings)))
                            fem_cost = count*(mesh_construction_seconds+reference_solve_seconds)
                            amortized[str(count)] = {
                                'pignn_total_seconds': pignn_cost,
                                'pignn_seconds_per_solve': pignn_cost/count,
                                'fem_total_seconds': fem_cost,
                                'fem_seconds_per_solve': fem_cost/count,
                                'pignn_over_fem_cost_ratio': pignn_cost/max(fem_cost, 1e-30)}
                    row = dict(seed=seed, case=case_config['name'], category=case_config['category'], resolution=n,
                               family=case_config['instance'].get('family', 'square'), identity=sample.identity, **metrics,
                               mesh_nodes=len(sample.mesh.nodes), elements=len(sample.mesh.triangles),
                               free_dofs=len(sample.operator.free),
                               checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               preparation_seconds=preparation_seconds,
                               mesh_construction_seconds=mesh_construction_seconds,
                               pignn_operator_preparation_seconds=operator_preparation_seconds,
                               first_cached_call_seconds=first_seconds,
                               fem_reference_solve_seconds=reference_solve_seconds,
                               model_construction_seconds=model_construction_seconds,
                               training_seconds=training_seconds, raw_neural_inference_seconds=raw_inference_seconds,
                               warm_cached_call_seconds=float(np.median(timings)),
                               amortized_repeated_solve_costs=amortized)
                    if seed == config['seeds'][0]:
                        permutation = np.random.default_rng(20261117).permutation(len(sample.nodes))
                        inverse = np.argsort(permutation); mesh = sample.mesh
                        permuted = Mesh2D(mesh.nodes[permutation], inverse[mesh.triangles], mesh.boundary[permutation],
                                          None if mesh.boundary_edges is None else inverse[mesh.boundary_edges], mesh.boundary_edge_tags)
                        renamed = prepare_sample(sample.identity, permuted, case.problem, energy_limit=0,
                                                 geometry_features=cfg.get('geometry_features', False),
                                                 operator_features=cfg.get('operator_features', False),
                                                 boundary_lifting=cfg.get('boundary_lifting', False))
                        with torch.no_grad():
                            transformed = predict(model, renamed, normalization)
                        row['permutation_max_difference'] = float(np.max(np.abs(transformed.numpy()-prediction.numpy()[permutation])))
                    residual = reference.assembly.stiffness @ prediction.numpy()-reference.assembly.load
                    fields = {'prediction': prediction.numpy(), 'raw_neural_prediction': raw_prediction.numpy(),
                              'reference': reference.values, **solver_fields}
                    np.savez_compressed(dest/f"seed_{seed}_{n}_{case_config['name']}.npz", nodes=sample.mesh.nodes,
                                        triangles=sample.mesh.triangles, residual=residual,
                                        dirichlet_mask=sample.operator.prescribed.numpy(), **fields)
                    free_residual = residual.copy(); free_residual[sample.operator.prescribed.numpy()] = 0.
                    if n not in worst_fields or row['relative_fem_h1'] > worst_fields[n][0]:
                        worst_fields[n] = row['relative_fem_h1'], sample.mesh, prediction.numpy(), reference.values, free_residual
                    rows.append(row)
            write_manifest(dest/'progress.json', {'protocol_sha256': actual_sha, 'variant': variant},
                           {'completed_seeds': seed+1, 'rows': rows}, perf_counter()-started)
    expected = {(seed, resolution, name) for seed in seeds for resolution in resolutions for name in names}
    actual = {(row['seed'], row['resolution'], row['case']) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('missing or duplicate holdout evaluation cells')
    overall = assess_rows(rows, config['criteria'])
    by_resolution = {str(n): assess_rows([r for r in rows if r['resolution'] == n], config['criteria']) for n in config['resolutions']}
    by_seed = {str(seed): assess_rows([r for r in rows if r['seed'] == seed], config['criteria']) for seed in config['seeds']}
    by_category = {category: assess_rows([r for r in rows if r['category'] == category], config['criteria']) for category in sorted({r['category'] for r in rows})}
    by_geometry = {family: assess_rows([r for r in rows if r['family'] == family], config['criteria']) for family in sorted({r['family'] for r in rows})}
    by_seed_resolution = {str(seed): {str(n): assess_rows(
        [r for r in rows if r['seed'] == seed and r['resolution'] == n], config['criteria'])
        for n in config['resolutions']} for seed in config['seeds']}
    for n, data in worst_fields.items():
        diagnostic_figure(dest/f'worst_n{n}.png', *data[1:])
    if solver_settings is not None:
        _plot_solver_benchmarks(dest, rows)
    if environment_manifest()['source_sha256'] != source['launch_source_sha256']:
        raise RuntimeError('source changed during locked evaluation')
    all_seed_resolution_pass = all(result['passed'] for by_n in by_seed_resolution.values()
                                   for result in by_n.values())
    passed = (overall['passed'] and all(r['passed'] for r in by_resolution.values())
              and all(r['passed'] for r in by_seed.values()) and all_seed_resolution_pass
              and all(r['passed'] for r in by_category.values())
              and all(r['passed'] for r in by_geometry.values()))
    return write_manifest(dest/'manifest.json', {'study': str(study), 'variant': variant, 'protocol_sha256': actual_sha, **source},
                          {'status': 'QUALIFIED' if passed else 'FAILED', 'scope': 'only the declared discrete holdout protocol',
                           'overall': overall, 'per_resolution': by_resolution, 'per_seed': by_seed,
                           'per_seed_resolution': by_seed_resolution,
                           'all_seeds_passed_at_each_resolution': all_seed_resolution_pass,
                           'per_category': by_category, 'per_geometry': by_geometry, 'rows': rows,
                           'solver_controls_enabled': solver_settings is not None,
                           'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}, perf_counter()-started)


def _plot_solver_benchmarks(dest, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    resolutions = sorted({row['resolution'] for row in rows})
    methods = ('cg_zero', 'cg_neural', 'multilevel_pcg_zero', 'multilevel_pcg_neural')
    sizes, iterations, times = {}, {}, {}
    for resolution in resolutions:
        selected = [row for row in rows if row['resolution'] == resolution]
        sizes[resolution] = float(np.median([row['free_dofs'] for row in selected]))
        for method in methods:
            values = [row['solver_comparison'][method] for row in selected]
            iterations.setdefault(method, []).append(float(np.median([item['iterations'] for item in values])))
            times.setdefault(method, []).append(float(np.median([item['seconds'] for item in values])))
    x = [sizes[n] for n in resolutions]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for method in methods:
        axes[0].plot(x, iterations[method], 'o-', label=method.replace('_', ' '))
        axes[1].plot(x, times[method], 'o-', label=method.replace('_', ' '))
    axes[0].set(xlabel='Free degrees of freedom', ylabel='Iterations', title='Matched residual tolerance')
    axes[1].set(xlabel='Free degrees of freedom', ylabel='Warm CPU seconds', title='Solver-only timing')
    for axis in axes:
        axis.set_xscale('log'); axis.set_yscale('log'); axis.grid(True, which='both', alpha=.25)
        axis.legend(fontsize=7)
    fig.savefig(dest/'solver_cost_convergence.png', dpi=180)
    plt.close(fig)

    repetitions = sorted({int(k) for row in rows for k in row['amortized_repeated_solve_costs']})
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    neural, finite_element = [], []
    for count in repetitions:
        selected = [row['amortized_repeated_solve_costs'][str(count)] for row in rows]
        neural.append(float(np.median([item['pignn_seconds_per_solve'] for item in selected])))
        finite_element.append(float(np.median([item['fem_seconds_per_solve'] for item in selected])))
    ax.plot(repetitions, neural, 'o-', label='PIGNN training amortized')
    ax.plot(repetitions, finite_element, 's-', label='FEM solve')
    ax.set(xscale='log', yscale='log', xlabel='Repeated solves per trained model',
           ylabel='Seconds per solve', title='Measured costs with preprocessing')
    ax.grid(True, which='both', alpha=.25); ax.legend()
    fig.savefig(dest/'amortized_cost.png', dpi=180)
    plt.close(fig)
