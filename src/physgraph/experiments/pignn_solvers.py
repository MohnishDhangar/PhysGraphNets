"""Reproducible mesh-scaling study for conventional P1 residual solvers."""
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.evaluation.pignn import evaluate_prediction
from physgraph.fem.elliptic import solve
from physgraph.io.manifest import write_manifest
from physgraph.io.source_snapshot import snapshot_source
from physgraph.losses.weak_form import prepare_weak_form
from physgraph.models.fem_messages import (local_fem_correction, conjugate_gradient_correction,
    multilevel_fem_correction, multilevel_pcg_correction, prepare_multilevel_hierarchy)
from physgraph.training.pignn import prepare_sample


def run_solver_scaling(config, output):
    config = json.loads(json.dumps(config, allow_nan=False))
    if set(config) != {'resolutions', 'cases', 'criteria'}:
        raise ValueError('solver scaling config requires resolutions, cases and criteria')
    if not config['resolutions'] or any(type(n) is not int or n < 2 for n in config['resolutions']):
        raise ValueError('resolutions must be integers >= 2')
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('solver scaling output must be empty')
    (dest/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    source = snapshot_source(dest/'source.zip')
    rows = []
    started = perf_counter()
    with cpu_runtime(1):
        for n in config['resolutions']:
            for case_config in config['cases']:
                preparation_start = perf_counter()
                identity, mesh, case = build_instance(case_config['instance'], n)
                sample = prepare_sample(identity, mesh, case.problem, energy_limit=0)
                weak_preparation_seconds = perf_counter()-preparation_start
                reference_start = perf_counter()
                reference = solve(mesh, case.problem)
                fem_reference_seconds = perf_counter()-reference_start
                operator = sample.operator
                zero_field = torch.zeros_like(operator.values)
                rtol = float(config['criteria']['linear_rtol'])
                atol = float(config['criteria']['linear_atol'])
                results = {}

                def record(name, fn):
                    tick = perf_counter()
                    field, status = fn()
                    seconds = perf_counter()-tick
                    metrics, _ = evaluate_prediction(sample, case, field.detach().numpy(), reference=reference)
                    results[name] = {'seconds': seconds, **status,
                        'relative_fem_l2': metrics['relative_fem_l2'],
                        'relative_fem_h1': metrics['relative_fem_h1'],
                        'relative_analytical_l2': metrics['analytical_prediction']['relative_l2'],
                        'relative_analytical_h1': metrics['analytical_prediction']['relative_h1_seminorm'],
                        'max_dirichlet_error': metrics['max_dirichlet_error'],
                        'relative_equation_residual': metrics['relative_equation_residual']}
                    np.savez_compressed(dest/f'{case_config["name"]}_n{n}_{name}.npz',
                                        nodes=mesh.nodes, triangles=mesh.triangles,
                                        field=field.detach().numpy(), reference=reference.values)

                jacobi_steps = int(config['criteria']['fixed_jacobi_steps'])
                record('jacobi_zero', lambda: (local_fem_correction(zero_field, operator, jacobi_steps),
                    {'iterations': jacobi_steps, 'converged': None, 'initialization': 'zero'}))
                record('cg_zero', lambda: conjugate_gradient_correction(
                    zero_field, operator, rtol=rtol, atol=atol))
                cache_misses = prepare_multilevel_hierarchy.cache_info().misses
                hierarchy_start = perf_counter()
                hierarchy, coarse = prepare_multilevel_hierarchy(operator, sample.nodes,
                    int(config['criteria']['coarse_size']), float(config['criteria']['coarse_fraction']))
                hierarchy_seconds = (perf_counter()-hierarchy_start if
                    prepare_multilevel_hierarchy.cache_info().misses > cache_misses else 0.)
                record('multigrid_zero', lambda: multilevel_fem_correction(
                    zero_field, operator, sample.nodes, rtol=float(config['criteria']['multigrid_rtol']),
                    atol=atol, max_cycles=int(config['criteria']['max_vcycles']),
                    coarse_size=int(config['criteria']['coarse_size']),
                    coarse_fraction=float(config['criteria']['coarse_fraction'])))
                record('multilevel_pcg_zero', lambda: multilevel_pcg_correction(
                    zero_field, operator, sample.nodes, rtol=rtol, atol=atol,
                    coarse_size=int(config['criteria']['coarse_size']),
                    coarse_fraction=float(config['criteria']['coarse_fraction'])))
                rows.append({'case': case_config['name'], 'family': case_config['instance'].get('family', 'square'),
                    'identity': identity, 'resolution': n, 'nodes': len(mesh.nodes),
                    'elements': len(mesh.triangles), 'free_dofs': len(operator.free),
                    'weak_operator_preparation_seconds': weak_preparation_seconds,
                    'fem_reference_solve_seconds': fem_reference_seconds,
                    'hierarchy_construction_seconds': hierarchy_seconds,
                    'hierarchy_sizes': [int(a.shape[0]) for a, _ in hierarchy]+[int(coarse.shape[0])],
                    'solvers': results})
    report = write_manifest(dest/'manifest.json', config | source,
        {'status': 'TESTED' if all(r['solvers']['cg_zero']['converged'] and
                                  r['solvers']['multilevel_pcg_zero']['converged'] and
                                  r['solvers']['multigrid_zero']['converged'] for r in rows) else 'FAILED',
         'rows': rows, 'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         'precision': 'float64', 'device': 'cpu', 'test_evaluated': False}, perf_counter()-started)
    _plot_scaling(dest/'solver_scaling.png', rows)
    return report


def _plot_scaling(path, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    families = sorted({row['family'] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for family in families:
        subset = sorted((row for row in rows if row['family'] == family), key=lambda row: row['free_dofs'])
        x = [row['free_dofs'] for row in subset]
        axes[0].plot(x, [row['solvers']['cg_zero']['iterations'] for row in subset], 'o-', label=f'{family}: Jacobi PCG')
        axes[0].plot(x, [row['solvers']['multilevel_pcg_zero']['iterations'] for row in subset], 's--', label=f'{family}: Galerkin PCG')
        axes[1].plot(x, [row['solvers']['cg_zero']['seconds'] for row in subset], 'o-', label=f'{family}: Jacobi PCG')
        axes[1].plot(x, [row['solvers']['multilevel_pcg_zero']['seconds'] for row in subset], 's--', label=f'{family}: Galerkin PCG')
    axes[0].set(xlabel='Free degrees of freedom', ylabel='Iterations', title='Convergence work')
    axes[1].set(xlabel='Free degrees of freedom', ylabel='CPU seconds', title='Warm solver time')
    for ax in axes:
        ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=.25)
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=180)
    plt.close(fig)
