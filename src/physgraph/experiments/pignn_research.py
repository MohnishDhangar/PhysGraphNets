"""Reproducible development-only scalar PIGNN research protocol."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.datasets.pignn_development import create_pool, specifications
from physgraph.evaluation.pignn_analysis import error_anatomy
from physgraph.experiments.pignn_fit_diagnostic import fit, prepare
from physgraph.experiments.pignn_nodal import direct_optimization, tripwire
from physgraph.io.manifest import environment_manifest, write_manifest


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _status(out, config, metrics, started):
    write_manifest(out/'manifest.json', config, metrics | {
        'test_evaluated': False, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    }, perf_counter()-started)


def _protocol(root, config):
    excluded, hashes = set(), {}
    for filename in config['protected_protocols']:
        path = root/filename
        digest = _sha(path)
        checksum = path.with_suffix('.sha256')
        if checksum.exists() and checksum.read_text().split()[0] != digest:
            raise ValueError(f'protected protocol checksum mismatch: {filename}')
        protocol = _read(path)
        n = protocol['resolutions'][0]
        excluded.update(build_instance(item['instance'], n)[0] for item in protocol['cases'])
        hashes[filename] = digest
    return excluded, hashes


def _patches():
    params = dict(offset=1.2, slopes=[.4, -.27], quadratic=[0., 0.], wave=0., frequency=[1., 1.],
                  diffusion=[1.3, 0., 0.], reaction=0.)
    return [(family, dict(spec, physics={'boundary_mode': spec['physics']['boundary_mode'],
                                          'heterogeneous_p1': params}))
            for family, spec in list(specifications(4, 2))[5:]]


def _archived_errors(history):
    records = []
    for objective in ('mass_residual', 'elementwise_potential'):
        for seed in range(5):
            path = history/'validation'/objective/f'seed_{seed}'
            manifest = _read(path/'manifest.json')
            for name, sha in [('config.json', 'config_sha256'), ('training/checkpoint.pt', 'checkpoint_sha256'),
                              ('source.zip', 'source_archive_sha256')]:
                if _sha(path/name) != manifest['config'][sha]:
                    raise ValueError(f'archived checksum mismatch: {path/name}')
            diagnostic_rows = [row for row in manifest['metrics']['diagnostics'] if row['split'] == 'validation']
            for index, row in enumerate(diagnostic_rows):
                example = prepare(row, row['resolution'])
                field_file = path/f'validation_{index}_diagnostics.npz'
                with np.load(field_file) as field:
                    np.testing.assert_array_equal(example.sample.mesh.triangles, field['triangles'])
                    np.testing.assert_array_equal(example.sample.mesh.nodes, field['nodes'])
                    np.testing.assert_array_equal(example.fem.values, field['reference'])
                    calculated = example.errors(field['prediction'])
                    np.testing.assert_allclose(calculated, (row['relative_fem_l2'], row['relative_fem_h1']), rtol=1e-12)
                    result = error_anatomy(example.sample.mesh, field['reference'], example.fem.assembly.boundary,
                                           field['prediction'], example.sample.operator.mass.numpy())
                records.append(row | result | dict(objective=objective, seed=seed, class_='L0',
                                                   local_hops=2, global_mean_exchange=True,
                                                   field_sha256=_sha(field_file)))
    return records


def _gates(rows, criteria, resolutions):
    from physgraph.experiments.pignn_holdout import assess_rows
    actual = [row for row in rows if row['split'] == 'dev']
    return {str(n): assess_rows([row for row in actual if row['resolution'] == n], criteria)
            for n in resolutions}


def _fit_runs(settings, pools, cfg, output, manifest_config, started):
    dev_resolutions = cfg['dev_resolutions']
    development = [prepare(row, n) for row in pools['dev'] for n in dev_resolutions]
    runs = []
    for setting in settings:
        training = [prepare(row, n, labels=setting.get('class') in ('L1','L2'))
                    for row in pools['train'][:setting['instances']] for n in setting['resolutions']]
        began = perf_counter()
        tag = setting['name']+f"_seed_{setting['seed']}"
        try:
            result = fit(training, development, setting, output/tag)
            result['cells'] = _gates(result['rows'], cfg['criteria'], dev_resolutions)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            result = {'status': 'FAILED', 'exception': f'{type(exc).__name__}: {exc}'}
        result |= {'settings': setting, 'runtime_seconds': perf_counter()-began,
                   'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
        runs.append(result)
        _status(output, manifest_config, {'status': 'RUNNING', 'runs': runs}, started)
        print(tag, result['status'], 'epochs', result.get('epochs'), flush=True)
    return runs


def _fit_diagnostics(cfg, pools, dest, manifest_config, history, started):
    tripwires = [tripwire(spec) | {'family': family} for family, spec in _patches()]
    if not all(row['passed'] for row in tripwires):
        _status(dest, manifest_config, {'status': 'FAILED_E0', 'E0': tripwires}, started)
        raise ArithmeticError('scalar FEM tripwire failed')
    _status(dest, manifest_config, {'status': 'RUNNING', 'E0': tripwires}, started)
    nodal = [record | {'family': row['family'], 'category': row['category']}
             for row in (pools['dev'][1], pools['dev'][7])
             for n in (3, 5, 7) for record in direct_optimization(row['specification'], n, cfg['nodal_caps'])]
    anatomy = _archived_errors(history)
    # Retain the immutable diagnostic bundle before the more expensive fit ladder.
    diagnostics = dict(E0=tripwires, E1=nodal, E3_E4=anatomy)
    path = dest/'numerics.json'
    path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+'\n')
    runs = _fit_runs(cfg['diagnostics'], pools, cfg, dest, manifest_config, started)
    return diagnostics | dict(runs=runs, numerics_sha256=_sha(path))


def _intervene(cfg, pools, dest, manifest_config, diagnosis, started):
    evidence = _read(diagnosis)
    if evidence['metrics']['status'] != 'COMPLETE' or not evidence['metrics'].get('runs'):
        raise ValueError('complete E0–E6 diagnostics before hypothesis trials')
    if evidence['config']['pool_sha256'] != manifest_config['pool_sha256']:
        raise ValueError('diagnostic and hypothesis development pools differ')
    if not (Path(__file__).resolve().parents[3]/'docs/validation/02_diagnosis.md').is_file():
        raise ValueError('write the diagnostic findings before the hypothesis trials')
    baseline = [row for row in evidence['metrics']['runs'] if row['settings']['name'] == 'matched_baseline']
    decisions, runs = [], []
    for name in ('H1', 'H2'):
        variants = _fit_runs(cfg['hypotheses'][name], pools, cfg, dest, manifest_config, started)
        runs.extend(variants)
        if len(variants) != len(baseline) or any('cells' not in row for row in variants+baseline):
            decisions.append(dict(hypothesis=name, promising=False, reason='incomplete or failed trials'))
            continue

        def mean_h1(results, n):
            return float(np.mean([row['cells'][str(n)]['metrics']['relative_fem_h1']['mean'] for row in results]))

        means = {str(n): [mean_h1(baseline, n), mean_h1(variants, n)] for n in cfg['dev_resolutions']}
        eligible = all(row['status'] == 'COMPLETED' for row in variants+baseline)
        promising = eligible and means['7'][1] <= means['7'][0]/2 and means['3'][1] <= means['3'][0]
        decisions.append(dict(hypothesis=name, promising=bool(promising), H1_baseline_then_variant=means))
    return {'runs': runs, 'decisions': decisions,
            'escalation_required': len(decisions) == 2 and not any(row['promising'] for row in decisions)}


def run_research(stage, config_path, output, *, history=None, diagnosis=None):
    root = Path(__file__).resolve().parents[3]
    env = environment_manifest()
    if env['git_dirty'] is not False:
        raise ValueError('commit research inputs before running experiments')
    config_path = Path(config_path)
    cfg = _read(config_path)
    dest = Path(output)
    dest.mkdir(parents=True)
    started = perf_counter()
    protected, protected_hashes = _protocol(root, cfg)
    pools, pool_sha = create_pool(cfg['pool'], protected)
    split_path = dest/'development_pool.json'
    split_path.write_text(json.dumps(pools, sort_keys=True, allow_nan=False)+'\n')
    manifest_config = dict(cfg, config_sha256=_sha(config_path), protected_protocol_sha256=protected_hashes,
                           pool_sha256=pool_sha, stage=stage)
    with cpu_runtime(1):
        if stage == 'budget':
            rows = []
            for n in cfg['dev_resolutions'][:3]:
                batch = [prepare(row, n) for row in pools['train'][:5]]
                check = [prepare(row, n) for row in pools['dev'][:5]]
                result = fit(batch, check, {'epochs': 12, 'seed': 0, 'probe': False,
                                             'score_every': 12, 'name': 'timing'})
                rows.append(dict(resolution=n, case_count=len(batch), seconds_per_epoch=result['fit_seconds']/12,
                                 DOFs=[len(row.sample.operator.free) for row in batch]))
            metrics = {'timing': rows, 'cpu': next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                                                   if line.startswith('model name')), 'unreported'), 'threads': torch.get_num_threads()}
        elif stage == 'diagnostics':
            metrics = _fit_diagnostics(cfg, pools, dest, manifest_config, Path(history), started)
        elif stage == 'hypotheses':
            metrics = _intervene(cfg, pools, dest, manifest_config, Path(diagnosis), started)
        else:
            raise ValueError(f'unknown stage {stage}')
    if environment_manifest()['git_dirty'] is not False or environment_manifest()['source_sha256'] != env['source_sha256']:
        raise RuntimeError('research checkout changed during the run')
    _status(dest, manifest_config, metrics | {'status': 'COMPLETE'}, started)
    return dest/'manifest.json'
