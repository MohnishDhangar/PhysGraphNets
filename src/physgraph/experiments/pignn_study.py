"""Sequential, all-seed validation ablations; never final-test qualification."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

from physgraph.datasets.pignn import build_instance
from physgraph.evaluation.acceptance import (
    error_statistics, qualification_values, validate_grouped_criteria,
)
from physgraph.experiments.pignn import resolution_schedules, run
from physgraph.io.manifest import write_manifest
from physgraph.training.gnn import source_fingerprint


def resolve_variant(experiment, overrides):
    """Apply the same experiment and training overrides for study and holdout."""
    if not isinstance(overrides, dict):
        raise ValueError('variant overrides must be mappings')
    if overrides and set(overrides) <= {'training', 'experiment'}:
        training_overrides = overrides.get('training', {})
        experiment_overrides = overrides.get('experiment', {})
        if not isinstance(training_overrides, dict) or not isinstance(experiment_overrides, dict):
            raise ValueError('nested variant overrides must be mappings')
    else:
        training_overrides, experiment_overrides = overrides, {}
    resolved = deepcopy({**experiment, **experiment_overrides})
    resolved['training'] = {**resolved.get('training', {}), **deepcopy(training_overrides)}
    return resolved


def _summarize(rows, criteria, expected):
    def assess(values):
        metrics = {name: error_statistics(qualification_values(values, name)) for name in criteria}
        passed = all(metrics[name][stat] <= limit
                     for name, limits in criteria.items() for stat, limit in limits.items())
        return {'metrics': metrics, 'passed': passed}

    per_seed, cells = {}, {}
    validation_rows = []
    complete = True
    for row in rows:
        seed = str(row['seed'])
        cells[seed] = {}
        if row['status'] == 'FAILED':
            failure = {'passed': False, 'status': 'FAILED', 'exception': row['exception']}
            cells[seed] = {str(n): failure for n in expected}
            per_seed[seed] = failure
            complete = False
            continue
        values = row['validation']
        validation_rows.extend(dict(value, seed=row['seed']) for value in values)
        seed_complete = {value['resolution'] for value in values} <= expected.keys()
        for n, identities in expected.items():
            group = [value for value in values if value['resolution'] == n]
            if Counter(value['identity'] for value in group) != identities:
                cells[seed][str(n)] = {'passed': False, 'status': 'FAILED',
                                       'exception': 'missing or unexpected validation cases'}
                seed_complete = False
            else:
                cells[seed][str(n)] = assess(group)
        per_seed[seed] = assess(values)
        per_seed[seed]['passed'] &= seed_complete
        complete &= seed_complete

    summary = {}
    if validation_rows:
        summary = assess(validation_rows)['metrics']
        for metric, limits in criteria.items():
            stats = summary[metric]
            worst = validation_rows[int(qualification_values(validation_rows, metric).argmax())]
            stats.update(worst_instance=worst['identity'], worst_seed=worst['seed'],
                         passed=all(stats[stat] <= limit for stat, limit in limits.items()))

    def grouped(key, fallback):
        return {str(value): assess([row for row in validation_rows if row.get(key, fallback) == value])['metrics']
                for value in sorted({row.get(key, fallback) for row in validation_rows})}

    return {
        'metrics': summary,
        'validation_passed': bool(summary) and complete and all(metric['passed'] for metric in summary.values()),
        'per_seed': per_seed,
        'per_geometry': grouped('family', 'unknown'),
        'per_resolution': grouped('resolution', 0),
        'per_category': grouped('category', 'unspecified'),
        'per_seed_resolution': cells,
        'all_seeds_passed': all(seed['passed'] for seed in per_seed.values()),
        'all_seeds_pass_each_resolution': complete and all(
            cell['passed'] for by_resolution in cells.values() for cell in by_resolution.values()),
    }


def run_study(config, output):
    config = json.loads(json.dumps(config, allow_nan=False))
    if set(config) != {'experiment', 'variants', 'seeds', 'validation_criteria'}:
        raise ValueError('invalid validation study configuration')
    seeds = config['seeds']
    if (not isinstance(seeds, list) or len(seeds) < 5 or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('at least five distinct nonnegative seeds required')
    variants = config['variants']
    if not variants or any(not name.isidentifier() for name in variants):
        raise ValueError('variant names must be identifiers')
    criteria = config['validation_criteria']
    validate_grouped_criteria(criteria)
    resolved = {name: resolve_variant(config['experiment'], overrides) for name, overrides in variants.items()}
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('study output must be empty')
    config_path = dest/'config.json'
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    provenance = config | {'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest()}
    source = source_fingerprint()
    started = perf_counter()
    results, summaries = [], {}
    for name, variant in resolved.items():
        resolutions = resolution_schedules(variant)['validation']
        instances = variant['validation_instances']
        if not instances:
            raise ValueError('validation instances must be nonempty')
        identities = Counter(build_instance(spec, resolutions[0])[0] for spec in instances)
        expected = dict.fromkeys(resolutions, identities)
        rows = []
        for seed in seeds:
            experiment = variant | {'training': variant['training'] | {'seed': seed}}
            target = dest/name/f'seed_{seed}'
            try:
                report = run(experiment, target)
                validation = report['metrics']['validation']
                for metric in criteria:
                    qualification_values(validation, metric)
                if any(type(value.get('resolution')) is not int or not isinstance(value.get('identity'), str)
                       for value in validation):
                    raise ValueError('validation rows require resolution and physical identity')
                row = {'variant': name, 'seed': seed, 'status': 'TESTED', 'validation': validation,
                       'seconds': report['elapsed_seconds'],
                       'manifest_sha256': hashlib.sha256((target/'manifest.json').read_bytes()).hexdigest()}
            except Exception as exc:
                row = {'variant': name, 'seed': seed, 'status': 'FAILED',
                       'exception': f'{type(exc).__name__}: {exc}'}
                failure_path = target/'failure_manifest.json'
                if not failure_path.exists():
                    write_manifest(failure_path, experiment, row, perf_counter()-started)
            if source_fingerprint() != source:
                raise RuntimeError('source changed during study; preserve outputs and rerun in a new directory')
            results.append(row)
            rows.append(row)
            write_manifest(dest/'manifest.json', provenance,
                           {'status': 'running', 'runs': results, 'test_evaluated': False}, perf_counter()-started)
        summaries[name] = _summarize(rows, criteria, expected)
    passed = all(summary['validation_passed'] and summary['all_seeds_pass_each_resolution']
                 for summary in summaries.values())
    return write_manifest(dest/'manifest.json', provenance,
                          {'status': 'TESTED' if passed else 'FAILED',
                           'runs': results, 'summaries': summaries, 'test_evaluated': False,
                           'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                           'scientific_qualification': 'PENDING; validation ablation only'}, perf_counter()-started)
