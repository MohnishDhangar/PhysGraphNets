"""One-factor, development-only data diversity probes using the Round 3 ceiling model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_fit_diagnostic import prepare
from physgraph.experiments.pignn_research import _protocol
from physgraph.experiments.pignn_round3_ceiling import _model, _summary
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.training.pignn_ceiling import fit_ceiling


def wider_instances(rows, settings, excluded):
    """Replace physics and geometry at fixed family and boundary mode."""
    widened = []
    known = set(excluded)
    for index, row in enumerate(rows):
        direction = index % 2
        specification = deepcopy(row['specification'])
        geometry = specification['geometry']
        physics = specification['physics']
        factor = settings['coefficient_factors'][direction]
        family = specification['family']
        if family == 'square':
            physics['amplitude_2'] = settings['square_amplitude_2'][direction]
            for key in ('diffusion_base', 'diffusion_x', 'diffusion_y', 'reaction'):
                physics[key] *= factor
            if row['family'] == 'graded_square':
                geometry['grading'] = settings['grading']
        else:
            key = {'annulus':'inner_radius', 'cylinder':'radius', 'airfoil':'thickness'}[family]
            geometry[key] = settings[family+'_'+key][direction]
            data = physics['heterogeneous_p1']
            data['wave'] *= settings['wave_factors'][direction]
            data['frequency'] = [x*settings['frequency_factors'][direction] for x in data['frequency']]
            data['diffusion'] = [x*factor for x in data['diffusion']]
            data['reaction'] *= factor
        identity, _, _ = build_instance(specification, 3)
        if identity in known:
            raise ValueError(f'wider training identity overlaps a protected or earlier case: {identity}')
        known.add(identity)
        widened.append(row | {'identity':identity, 'specification':specification})
    return widened


def exposure_orders(levels, repeats):
    """Return interleaved and ordered schedules with equal per-level exposure."""
    return {
        'interleaved': list(levels)*repeats,
        'curriculum': [level for level in levels for _ in range(repeats)],
    }


def run_diversity(config_path, archive, output, *, variant):
    started = perf_counter()
    before = environment_manifest()
    if before['git_dirty'] is not False:
        raise ValueError('commit sources before the diversity comparison')
    config_path, archive, output = map(Path, (config_path, archive, output))
    settings = json.loads(config_path.read_bytes())
    root = Path(__file__).resolve().parents[3]
    linked = root/settings['linked_ceiling_config']
    ceiling = json.loads(linked.read_bytes())
    protocol = checked_json(root/'experiments/scalar_showcase_protocol.json', ceiling['source_protocol_sha256'])
    excluded, protected = _protocol(root, protocol)
    pool = checked_json(archive/'diagnostics/development_pool.json', ceiling['archive_sha256']['pool_file'])
    cohort = pool['train'][:10]
    train_rows = cohort
    levels = ceiling['train_resolutions']
    orders = exposure_orders(settings['schedule_levels'], settings['schedule_repeats'])
    if variant == 'wider':
        excluded.update(row['identity'] for row in pool['train']+pool['dev'])
        train_rows = wider_instances(cohort, settings['wider'], excluded)
    else:
        levels = settings['schedule_levels']
    provenance = settings | dict(config_sha256=checksum(config_path),ceiling_config_sha256=checksum(linked),
                                  pool_sha256=ceiling['archive_sha256']['pool_file'],protected_protocol_sha256=protected,
                                  training_identities_sha256=hashlib.sha256(json.dumps(train_rows,sort_keys=True).encode()).hexdigest(),
                                  train_resolutions=levels, dev_resolutions=ceiling['dev_resolutions'],
                                  seeds=ceiling['seeds'],variant=variant,criteria=protocol['criteria'],
                                  checkpoint_selection=ceiling['checkpoint_selection'],
                                  normalization='Identity balanced on variant training examples at n=3,5.')
    output.mkdir(parents=True)
    runs = []
    with cpu_runtime(1):
        train = [prepare(row,n) for row in train_rows for n in levels]
        normalization = [example for example in train if example.resolution in ceiling['train_resolutions']]
        dev = [prepare(row,n) for row in pool['dev'] for n in ceiling['dev_resolutions']]
        for seed in ceiling['seeds']:
            fit_settings = dict(seed=seed, **{'class':'L0'}, budgets=[settings['adam_updates']],
                                seconds=settings['fit_seconds'], closures=ceiling['polish_closures_per_milestone'],
                                match_mixture=True)
            if variant in orders:
                fit_settings['resolution_order'] = orders[variant]
            try:
                result = fit_ceiling(train,dev,fit_settings,_model,output/f'seed_{seed}',
                                     normalization_training=normalization)
                _summary(result,protocol['criteria'])
            except (FloatingPointError,ValueError,RuntimeError) as error:
                result = dict(settings=fit_settings,status='FAILED',reason=f'{type(error).__name__}: {error}')
            runs.append(result)
            print(variant,seed,result['status'],result.get('completed_epoch'),flush=True)
            write_manifest(output/'manifest.json',provenance,dict(runs=runs,status='RUNNING',test_evaluated=False),
                           perf_counter()-started)
    after = environment_manifest()
    if after['git_dirty'] is not False or after['source_sha256'] != before['source_sha256']:
        raise RuntimeError('source changed during diversity fitting')
    return write_manifest(output/'manifest.json',provenance,dict(
        runs=runs,status='COMPLETE',test_evaluated=False,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),perf_counter()-started)
