"""Measured development-only mesh scaling and weak divergence correction."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.datasets.cavity_pairs import digest
from physgraph.experiments.cavity_learning import _cavity_metrics, _kind_passes, _prepare, _summarize
from physgraph.fem.velocity_projection import NoSlipVelocityProjection
from physgraph.io.manifest import environment_manifest, write_manifest


def run_cavity_repair(config_path, prior_path, output):
    import torch
    from physgraph.models.cavity import CavityReconstruction

    path, prior, output = map(Path, (config_path, prior_path, output))
    protocol_digest = digest(path)
    if protocol_digest != path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('cavity correction protocol checksum mismatch')
    config = json.loads(path.read_text())
    if digest(prior/'manifest.json') != config['prior_manifest_sha256']:
        raise ValueError('source learning manifest mismatch')
    historical = json.loads((prior/'manifest.json').read_text())
    if digest(prior/'pairs'/'dataset.json') != historical['metrics']['dataset_sha256']:
        raise ValueError('prior paired dataset manifest mismatch')
    before = environment_manifest()
    if before['git_dirty'] is not False:
        raise ValueError('cavity correction study requires a clean committed tree')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    begin = perf_counter()
    examples, cases = _prepare(prior/'pairs')
    setup = perf_counter()
    projection = {identity: NoSlipVelocityProjection(data[2]) for identity, data in cases.items()
                  if data[0]['split'] == 'development'}
    setup = perf_counter()-setup
    development = examples['development']

    def evaluate(model, scaling, projected):
        result = []
        with torch.no_grad():
            for identity, step, args, target in development:
                metadata, fine, ops, wall = cases[identity]
                start = perf_counter()
                baseline = args[-2]
                if model is None:
                    prediction = baseline.numpy().copy()
                else:
                    correction = model(*args)-baseline
                    ratio = config['training_coarse']/metadata['coarse']
                    if scaling:
                        correction = correction*torch.tensor([ratio**power for power in config['orders']],
                                                              dtype=correction.dtype)
                    prediction = (baseline+correction).numpy().copy()
                if projected:
                    prediction[:, :2] = projection[identity].project(prediction[:, :2])
                latency = perf_counter()-start
                result.append(dict(identity=identity, coarse=metadata['coarse'], fine=metadata['fine'],
                                   time=float(fine.times[step+1]), inference_seconds=latency,
                                   **_cavity_metrics(prediction, target.numpy(), ops, wall)))
        return result

    baseline = evaluate(None, False, True)
    runs = []
    for record in historical['metrics']['runs']:
        path = prior/record['checkpoint']
        if path.parent != prior or digest(path) != record['sha256']:
            raise ValueError('prior graph checkpoint checksum mismatch')
        weights = torch.load(path, map_location='cpu', weights_only=True)
        model = CavityReconstruction(historical['config']['width'], historical['config']['depth'],
            two_level=record['kind'] == 'two_level', field_scale=weights['field_scale'],
            correction_scale=weights['correction_scale'])
        model.load_state_dict(weights)
        for scaled, name in [(False, 'projection'), (True, 'scaled_projection')]:
            runs.append(dict(kind=record['kind']+'_'+name, seed=record['seed'],
                             checkpoint_sha256=record['sha256'], rows=evaluate(model, scaled, True)))
    names = tuple(f'{kind}_{suffix}' for kind in ('single_level', 'two_level')
                  for suffix in ('projection', 'scaled_projection'))
    summary = _summarize(runs, baseline, cases, kinds=names, seeds=historical['config']['seeds'],
                         **historical['config']['criteria'])
    passed = any(_kind_passes(summary, name) for name in names)
    after = environment_manifest()
    if any(before[key] != after[key] for key in ('source_sha256', 'code_revision', 'git_dirty')):
        raise RuntimeError('source changed during cavity correction run')
    status = 'development_pass' if passed else 'development_failed'
    return write_manifest(output/'manifest.json', dict(config, sha256=protocol_digest),
        dict(status=status, baseline='same coarse interpolation plus identical velocity projection',
             projection_setup_seconds=setup, baseline_rows=baseline,
             runs=runs, summary=summary, scope='development-only existing checkpoint diagnostic'),
        perf_counter()-begin)
