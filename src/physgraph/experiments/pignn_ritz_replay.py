"""Verify and replay a frozen reduced operator on fixed observation meshes."""
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.experiments.pignn_ritz import _case, _evaluate, _pack
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.models.ritz import RitzOperator


def prepare_observations(rows, resolutions, config, observations):
    def make(row, n):
        return _case(row,n,config['basis'],config.get('family_basis',{}))

    query = [make(row,n) for row in rows for n in resolutions]
    lookup = {(case.row['identity'],case.resolution):case for case in query}
    sensors = []
    for case in query:
        n = observations.get(case.row['family'],case.resolution)
        key = case.row['identity'],n
        if key not in lookup:
            lookup[key] = make(case.row,n)
        sensors.append(lookup[key])
    return query,sensors


def predict_coefficients(checkpoint, query, sensors, config):
    model = RitzOperator(query[0].graph.basis.shape[1],config['width'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    matrices,packed = _pack(sensors,checkpoint['transforms'])
    return (matrices @ model(*packed[:2]).unsqueeze(-1)).squeeze(-1)


def replay(config_path, archive, output, checkpoints):
    started = perf_counter()
    environment = environment_manifest()
    if environment['git_dirty'] is not False:
        raise ValueError('commit source before replaying the projected operator')
    config_path, archive, output = map(Path,(config_path,archive,output))
    protocol = json.loads(config_path.read_bytes())
    documents = {}
    comparison_config = None
    selected = {}
    for manifest_path in map(Path,checkpoints):
        document = json.loads(manifest_path.read_bytes())
        if document['git_dirty'] is not False or document['metrics']['test_evaluated'] is not False:
            raise ValueError('expected a clean, development-only source study')
        settings = document['config']
        common = {k:v for k,v in settings.items() if k not in ('seeds','config_sha256')}
        if comparison_config is not None and common != comparison_config:
            raise ValueError('checkpoint cohorts have incompatible experiment settings')
        comparison_config = common
        documents[manifest_path.name+':'+str(settings['seeds'])] = checksum(manifest_path)
        runs = document['metrics']['runs']
        if [r['seed'] for r in runs] != settings['seeds'] or 'capacity_C' not in document['metrics']:
            raise ValueError('complete the source study before replay')
        for run in runs:
            seed = run['seed']
            path = manifest_path.parent/f'seed_{seed}.pt'
            if seed in selected or checksum(path) != run['checkpoint_sha256']:
                raise ValueError('duplicate seed or checkpoint hash mismatch')
            selected[seed] = (path,run)
    if not selected:
        raise ValueError('no checkpoints for replay')
    config = comparison_config
    pool = checked_json(archive/'diagnostics/development_pool.json',config['pool_sha256'])
    observation = protocol['observations_by_family']
    if not set(observation.values()) <= set(config['train_resolutions']):
        raise ValueError('observation resolution must have been used in training')
    output.mkdir(parents=True)
    runs = []
    with cpu_runtime(1), torch.no_grad():
        query,sensors = prepare_observations(pool['dev'],config['dev_resolutions'],config,observation)
        for seed,(path,run) in sorted(selected.items()):
            checkpoint = torch.load(path,weights_only=True,map_location='cpu')
            coefficients = predict_coefficients(checkpoint,query,sensors,config)
            result = _evaluate(query,coefficients,config['criteria'],'dev')
            runs.append(dict(seed=seed,selected=run['selected'],checkpoint_sha256=run['checkpoint_sha256'],L0=result))
            print(seed,[cell['passed'] for cell in result['cells'].values()],flush=True)
    after = environment_manifest()
    if after['git_dirty'] is not False or after['source_sha256'] != environment['source_sha256']:
        raise RuntimeError('source changed during replay')
    provenance = protocol | dict(config_sha256=checksum(config_path),source_manifests=documents,
                                 pool_sha256=config['pool_sha256'],criteria=config['criteria'],seeds=sorted(selected))
    return write_manifest(output/'manifest.json',provenance,
                          dict(runs=runs,test_evaluated=False,
                               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                          perf_counter()-started)
