"""Run the reproducible ceiling ladders on the unmodified development protocol."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.experiments.pignn_fit_diagnostic import prepare
from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.training.pignn import make_pignn_model
from physgraph.training.pignn_ceiling import fit_ceiling


def _model(sample):
    return make_pignn_model(16,2,'general_global',node_features=sample.nodes.shape[1],
                            edge_features=sample.edges.shape[1])


def _summary(run, criteria):
    for checkpoint in run['checkpoints']:
        cells = {}
        for name, rows in checkpoint['rows'].items():
            cells[name] = {}
            for split in ('train','dev'):
                subset = [r for r in rows if r['split']==split]
                cells[name][split] = {str(n):assess_rows([r for r in subset if r['resolution']==n],criteria)
                                      for n in sorted({r['resolution'] for r in subset})}
        checkpoint['cells'] = cells
    return run


def verify_integrity(path, config_digest, source_digest):
    """Accept the original checked audit or a complete audit from this clean source."""
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest == '93877fe973cf04abf8c705533ad0ad27fa631d7956398b10e1e6e7d1706fc519':
        return digest
    audit = json.loads(payload)
    metrics = audit['metrics']
    counts = {'A1':6, 'A2':7, 'A3_spectral':240, 'A3_jacobi':1200, 'A4':60}
    if (audit['git_dirty'] is not False or audit['source_sha256'] != source_digest
        or audit['config']['config_sha256'] != config_digest or metrics['test_evaluated'] is not False
        or any(len(metrics.get(section, [])) != count for section, count in counts.items())):
        raise ValueError('complete the development integrity audit from the same clean source and configuration')
    return digest


def run_ceiling(config_path, archive, output, integrity, arm, *, pool_size=10, target=None, boundary_lifting=False, intervention=None):
    initial_env = environment_manifest()
    if initial_env['git_dirty'] is not False:
        raise ValueError('commit sources before the ceiling comparison')
    began = perf_counter()
    config_path, archive, output = map(Path,(config_path,archive,output))
    config = json.loads(config_path.read_bytes())
    config_digest = checksum(config_path)
    integrity_digest = verify_integrity(integrity,config_digest,initial_env['source_sha256'])
    root = Path(__file__).resolve().parents[3]
    criteria = checked_json(root/'experiments/scalar_showcase_protocol.json',config['source_protocol_sha256'])['criteria']
    pool = checked_json(archive/'diagnostics/development_pool.json',config['archive_sha256']['pool_file'])
    runs = []
    output.mkdir(parents=True)
    provenance = config | dict(config_sha256=config_digest,integrity_sha256=integrity_digest,arm=arm,
                               pool_size=pool_size,target=target,criteria=criteria,
                               boundary_lifting=boundary_lifting,intervention=intervention)
    with cpu_runtime(1):
        training = [prepare(row,n,labels=arm=='L2',boundary_lifting=boundary_lifting) for row in pool['train'][:pool_size]
                    for n in config['train_resolutions']]
        dev = [prepare(row,n,boundary_lifting=boundary_lifting) for row in pool['dev'] for n in config['dev_resolutions']]
        reference_size = 10*len(config['train_resolutions'])
        normal_examples = None if target is None else training[:reference_size]
        provenance['normalization_case_count'] = len(training) if normal_examples is None else len(normal_examples)
        for seed in config['seeds']:
            settings = {'seed':seed,'class':arm,'budgets':config['adam_budgets'] if target is None else [target],
                        'seconds':config['fit_wall_seconds'],'closures':config['polish_closures_per_milestone'],
                        'match_mixture':True}
            try:
                result = _summary(fit_ceiling(training,dev,settings,_model,output/f'seed_{seed}', normalization_training=normal_examples),criteria)
            except (FloatingPointError,ValueError,RuntimeError) as error:
                result = dict(settings=settings,status='FAILED',reason=f'{type(error).__name__}: {error}')
            runs.append(result)
            print(arm,pool_size,seed,result['status'],result.get('completed_epoch'),flush=True)
            write_manifest(output/'manifest.json',provenance,dict(runs=runs,status='RUNNING',test_evaluated=False),
                           perf_counter()-began)
    final = environment_manifest()
    if final['git_dirty'] is not False or final['source_sha256'] != initial_env['source_sha256']:
        raise RuntimeError('source changed during fit')
    return write_manifest(output/'manifest.json',provenance,dict(runs=runs,status='COMPLETE',test_evaluated=False,
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),perf_counter()-began)
