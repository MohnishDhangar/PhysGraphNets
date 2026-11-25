"""One-time qualification for the approved raw scalar Ritz operator."""
from collections import defaultdict
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.experiments.pignn_ritz import _evaluate
from physgraph.experiments.pignn_ritz_replay import prepare_observations, predict_coefficients
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.fem.elliptic import solve
from physgraph.io.manifest import environment_manifest, write_manifest


ROOT = Path(__file__).resolve().parents[3]
APPROVAL = ROOT/'configs/qualification/ritz_scalar_locked_01.approval.json'


def _json(path):
    return json.loads(path.read_bytes())


def _write_new(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data,indent=2,allow_nan=False)+'\n')


def _approval():
    record = _json(APPROVAL)
    if record['status'] != 'APPROVED':
        raise ValueError('protocol requires approval')
    path = ROOT/record['protocol']
    return checked_json(path,record['protocol_sha256']),record['protocol_sha256']


def _clean():
    env = environment_manifest()
    if env['git_dirty'] is not False or not env['source_sha256']:
        raise ValueError('qualification requires a clean committed source tree')
    return env


def _settings(protocol):
    pinned = protocol['model']['training_config']
    fit = checked_json(ROOT/pinned['path'],pinned['sha256'])
    fit['seeds'] = pinned['seed_override']
    return fit


def plan(run):
    _clean()
    protocol,_ = _approval()
    run.mkdir(parents=True,exist_ok=True)
    _write_new(run/'final_config.json',_settings(protocol))


def qualification_cells(rows, seeds, resolutions, case_names, criteria):
    expected = {(seed,n,name) for seed in seeds for n in resolutions for name in case_names}
    actual = {(row['seed'],row['resolution'],row['case']) for row in rows}
    if not expected or expected != actual or len(rows) != len(expected):
        raise ValueError('qualification requires a complete grid without duplicate rows')
    out = {'overall':assess_rows(rows,criteria)}
    keys = dict(per_seed=('seed',),per_resolution=('resolution',),
                per_seed_resolution=('seed','resolution'),per_category=('category',),
                per_geometry=('family',),per_mesh_family=('mesh_family',),per_boundary_mode=('boundary_mode',))
    for label,fields in keys.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped['/'.join(str(row[key]) for key in fields)].append(row)
        out[label] = {key:assess_rows(group,criteria) for key,group in grouped.items()}
    enforced = ('per_seed','per_resolution','per_seed_resolution','per_category','per_geometry')
    out['passed'] = out['overall']['passed'] and all(
        cell['passed'] for name in enforced for cell in out[name].values())
    return out


def _check_dev(rows, seeds, levels, identities, criteria):
    actual = [(r['seed'],r['resolution'],r['identity']) for r in rows]
    expected = {(seed,n,identity) for seed in seeds for n in levels for identity in identities}
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('incomplete or duplicate development cells')
    cells = {}
    for seed in seeds:
        for n in levels:
            cell = assess_rows([row for row in rows if (row['seed'],row['resolution']) == (seed,n)],criteria)
            cells[f'{seed}/{n}'] = cell
    if not all(cell['passed'] for cell in cells.values()):
        raise ValueError('development advancement gate failed')
    return cells


def _seal(run, archive, protocol, protocol_sha):
    env = _clean()
    config_path = run/'final_config.json'
    fit_path = run/'fit'/'manifest.json'
    dev_path = run/'development'/'manifest.json'
    settings,fit,dev = (_json(p) for p in (config_path,fit_path,dev_path))
    pool_file = archive/'diagnostics'/'development_pool.json'
    pool_sha = protocol['model']['development_pool_sha256']
    pool = checked_json(pool_file,pool_sha)
    if settings != _settings(protocol):
        raise ValueError('training configuration differs from approved settings')
    for document in (fit,dev):
        if (document['git_dirty'] is not False or document['code_revision'] != env['code_revision']
            or document['source_sha256'] != env['source_sha256'] or document['metrics']['test_evaluated'] is not False):
            raise ValueError('training and development require this same clean source')
        if document['config']['pool_sha256'] != pool_sha or document['config']['criteria'] != protocol['criteria']:
            raise ValueError('unexpected development pool or criteria')
    obs = protocol['model']['observation_config']
    if (fit['config']['config_sha256'] != checksum(config_path)
        or any(fit['config'].get(key) != value for key,value in settings.items())
        or dev['config']['config_sha256'] != obs['sha256']
        or dev['config']['observations_by_family'] != obs['by_mesh_family']
        or dev['config']['source_manifests'] != {f'manifest.json:{settings["seeds"]}':checksum(fit_path)}):
        raise ValueError('fit and development manifests must match the approved configuration and each other')
    seeds = protocol['seeds']
    trained,replayed = fit['metrics']['runs'],dev['metrics']['runs']
    if [r['seed'] for r in trained] != seeds or [r['seed'] for r in replayed] != seeds:
        raise ValueError('required seeds missing from fit or replay')
    selected = {}
    for a,b in zip(trained,replayed):
        seed = a['seed']
        path = run/'fit'/f'seed_{seed}.pt'
        if checksum(path) != a['checkpoint_sha256'] or a['checkpoint_sha256'] != b['checkpoint_sha256']:
            raise ValueError('checkpoint checksum mismatch')
        if a['selected'] != b['selected'] or a['adam_updates'] != settings['adam_updates']:
            raise ValueError('unexpected checkpoint selection or truncated training schedule')
        selected[str(seed)] = dict(sha256=a['checkpoint_sha256'],selection=a['selected'],score=a['selection_score'])
    cells = _check_dev([row | {'seed':r['seed']} for r in replayed for row in r['L0']['rows']],seeds,
                       protocol['advancement']['dev_resolutions'],[r['identity'] for r in pool['dev']],protocol['criteria'])
    dev_known = {r['identity'] for split in ('train','dev') for r in pool[split]}
    names,identities = set(),set()
    cases = protocol['cases']
    for protected in protocol['exclusions']['protected_protocols']:
        existing = checked_json(ROOT/protected['path'],protected['sha256'])
        dev_known.update(build_instance(row['instance'],existing['resolutions'][0])[0] for row in existing['cases'])
    for case in cases:
        name = case['name']
        identity = build_instance(case['instance'],protocol['resolutions'][0])[0]
        if (not name or name != Path(name).name or name in names or case['physical_identity'] != identity
            or identity in identities or identity in dev_known):
            raise ValueError('case identity or name is overlapping, duplicate or inconsistent')
        names.add(name)
        identities.add(identity)
    return dict(status='FROZEN',protocol_sha256=protocol_sha,approval_sha256=checksum(APPROVAL),
                source_sha256=env['source_sha256'],code_revision=env['code_revision'],
                final_config_sha256=checksum(config_path),fit_manifest_sha256=checksum(fit_path),
                advancement_manifest_sha256=checksum(dev_path),checkpoints=selected,dev_cells=cells)


def freeze(run, archive):
    protocol,digest = _approval()
    record = _seal(run,archive,protocol,digest)
    _write_new(run/'freeze.json',record)
    return record


def qualify(run, archive):
    started = perf_counter()
    protocol,digest = _approval()
    lock = run/'freeze.json'
    frozen = _json(lock)
    if frozen != _seal(run,archive,protocol,digest):
        raise ValueError('freeze record no longer matches the approved inputs')
    dest = run/'locked'
    dest.mkdir()
    ledger = archive.resolve().parent/'.ritz-holdout-ledger'
    ledger.mkdir(exist_ok=True)
    _write_new(ledger/f'{digest}.json',dict(protocol_sha256=digest,freeze_sha256=checksum(lock),
                                          destination=str(dest.resolve()),started=True))
    try:
        config = _json(run/'final_config.json')
        cases = {row['physical_identity']:row for row in protocol['cases']}
        items = [dict(identity=identity,specification=row['instance'],family=row['mesh_family'],
                      category=row['boundary_mode']) for identity,row in cases.items()]
        rows = []
        with cpu_runtime(1),torch.no_grad():
            query,sensors = prepare_observations(items,protocol['resolutions'],config,
                protocol['model']['observation_config']['by_mesh_family'])
            references = {(case.row['identity'],case.resolution):solve(case.mesh,case.problem) for case in query}
            for seed in protocol['seeds']:
                path = run/'fit'/f'seed_{seed}.pt'
                if checksum(path) != frozen['checkpoints'][str(seed)]['sha256']:
                    raise ValueError('frozen checkpoint changed')
                state = torch.load(path,weights_only=True,map_location='cpu')
                coefficients = predict_coefficients(state,query,sensors,config)
                evaluated = _evaluate(query,coefficients,protocol['criteria'],'locked',references=references)
                for raw in evaluated['rows']:
                    case = cases[raw['identity']]
                    rows.append(raw | dict(seed=seed,case=case['name'],family=case['instance']['family'],
                        mesh_family=case['mesh_family'],boundary_mode=case['boundary_mode'],category=case['category']))
                print('completed seed',seed,flush=True)
        out = qualification_cells(rows,protocol['seeds'],protocol['resolutions'],
                                  [case['name'] for case in cases.values()],protocol['criteria'])
        if _clean()['source_sha256'] != frozen['source_sha256']:
            raise RuntimeError('source changed during the locked evaluation')
        return write_manifest(dest/'manifest.json',dict(protocol_sha256=digest,freeze_sha256=checksum(lock)),
            dict(status='QUALIFIED' if out['passed'] else 'FAILED',label_class='L0',
                 test_evaluated=True,rows=rows,acceptance=out,
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),perf_counter()-started)
    except Exception as exc:
        write_manifest(dest/'failure_manifest.json',dict(protocol_sha256=digest,freeze_sha256=checksum(lock)),
            dict(status='FAILED',test_evaluated=True,error=f'{type(exc).__name__}: {exc}'),perf_counter()-started)
        raise
