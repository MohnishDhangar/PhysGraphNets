"""Local demo and archive parity probes for the public scalar API."""
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.evaluation.ritz import fem_errors
from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.experiments.pignn_ritz_replay import prepare_observations, predict_coefficients
from physgraph.experiments.scalar_ritz_cases import case_meshes, inference_inputs
from physgraph.fem.elliptic import solve
from physgraph.inference.ritz import RitzPredictor, SQUARES, reconstruct
from physgraph.io.manifest import environment_manifest, write_manifest


QUALIFICATION_INDEX = 'b2de1130fb43d0b1ed67024acfe04524ea2987c99932ac6b8b8390065af24ad9'
PARITY_TOLERANCE = dict(atol=1e-12,rtol=1e-10)


def qualification_archive(path):
    """Verify immutable artifacts before opening the frozen checkpoint index."""
    path = Path(path)
    index = path/'SHA256SUMS'
    if checksum(index) != QUALIFICATION_INDEX:
        raise ValueError('qualification evidence checksum index changed')
    for line in index.read_text().splitlines():
        digest,filename = line.split(maxsplit=1)
        if not re.fullmatch(r'[0-9a-f]{64}',digest) or checksum(path/filename) != digest:
            raise ValueError(f'qualification artifact checksum mismatch: {filename}')
    freeze = json.loads((path/'freeze.json').read_text())
    return {int(seed):(path/'fit'/f'seed_{seed}.pt',record['sha256'])
            for seed,record in freeze['checkpoints'].items()}


def demo(config_path, checkpoint, expected_sha256, output, include_reference=False):
    config_path,output = Path(config_path),Path(output)
    config = json.loads(config_path.read_text())
    output.mkdir(parents=True)
    began = perf_counter()
    with cpu_runtime(1):
        start = perf_counter()
        predictor = RitzPredictor.load(checkpoint,expected_sha256)
        load = perf_counter()-start
        start = perf_counter()
        row,n = config['case'],config['resolution']
        mesh,case,observed = case_meshes(row,n)
        mesh_seconds = perf_counter()-start
        start = perf_counter()
        prepared = predictor.prepare(mesh,case.problem,**inference_inputs(row,observed))
        prepare = perf_counter()-start
        start = perf_counter()
        values = predictor.predict_prepared(prepared)
        prediction = perf_counter()-start
        timings = dict(checkpoint_load=load,mesh=mesh_seconds,prepare=prepare,inference=prediction)
        op = prepared.query.operator
        mask = op.prescribed.numpy()
        metrics = dict(label_class='L0',identity=row['identity'],resolution=n,
            nodes=len(mesh.nodes),triangles=len(mesh.triangles),free_dofs=len(op.free),timing_seconds=timings,
            max_dirichlet_error=float(np.abs(values[mask]-op.values.numpy()[mask]).max()),
            normalized_weak_residual=float(op.loss(torch.from_numpy(values),'mass').sqrt()))
        if include_reference:
            start = perf_counter()
            reference = solve(mesh,case.problem)
            metrics['reference_seconds'] = perf_counter()-start
            metrics.update(fem_errors(mesh,values,reference))
    np.savez_compressed(output/'field.npz',nodes=mesh.nodes,triangles=mesh.triangles,values=values)
    return write_manifest(output/'manifest.json',
        config | dict(config_sha256=checksum(config_path),checkpoint_sha256=expected_sha256),
        metrics,perf_counter()-began)


def parity(config_path, archive, qualification, output):
    began = perf_counter()
    env = environment_manifest()
    if env['git_dirty'] is not False:
        raise ValueError('parity evidence requires clean committed source')
    output = Path(output)
    qualification = Path(qualification)
    checkpoints = qualification_archive(qualification)
    development = qualification/'development'/'manifest.json'
    archived = json.loads(development.read_text())
    final_config = json.loads((qualification/'final_config.json').read_text())
    pool_file = Path(archive)/'diagnostics/development_pool.json'
    pool_sha = archived['config']['pool_sha256']
    pool = checked_json(pool_file,pool_sha)
    config = json.loads(Path(config_path).read_text())
    if config['parity_tolerance'] != PARITY_TOLERANCE:
        raise ValueError('parity tolerance differs from the predeclared tolerance')
    levels = final_config['dev_resolutions']
    output.mkdir(parents=True)
    rows,acceptance = [],{}
    maxima = {}
    with cpu_runtime(1),torch.no_grad():
        query,observe = prepare_observations(pool['dev'],levels,final_config,archived['config']['observations_by_family'])
        for record in archived['metrics']['runs']:
            seed = record['seed']
            path,digest = checkpoints[seed]
            predictor = RitzPredictor.load(path,digest)
            previous = {(row['identity'],row['resolution']):row for row in record['L0']['rows']}
            legacy = predict_coefficients(torch.load(path,weights_only=True,map_location='cpu'),query,observe,final_config)
            for target,sensor,vector in zip(query,observe,legacy):
                mesh,problem,row,n = target.mesh,target.problem,target.row,target.resolution
                square = row['family'] in SQUARES
                prepared = predictor.prepare(mesh,problem,**inference_inputs(row,sensor.mesh if square else None))
                current = predictor.predict_prepared(prepared)
                before = reconstruct(target.graph,vector).numpy()
                np.testing.assert_allclose(current,before,**PARITY_TOLERANCE)
                maxima['nodal_legacy_replay'] = max(maxima.get('nodal_legacy_replay',0.),float(np.abs(current-before).max()))
                fem = solve(mesh,problem)
                found = fem_errors(mesh,current,fem)
                found['normalized_weak_residual'] = float(prepared.query.operator.loss(torch.from_numpy(current),'mass').sqrt())
                matched = previous.pop((row['identity'],n))
                for key,value in found.items():
                    np.testing.assert_allclose(value,matched[key],**PARITY_TOLERANCE)
                    maxima[key] = max(maxima.get(key,0.),abs(value-matched[key]))
                rows.append(target.row | found | dict(seed=seed,resolution=n,nodes=len(mesh.nodes),
                            triangles=len(mesh.triangles),free_dofs=len(prepared.query.operator.free)))
            if previous:
                raise ValueError('archived development has unmatched cases')
            for n in levels:
                acceptance[f'{seed}/{n}'] = assess_rows([r for r in rows if (r['seed'],r['resolution'])==(seed,n)],
                                                       archived['config']['criteria'])
    if len(rows) != 400 or len(acceptance) != 20 or not all(c['passed'] for c in acceptance.values()):
        raise ValueError('public inference failed development parity')
    after = environment_manifest()
    if after['git_dirty'] is not False or after['source_sha256'] != env['source_sha256']:
        raise RuntimeError('source changed during parity')
    return write_manifest(output/'manifest.json',
        dict(config_sha256=checksum(Path(config_path)),qualification_index_sha256=QUALIFICATION_INDEX,
             pool_sha256=pool_sha,development_sha256=checksum(development),tolerance=PARITY_TOLERANCE,
             checkpoints={str(k):value[1] for k,value in checkpoints.items()}),
        dict(status='PASSED',rows=rows,cells=acceptance,maximum_differences=maxima,
             archived_nodal_fields=False,legacy_nodal_replay=True,test_evaluated=False),perf_counter()-began)
