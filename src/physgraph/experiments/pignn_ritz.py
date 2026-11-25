"""Controlled label-free development study of a projected graph operator."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_fit_diagnostic import Example
from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.fem.elliptic import solve
from physgraph.fem.geometry import element_geometry
from physgraph.graph.ritz_basis import prepare_ritz_graph
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.models.ritz import RitzOperator, energy_increment, fit_whitening


@dataclass(frozen=True)
class MeshCase:
    row: dict
    resolution: int
    mesh: object
    problem: object
    graph: object

    @property
    def group(self):
        return self.row['family'], self.row['category']


def _case(row,n,basis,family_basis):
    identity,mesh,case = build_instance(row['specification'],n)
    if identity != row['identity']:
        raise ValueError('input mesh does not match frozen identity')
    selected = family_basis.get(row['family'],basis)
    degree = basis['degree']
    width = degree*(degree+3)//2+basis['sine_modes']**2 if selected != basis else None
    graph = prepare_ritz_graph(mesh,case.problem,**selected,padded_width=width)
    return MeshCase(row,n,mesh,case.problem,graph)


def _transform(cases,floor):
    groups = defaultdict(list)
    for case in cases:
        groups[case.group].append(case.graph.stiffness)
    return {key:fit_whitening(values,floor) for key,values in groups.items()}


def _pack(cases, transforms):
    bases = torch.stack([transforms[case.group] for case in cases])
    matrices = torch.stack([case.graph.stiffness for case in cases])
    loads = torch.stack([case.graph.load for case in cases])
    scale = torch.tensor([case.graph.operator.scale for case in cases],dtype=torch.float64)
    return bases,(bases.transpose(1,2) @ matrices @ bases,(bases @ loads.unsqueeze(-1)).squeeze(-1),scale)


def _score(model, data):
    k,b,s = data
    return energy_increment(model(k,b),k,b,s).mean()


def _fit(seed, model, train, dev, config):
    began = perf_counter()
    deadline = began+config['fit_seconds_per_seed']
    optimizer = torch.optim.Adam(model.parameters(),lr=config['learning_rate'],foreach=False)
    best_score, best_state, best_epoch = float('inf'),None,None
    history = []

    def observe(epoch, stage):
        nonlocal best_score,best_state,best_epoch
        with torch.no_grad():
            score = float(_score(model,dev))
            if not np.isfinite(score):
                raise FloatingPointError('nonfinite dev potential')
            history.append(dict(epoch=epoch,stage=stage,score=score,train=float(_score(model,train))))
        if score < best_score:
            best_score,best_state,best_epoch = score,deepcopy(model.state_dict()),dict(epoch=epoch,stage=stage)

    def step():
        optimizer.zero_grad()
        loss = _score(model,train)
        loss.backward()
        return loss

    epoch = 0
    observe(epoch,'initial')
    for epoch in range(1,config['adam_updates']+1):
        step()
        optimizer.step()
        if epoch%50 == 0:
            observe(epoch,'adam')
        if perf_counter() >= deadline-15:
            break
    observe(epoch,'adam')
    optimizer = torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=1,history_size=40,line_search_fn='strong_wolfe')
    for i in range(1,config['polish_updates']+1):
        if perf_counter() >= deadline:
            break
        optimizer.step(step)
        if i%5 == 0:
            observe(i,'polish')
    model.load_state_dict(best_state)
    return dict(seed=seed,selected=best_epoch,selection_score=best_score,history=history,
                adam_updates=epoch,elapsed_seconds=perf_counter()-began)


def _evaluate(cases, coefficients, criteria, split, *, control=False, references=None):
    from types import SimpleNamespace

    rows = []
    for item,vector in zip(cases,coefficients):
        graph = item.graph
        if control:
            vector = torch.linalg.lstsq(graph.stiffness,graph.load,rcond=1e-10,driver='gelsd').solution
        field = graph.operator.constrain(graph.offset+graph.basis @ vector)
        fem = solve(item.mesh,item.problem) if references is None else references[item.row['identity'],item.resolution]
        areas,gradients = zip(*(element_geometry(item.mesh.nodes[t]) for t in item.mesh.triangles))
        example = Example(item.row,item.resolution,SimpleNamespace(mesh=item.mesh,operator=graph.operator),
                          item.problem,fem,np.array(areas),np.array(gradients))
        l2,h1 = example.errors(field.numpy())
        mask = graph.operator.prescribed
        rows.append(example.metadata | dict(split=split,relative_fem_l2=l2,relative_fem_h1=h1,
                    max_dirichlet_error=float((field[mask]-graph.operator.values[mask]).abs().max()),
                    normalized_weak_residual=float(graph.operator.loss(field,'mass').sqrt())))
    cells = {str(n):assess_rows([r for r in rows if r['resolution']==n],criteria)
             for n in sorted({r['resolution'] for r in rows})}
    return dict(rows=rows,cells=cells)


def run(config_path,archive,output):
    config_path,archive,output = map(Path,(config_path,archive,output))
    env = environment_manifest()
    if env['git_dirty'] is not False:
        raise ValueError('commit source before the projected operator study')
    started = perf_counter()
    root = Path(__file__).resolve().parents[3]
    config = json.loads(config_path.read_bytes())
    prior = json.loads((root/config['protocol']).read_bytes())
    pool = checked_json(archive/'diagnostics/development_pool.json',prior['archive_sha256']['pool_file'])
    criteria = checked_json(root/'experiments/scalar_showcase_protocol.json',prior['source_protocol_sha256'])['criteria']
    if {row['identity'] for row in pool['train']} & {row['identity'] for row in pool['dev']}:
        raise ValueError('overlapping physical identities')
    provenance = config | dict(config_sha256=checksum(config_path),pool_sha256=prior['archive_sha256']['pool_file'],
                               criteria=criteria)
    output.mkdir(parents=True)
    runs = []
    with cpu_runtime(1):
        family_basis = config.get('family_basis',{})
        train = [_case(row,n,config['basis'],family_basis) for row in pool['train'] for n in config['train_resolutions']]
        dev = [_case(row,n,config['basis'],family_basis) for row in pool['dev'] for n in config['dev_resolutions']]
        transforms = _transform(train,config['whitening_floor'])
        train_bases,training = _pack(train,transforms)
        bases,validation = _pack(dev,transforms)
        for seed in config['seeds']:
            torch.manual_seed(seed)
            model = RitzOperator(train[0].graph.basis.shape[1],config['width'])
            result = _fit(seed,model,training,validation,config)
            with torch.no_grad():
                coefficients = (bases @ model(*validation[:2]).unsqueeze(-1)).squeeze(-1)
                result['L0'] = _evaluate(dev,coefficients,criteria,'dev')
                fitted = (train_bases @ model(*training[:2]).unsqueeze(-1)).squeeze(-1)
                result['L0_train'] = _evaluate(train,fitted,criteria,'train')
            path = output/f'seed_{seed}.pt'
            torch.save(dict(model=model.state_dict(),transforms=transforms,config=config),path)
            result['checkpoint_sha256'] = checksum(path)
            runs.append(result)
            print(seed,result['selected'],round(result['elapsed_seconds'],2),
                  [cell['passed'] for cell in result['L0']['cells'].values()],flush=True)
            write_manifest(output/'manifest.json',provenance,dict(runs=runs,test_evaluated=False),perf_counter()-started)
        with torch.no_grad():
            capacity = _evaluate(dev,[None]*len(dev),criteria,'dev',control=True)
    after = environment_manifest()
    if after['git_dirty'] is not False or after['source_sha256'] != env['source_sha256']:
        raise RuntimeError('source changed during the study')
    return write_manifest(output/'manifest.json',provenance,dict(runs=runs,capacity_C=capacity,
         test_evaluated=False,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),perf_counter()-started)
