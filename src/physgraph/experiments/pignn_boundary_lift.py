"""Development-only paired validation of the scalar boundary representation."""
from dataclasses import replace
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_round3_ceiling import _model, run_ceiling
from physgraph.experiments.pignn_round3_integrity import checked_json, checksum
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.training.pignn import predict, prepare_sample


def _shift_problem(problem, offset):
    boundary = replace(problem.boundary,dirichlet=lambda points:problem.boundary.dirichlet(points)+offset)
    return replace(problem,boundary=boundary,forcing=lambda points:problem.forcing(points)+offset*problem.reaction(points))


def _audit(pool, resolutions, shift, roots):
    rows = []
    with cpu_runtime(1), torch.no_grad():
        for variant, root, manifest in roots:
            models = []
            for run in manifest['metrics']['runs']:
                seed = run['settings']['seed']
                checkpoint = run['checkpoints'][-1]
                path = root/f'seed_{seed}'/checkpoint['checkpoint']
                if checksum(path) != checkpoint['checkpoint_sha256']:
                    raise ValueError(f'checkpoint failed checksum verification: {path}')
                models.append((seed,torch.load(path,weights_only=True,map_location='cpu')))
            for row in pool['dev']:
                for n in resolutions:
                    identity,mesh,case = build_instance(row['specification'],n)
                    problem = case.problem
                    kwargs = dict(geometry_features=True,energy_limit=0,boundary_lifting=variant=='lifted')
                    samples = [prepare_sample(identity,mesh,p,**kwargs) for p in (problem,_shift_problem(problem,shift))]
                    first = samples[0]
                    for seed, state in models:
                        model = _model(first)
                        model.load_state_dict(state['model'])
                        original, shifted = [predict(model,sample,state['normalization']) for sample in samples]
                        shift_error = (shifted-original-shift)[first.operator.free]
                        mass = first.operator.mass[first.operator.free]
                        rows.append(dict(variant=variant,seed=seed,n=n,identity=identity,family=row['family'],
                            category=row['category'],nodes=len(mesh.nodes),free_dofs=len(mass),
                            max_absolute_error=float(shift_error.abs().max()),
                            relative_mass_rms=float(((mass*shift_error.square()).sum()/mass.sum()).sqrt()/abs(shift))))
    return rows


def run(config_path, archive, round3, output):
    started = perf_counter()
    if environment_manifest()['git_dirty'] is not False:
        raise ValueError('commit the sources before the fitted comparison')
    config_path, archive, round3, output = map(Path,(config_path,archive,round3,output))
    config = json.loads(config_path.read_bytes())
    ceiling_path = Path(__file__).resolve().parents[3]/config['baseline_config']
    ceiling = json.loads(ceiling_path.read_bytes())
    pool = checked_json(archive/'diagnostics/development_pool.json',ceiling['archive_sha256']['pool_file'])
    baseline = round3/'mixture_L0_100'
    control = checked_json(baseline/'manifest.json',config['baseline_sha256'])
    if any(run['completed_epoch'] != config['adam_updates'] for run in control['metrics']['runs']):
        raise ValueError('historical comparison does not match the declared budget')
    output.mkdir(parents=True)
    resolutions = ceiling['dev_resolutions']
    shift = config['constant_shift']
    baseline_shift = _audit(pool,resolutions,shift,[('reference',baseline,control)])
    provenance = config | dict(config_sha256=checksum(config_path),split_sha256=ceiling['archive_sha256']['pool_file'],
                              resolutions=resolutions,seeds=ceiling['seeds'])
    write_manifest(output/'reference_shift.json',provenance,
                   dict(rows=baseline_shift,test_evaluated=False),perf_counter()-started)
    print(f'Reference shift audit complete, {len(baseline_shift)} rows',flush=True)
    candidate = run_ceiling(ceiling_path,archive,output/'lifted',round3/'integrity/manifest.json','L0',
                            pool_size=config['pool_size'],target=config['adam_updates'],
                            boundary_lifting=config['boundary_lifting'],intervention=provenance)
    shifted = _audit(pool,resolutions,shift,[('lifted',output/'lifted',candidate)])
    return write_manifest(output/'manifest.json',provenance,
        dict(test_evaluated=False,shift_audit=baseline_shift+shifted,
             candidate_manifest_sha256=checksum(output/'lifted/manifest.json'),
             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),perf_counter()-started)
