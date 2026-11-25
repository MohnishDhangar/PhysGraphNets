"""Matched development controls. Raw learning and numerical correction stay separate."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from torch import nn

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.evaluation.pignn import evaluate_prediction
from physgraph.experiments.pignn_fit_diagnostic import fit, prepare
from physgraph.fem.elliptic import solve
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.models.fem_messages import (
    conjugate_gradient_correction, multilevel_pcg_correction, prepare_multilevel_hierarchy,
)
from physgraph.training.pignn import make_pignn_model, predict


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_fit(checkpoint, digest, example):
    path = Path(checkpoint)
    if _sha(path) != digest:
        raise ValueError(f'checkpoint checksum mismatch: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    settings = state['training']
    sample = example.sample
    model = make_pignn_model(settings.get('width',16), settings.get('depth',2),
                              settings.get('architecture','general_global'),
                              node_features=sample.nodes.shape[1], edge_features=sample.edges.shape[1])
    model.load_state_dict(state['model'])
    return model.eval(), state['normalization']


def conventional_pinn(example, steps=100):
    """Per-instance strong residual PINN with soft Dirichlet and conormal constraints."""
    mesh, problem = example.sample.mesh, example.case.problem
    boundary = example.fem.assembly.boundary
    seed = torch.Generator().manual_seed(0)
    torch.manual_seed(seed.initial_seed())
    indices = np.linspace(0, len(mesh.triangles)-1, min(96, len(mesh.triangles)), dtype=int)
    points = mesh.nodes[mesh.triangles[indices]].mean(1)
    interior = torch.tensor(points, requires_grad=True)
    k = torch.tensor(problem.diffusion(points))
    c = torch.tensor(problem.reaction(points))
    f = torch.tensor(problem.forcing(points))
    shifts = np.eye(2)*1e-5
    dk = torch.tensor(np.column_stack([(problem.diffusion(points+d)-problem.diffusion(points-d))/2e-5
                                       for d in shifts]))
    x_d = torch.tensor(mesh.nodes[boundary.dirichlet_nodes])
    values_d = torch.tensor(problem.boundary.dirichlet(x_d.numpy()))
    ends = mesh.nodes[boundary.neumann_edges]
    tangent = ends[:, 1]-ends[:, 0]
    normals = np.column_stack((tangent[:,1],-tangent[:,0]))
    normals /= np.linalg.norm(tangent,axis=1)[:,None]
    p_n = ends.mean(1)
    x_n = torch.tensor(p_n, requires_grad=True)
    k_normal = torch.tensor(problem.diffusion(p_n)[:,None]*normals) if len(ends) else None
    flux = torch.tensor(problem.boundary.neumann(p_n,normals)) if len(ends) else None
    model = nn.Sequential(nn.Linear(2,16), nn.Tanh(), nn.Linear(16,16), nn.Tanh(), nn.Linear(16,1)).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, foreach=False)
    t = perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        value = model(interior).squeeze(-1)
        grad, = torch.autograd.grad(value.sum(), interior, create_graph=True)
        laplacian = sum(torch.autograd.grad(grad[:,i].sum(), interior, create_graph=True)[0][:,i] for i in range(2))
        residual = -k*laplacian - (dk*grad).sum(1) + c*value - f
        loss = residual.square().mean()/max(f.square().mean().item(),1.) + (model(x_d).squeeze(-1)-values_d).square().mean()
        if len(ends):
            normal, = torch.autograd.grad(model(x_n).sum(), x_n, create_graph=True)
            loss = loss + ((normal*k_normal).sum(1)-flux).square().mean()/max(flux.square().mean().item(),1.)
        loss.backward()
        optimizer.step()
    elapsed = perf_counter()-t
    t = perf_counter()
    with torch.no_grad():
        prediction = model(torch.tensor(mesh.nodes)).squeeze(-1).numpy()
    return prediction, elapsed, perf_counter()-t


def compare(diagnosis, expected_sha256, output):
    revision = environment_manifest()
    if revision['git_dirty'] is not False:
        raise ValueError('commit the comparison code before running')
    diagnosis = Path(diagnosis)
    if _sha(diagnosis) != expected_sha256:
        raise ValueError('diagnostic manifest checksum mismatch')
    manifest = json.loads(diagnosis.read_bytes())
    pools = json.loads((diagnosis.parent/'development_pool.json').read_bytes())
    digest = hashlib.sha256(json.dumps(pools, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != manifest['config']['pool_sha256']:
        raise ValueError('development pool checksum mismatch')
    dest = Path(output)
    dest.mkdir(parents=True)
    t = perf_counter()
    rows = []
    with cpu_runtime(1):
        dev_rows = pools['dev'][:5]
        development = []
        for row in dev_rows:
            for n in (3,5,7,9):
                setup_start = perf_counter()
                development.append((prepare(row,n),perf_counter()-setup_start))
        training_rows = pools['train'][:10]
        run_by_name = {row['settings']['name']: row for row in manifest['metrics']['runs']
                       if row['settings']['seed'] == 0}
        models = {}
        for name in ('matched_baseline','supervised_control','hybrid_control'):
            run = run_by_name[name]
            models[name] = restore_fit(diagnosis.parent/(name+'_seed_0')/'checkpoint.pt',
                                       run['checkpoint_sha256'], development[0][0])
        for example, input_seconds in development:
            def record(name, cls, values, elapsed, train=0., setup=0., **extra):
                stats, _ = evaluate_prediction(example.sample,example.case,values,reference=example.fem)
                rows.append(example.metadata | stats | dict(method=name, class_=cls, seed=0, training_seconds=train,
                            field_seconds=elapsed, setup_seconds=setup) | extra)

            operator = example.sample.operator
            began = perf_counter()
            fem = solve(example.sample.mesh, example.case.problem)
            record('sparse_fem', 'C', fem.values, perf_counter()-began)
            for name, (model, normal) in models.items():
                began = perf_counter()
                with torch.no_grad():
                    field = predict(model,example.sample,normal)
                elapsed = perf_counter()-began
                run = run_by_name[name]
                record(name,run['class'],field.numpy(),elapsed,run['fit_seconds'],setup=input_seconds)
                if name == 'matched_baseline':
                    raw, inference = field, elapsed
                    archive = dest/f'{example.row["family"]}_n{example.resolution}_raw.npz'
                    values = field.numpy()
                    residual = example.fem.assembly.stiffness @ values - example.fem.assembly.load
                    np.savez_compressed(archive, prediction=values, reference=example.fem.values,
                                        residual=residual, dirichlet_mask=operator.prescribed.numpy())
                    rows[-1]['field_path'] = archive.name
                    rows[-1]['field_sha256'] = _sha(archive)
            began = perf_counter()
            prepare_multilevel_hierarchy(operator, example.sample.nodes)
            setup = perf_counter()-began
            starts = [('zero', torch.zeros_like(raw), 0.), ('learned', raw, inference)]
            for start_name, initial, infer in starts:
                for method in ('pcg', 'cg'):
                    began = perf_counter()
                    name = method+'_'+start_name
                    try:
                        if method == 'pcg':
                            field, stats = multilevel_pcg_correction(
                                initial, operator, example.sample.nodes, rtol=1e-9)
                        else:
                            field, stats = conjugate_gradient_correction(initial, operator, rtol=1e-9)
                    except ValueError as exc:
                        rows.append(example.metadata | dict(method=name, class_='C', seed=0,
                                    status='FAILED', reason=str(exc), field_seconds=perf_counter()-began+infer,
                                    setup_seconds=input_seconds+(setup if method == 'pcg' else 0.)))
                        continue
                    solve_seconds = perf_counter()-began
                    record(name, 'C', field.numpy(), solve_seconds+infer,
                           setup=input_seconds+(setup if method == 'pcg' else 0.), solver=stats,
                           status='CONVERGED' if stats['converged'] else 'FAILED_TOLERANCE',
                           inference_seconds=infer)
            field, training, inference = conventional_pinn(example)
            record('strong_residual_pinn','L0',field,inference,training)
        local_train = [prepare(row,n,labels=True,features=False) for row in training_rows for n in (3,5)]
        local_dev = [prepare(row,n,features=False) for row in dev_rows for n in (3,5,7,9)]
        for architecture in ('local','global_square'):
            subset = lambda items: items if architecture == 'local' else [row for row in items if row.row['specification']['family']=='square']
            result = fit(subset(local_train),subset(local_dev),{'class':'L2','seed':0,'epochs':100,
                         'seconds':90,'architecture':architecture},dest/architecture)
            rows.extend(row | dict(method=architecture,class_='L2',seed=0,training_seconds=result['fit_seconds'])
                        for row in result['rows'] if row['split']=='dev')
    if environment_manifest()['git_dirty'] is not False:
        raise RuntimeError('comparison tree changed while producing results')
    return write_manifest(dest/'manifest.json', {'diagnosis_sha256':expected_sha256,'pool_sha256':digest,
                          'cases_selected':'first interleaved development identity in each family','seed':0},
                          {'rows':rows,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                           'test_evaluated':False},perf_counter()-t)


def demo(checkpoint, digest, output, resolution, mesh_path, case_path):
    from dataclasses import replace

    from physgraph.datasets.pignn_development import specifications
    from physgraph.io.mesh_import import load_mesh
    from physgraph.training.pignn import prepare_sample

    if environment_manifest()['git_dirty'] is not False:
        raise ValueError('commit demo source before recording evidence')
    dest = Path(output)
    dest.mkdir(parents=True)
    started = perf_counter()
    family, spec = next(specifications(26112577,1))
    if case_path:
        spec = json.loads(Path(case_path).read_bytes())
        family = spec.get('family','square')
    from physgraph.datasets.pignn import build_instance
    identity, _, _ = build_instance(spec,resolution)
    row = {'identity':identity,'family':family,'category':spec['physics']['boundary_mode'],'specification':spec}
    with cpu_runtime(1):
        example = prepare(row,resolution)
        if mesh_path:
            mesh = load_mesh(mesh_path).mesh
            sample = prepare_sample(identity,mesh,example.case.problem,energy_limit=0,geometry_features=True)
            example = replace(example, sample=sample, fem=solve(mesh,example.case.problem))
        model, normal = restore_fit(checkpoint,digest,example)
        with torch.no_grad():
            field = predict(model,example.sample,normal)
        metrics, _ = evaluate_prediction(example.sample,example.case,field.numpy(),reference=example.fem)
    return write_manifest(dest/'manifest.json',{'case':spec,'resolution':resolution,'identity':identity,
                          'checkpoint_sha256':digest,'mesh_sha256':None if not mesh_path else _sha(Path(mesh_path))},
                          metrics | {'validation_scope':'development demo only',
                                     'class_':'L0 checkpoint with FEM evaluation','test_evaluated':False},
                          perf_counter()-started)
