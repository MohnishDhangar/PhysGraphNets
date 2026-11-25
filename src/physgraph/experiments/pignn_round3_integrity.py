"""Development-only audits of archived screening results and discrete solvers."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_baselines import conventional_pinn, restore_fit
from physgraph.experiments.pignn_fit_diagnostic import prepare
from physgraph.fem.quadrature import triangle_rule
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.models.fem_messages import _v_cycle, local_fem_correction, prepare_multilevel_hierarchy
from physgraph.training.pignn import predict


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_json(path, expected):
    if checksum(path) != expected:
        raise ValueError(f'checksum mismatch: {path}')
    return json.loads(Path(path).read_bytes())


def laplace_stiffness(example):
    mesh = example.sample.mesh
    local = example.areas[:, None, None]*np.einsum('eid,ejd->eij', example.gradients, example.gradients)
    return coo_matrix((local.ravel(), (np.repeat(mesh.triangles, 3, axis=1).ravel(),
                         np.tile(mesh.triangles, (1, 3)).ravel())),
                      shape=(len(mesh.nodes), len(mesh.nodes))).tocsr()


def spectrum(example, matrix, fields):
    free = example.sample.operator.free.numpy()
    mass = example.sample.operator.mass.numpy()[free]
    scaling = diags(mass**-.5)
    operator = scaling@matrix[free][:, free]@scaling
    size = len(free)
    count = max(1, int(np.ceil(size*.1)))
    low, high = [], []
    if size <= 1024:
        values, vectors = eigh(operator.toarray(), check_finite=False)
        low, high = (values[:count], vectors[:, :count]), (values[-count:], vectors[:, -count:])
    else:
        start = np.random.default_rng(8301).standard_normal(size)
        low = eigsh(operator, k=count, sigma=0., which='LM', v0=start, tol=1e-8)
        high = eigsh(operator, k=count, which='LA', v0=start, tol=1e-8)

    def decompose(field):
        error = field-example.fem.values
        if np.any(error[example.sample.operator.prescribed.numpy()] != 0):
            raise ValueError('spectral H1 partition requires the same prescribed boundary')
        vector = np.sqrt(mass)*error[free]
        power, energy = float(vector@vector), float(error@(matrix@error))
        bands = {}
        for name, (values, vectors) in [('bottom_10pct', low), ('top_10pct', high)]:
            projection = (vectors.T@vector)**2
            bands[name] = dict(power_fraction=float(projection.sum()/max(power,1e-32)),
                               h1_squared_fraction=float(values@projection/max(energy,1e-32)),
                               eigenvalue_min=float(values.min()), eigenvalue_max=float(values.max()))
        bands['middle'] = {name:1-bands['bottom_10pct'][name]-bands['top_10pct'][name]
                           for name in ('power_fraction','h1_squared_fraction')}
        return dict(bands=bands, nodal_lumped_error_power=power, h1_error_squared=energy,
                    modes_per_tail=count, free_dofs=size)
    return [decompose(field) for field in fields]


def _extremes(matrix, seed):
    size = matrix.shape[0]
    if size <= 32:
        values = np.linalg.eigvalsh(matrix.toarray())
        return float(values[0]), float(values[-1])
    v0 = np.random.default_rng(seed).standard_normal(size)
    low = eigsh(matrix, k=1, sigma=0, which='LM', v0=v0, return_eigenvectors=False)[0]
    high = eigsh(matrix, k=1, which='LA', v0=v0, return_eigenvectors=False)[0]
    return float(low), float(high)


def _pcg_trace(A, apply, residual, maximum=80):
    steps = []
    z = apply(residual)
    force = np.linalg.norm(residual)
    direction = z.copy()
    dot = float(residual@z)
    for iteration in range(maximum):
        action = A@direction
        curvature = float(direction@action)
        norm = float(np.linalg.norm(residual))
        steps.append(dict(iteration=iteration, r_dot_pr=dot, curvature=curvature, relative_residual=norm/force))
        if curvature <= 0 or dot <= 0 or norm/force <= 1e-9 or not np.isfinite([dot,curvature]).all():
            break
        residual = residual-(dot/curvature)*action
        z = apply(residual)
        update = float(residual@z)
        direction = z+(update/dot)*direction
        dot = update
    return steps


def pcg_diagnosis(example, label):
    sample = example.sample
    fem = example.fem
    matrix = fem.reduced.matrix
    minimum, maximum = _extremes(matrix, 47)
    levels, coarsest = prepare_multilevel_hierarchy(sample.operator, sample.nodes)
    pts = np.einsum('qi,eid->eqd', triangle_rule(4)[0], sample.mesh.nodes[sample.mesh.triangles]).reshape(-1,2)
    conductivity, reaction = example.case.problem.diffusion(pts), example.case.problem.reaction(pts)
    spectral_levels = []
    for depth, (operator, prolongation) in enumerate(levels):
        inv_root = diags(operator.diagonal()**-.5)
        scaled = inv_root@operator@inv_root
        # The Galerkin V cycle uses omega=.5, so scaled eigenvalues >=4 are unsafe.
        largest, mode = eigsh(scaled, k=1, which='LA', v0=np.random.default_rng(depth+22).standard_normal(scaled.shape[0]))
        smallest, largest_raw = _extremes(operator, depth+5)
        r = operator@(inv_root@mode[:,0])
        current = _v_cycle(levels, coarsest, depth, r)
        spectral_levels.append(dict(depth=depth, dofs=len(r), scaled_eigenvalue_max=float(largest[0]),
                                    operator_lambda_min=smallest, operator_lambda_max=largest_raw,
                                    transfer_col_norm_min=float(np.sqrt(prolongation.power(2).sum(0)).min()),
                                    r_dot_pr_for_scaled_top_mode=float(r@current/(r@r))))
    coarse_values = np.linalg.eigvalsh(coarsest.toarray())

    def apply(vector):
        return _v_cycle(levels, coarsest, 0, vector)

    rng = np.random.default_rng(191)
    probes = []
    for _ in range(16):
        x, y = rng.standard_normal((2,matrix.shape[0]))
        px, py = apply(x), apply(y)
        probes.append(dict(x_dot_px=float(x@px/(x@x)),
                           symmetry_defect=float(abs(x@py-px@y)/max(np.linalg.norm(x)*np.linalg.norm(py),
                                                 np.linalg.norm(y)*np.linalg.norm(px),1e-32))))
    iterations = _pcg_trace(matrix, apply, fem.reduced.rhs.copy())
    return example.metadata | dict(comparison=label, class_='C', lambda_min=minimum, lambda_max=maximum,
        diffusion_range=[float(conductivity.min()),float(conductivity.max())],
        reaction_range=[float(reaction.min()),float(reaction.max())],
        coarse_eigenvalue_min=float(coarse_values[0]), coarse_eigenvalue_max=float(coarse_values[-1]),
        levels=spectral_levels, probes=probes, zero_start_pcg_trace=iterations)


def _roughness(example, stiffness, field):
    defect = stiffness@field
    free = example.sample.operator.free.numpy()
    measure = example.sample.operator.mass.numpy()[free]
    return dict(free_laplace_lumped_norm=float(np.sqrt(np.sum(defect[free]**2/measure))),
                h1_seminorm=float(np.sqrt(max(field@(stiffness@field),0.))))


def _score_runs(archive, config):
    settings = config['archive_sha256']
    diagnostics = checked_json(archive/'diagnostics/manifest.json', settings['diagnostics'])['metrics']['runs']
    hypotheses = checked_json(archive/'hypotheses/manifest.json', settings['hypotheses'])['metrics']['runs']
    results = []
    for name, runs in (('matched_baseline', diagnostics), ('longer', hypotheses)):
        for run in runs:
            if run['settings']['name'] != name:
                continue
            history = run['history']
            best = min(history,key=lambda row: row['selection_score'])
            if best['epoch'] != run['best_epoch'] or history[-1]['epoch'] != run['epochs']:
                raise ValueError('archived checkpoint epochs disagree with score history')
            results.append({key:run[key] for key in ('seed','epochs','best_epoch','best_score','history',
                                                     'checkpoint_sha256')} | {'variant':name})
    return results, hypotheses


def audit(config_path, archive, output):
    env = environment_manifest()
    if env['git_dirty'] is not False:
        raise ValueError('commit integrity inputs before evaluation')
    start = perf_counter()
    archive, output = Path(archive), Path(output)
    config = json.loads(Path(config_path).read_bytes())
    output.mkdir(parents=True)
    pool = checked_json(archive/'diagnostics/development_pool.json',config['archive_sha256']['pool_file'])
    archived_controls = checked_json(archive/'controls_retry/manifest.json',config['archive_sha256']['controls'])['metrics']['rows']
    scores, hypotheses = _score_runs(archive, config)
    failed = [r for r in archived_controls if r.get('method')=='pcg_zero' and r.get('status')=='FAILED']
    pivot = []
    for row in failed:
        pivot.append(pcg_diagnosis(prepare(row,row['resolution']), 'randomized failure case'))
    spec = {'family':'cylinder'}
    for n in (3,4,5,7,9):
        identity, _, _ = build_instance(spec,n)
        pivot.append(pcg_diagnosis(prepare(dict(specification=spec,identity=identity,family='cylinder',
                                               category='dirichlet'),n), 'historical cylinder definition'))
    print('A2 audited',len(pivot),'cases',flush=True)
    fits = [r for r in hypotheses if r['settings']['name']=='initial_scale']
    models = []
    spectral, jacobi, roughness = [], [], []
    for row in pool['dev']:
        for resolution in config['dev_resolutions']:
            example = prepare(row,resolution)
            if not models:
                for run in fits:
                    name = f"initial_scale_seed_{run['seed']}"
                    models.append(restore_fit(archive/'hypotheses'/name/'checkpoint.pt',run['checkpoint_sha256'],example))
            stiffness = laplace_stiffness(example)
            with torch.no_grad():
                fields = [predict(model,example.sample,normal) for model, normal in models]
            for run, field, modes in zip(fits,fields,spectrum(example,stiffness,[f.numpy() for f in fields])):
                spectral.append(example.metadata | modes | {'seed':run['seed'],'class_':'L0'})
                for steps in (0,1,2,5,10):
                    values = local_fem_correction(field,example.sample.operator,steps)
                    l2,h1 = example.errors(values.detach().numpy())
                    jacobi.append(example.metadata | dict(seed=run['seed'],sweeps=steps,class_='C' if steps else 'L0',
                                  relative_fem_l2=l2, relative_fem_h1=h1,
                                  max_dirichlet_error=float((values[example.sample.operator.prescribed]-
                                    example.sample.operator.values[example.sample.operator.prescribed]).abs().max())))
            matched = {(r['method']):r for r in archived_controls
                       if r['identity']==row['identity'] and r['resolution']==resolution}
            if matched:
                # Replay the fixed archived conventional fit because its values were not saved.
                values, _, _ = conventional_pinn(example)
                check = matched['strong_residual_pinn']
                np.testing.assert_allclose(example.errors(values),
                     (check['relative_fem_l2'],check['relative_fem_h1']),rtol=1e-10,atol=1e-12)
                raw = matched['matched_baseline']
                with np.load(archive/'controls_retry'/raw['field_path']) as field:
                    if checksum(archive/'controls_retry'/raw['field_path']) != raw['field_sha256']:
                        raise ValueError('archived baseline field checksum mismatch')
                    pignn = field['prediction'].copy()
                for name, value, cls in [('archived_shared_pignn',pignn,'L0'),('replayed_conventional_pinn',values,'L0'),
                                        ('independent_fem',example.fem.values,'C')]:
                    roughness.append(example.metadata | _roughness(example,stiffness,value) |
                                     dict(method=name, class_=cls,seed=0))
        print('A3/A4 completed identity',row['identity'][:8],flush=True)
    if environment_manifest()['git_dirty'] is not False:
        raise RuntimeError('checkout changed during integrity audit')
    return write_manifest(output/'manifest.json',config | {'config_sha256':checksum(config_path)},
                          {'A1':scores,'A2':pivot,'A3_spectral':spectral,'A3_jacobi':jacobi,
                           'A4':roughness,'test_evaluated':False},perf_counter()-start)
