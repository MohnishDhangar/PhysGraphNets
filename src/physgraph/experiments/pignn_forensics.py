"""Independent checkpoint diagnostics for the original multigeometry failures."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.fem.assembly import assemble
from physgraph.fem.elliptic import solve
from physgraph.fem.geometry import element_geometry
from physgraph.io.manifest import write_manifest
from physgraph.training.pignn import prepare_sample, predict, make_pignn_model


def p1_metrics(mesh, prediction, target):
    e2 = eh = t2 = th = 0.
    for tri in mesh.triangles:
        area, gradients = element_geometry(mesh.nodes[tri])
        delta, reference = prediction[tri]-target[tri], target[tri]
        e2 += area/12*(delta @ delta+delta.sum()**2)
        t2 += area/12*(reference @ reference+reference.sum()**2)
        eh += area*np.sum((delta @ gradients)**2)
        th += area*np.sum((reference @ gradients)**2)
    return dict(relative_fem_l2=float(np.sqrt(e2/max(t2, 1e-24))),
                relative_fem_h1=float(np.sqrt(eh/max(th, 1e-24))),
                absolute_fem_l2=float(np.sqrt(e2)), absolute_fem_h1=float(np.sqrt(eh)))


def _quantiles(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    q = np.quantile(values, [0, .01, .5, .99, 1])
    return dict(min=float(q[0]), p01=float(q[1]), median=float(q[2]),
                p99=float(q[3]), max=float(q[4]))


def _feature_report(sample, normalization, geometry_features=False, operator_features=False):
    node_names = (['x', 'y', 'diffusion', 'reaction', 'source', 'dirichlet', 'dirichlet_mask', 'boundary', 'node_area']
                  if not geometry_features else
                  ['normalized_x', 'normalized_y', 'diffusion', 'reaction', 'source', 'dirichlet',
                   'dirichlet_mask', 'boundary', 'node_area_over_h2', 'log_domain_scale', 'log_mesh_scale'])
    edge_names = (['displacement_x', 'displacement_y', 'length', 'normal_x', 'normal_y',
                   'neumann_flux', 'neumann_mask', 'boundary'] if not geometry_features else
                  ['displacement_x_over_h', 'displacement_y_over_h', 'length_over_h', 'normal_x', 'normal_y',
                   'neumann_flux', 'neumann_mask', 'boundary', 'log_mesh_scale'])
    if operator_features:
        node_names += ['quadrature_weak_load', 'log_stiffness_diagonal']
    node_mean, node_scale, edge_mean, edge_scale = normalization
    z_nodes = (sample.nodes-node_mean)/node_scale
    z_edges = (sample.edges-edge_mean)/edge_scale
    def columns(names, z):
        result = {}
        for index, name in enumerate(names):
            values = z[:, index].detach().numpy()
            result[name] = _quantiles(values) | {'fraction_abs_z_gt_3': float(np.mean(np.abs(values) > 3))}
        return result
    tri = sample.mesh.triangles
    graph_edges = np.unique(np.sort(np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]])), axis=1), axis=0)
    lengths = np.linalg.norm(sample.mesh.nodes[graph_edges[:, 0]]-sample.mesh.nodes[graph_edges[:, 1]], axis=1)
    areas = np.array([element_geometry(sample.mesh.nodes[tri])[0] for tri in sample.mesh.triangles])
    edge_lengths = np.stack([np.linalg.norm(sample.mesh.nodes[tri]-np.roll(sample.mesh.nodes[tri], 1, axis=0), axis=1)
                             for tri in sample.mesh.triangles])
    quality = 4*np.sqrt(3)*areas/np.maximum(np.square(edge_lengths).sum(1), 1e-30)
    return dict(nodes=len(sample.mesh.nodes), triangles=len(sample.mesh.triangles),
                directed_edges=sample.edges.shape[0], edge_length=_quantiles(lengths),
                element_area=_quantiles(areas), triangle_quality=_quantiles(quality),
                node_features=columns(node_names, z_nodes), edge_features=columns(edge_names, z_edges))


def forensic_audit(baseline, output):
    baseline, dest = Path(baseline), Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('output must be empty')
    started = perf_counter()
    original = json.loads((baseline/'manifest.json').read_text())
    config = original['config']['experiment']
    rows = []
    with cpu_runtime(1):
        samples = {}
        for split in ('train', 'validation'):
            samples[split] = []
            for spec in config[f'{split}_instances']:
                identity, mesh, case = build_instance(spec, config['resolution'])
                sample = prepare_sample(identity, mesh, case.problem)
                reference = solve(mesh, case.problem)
                a7 = assemble(mesh, case.problem, 7)
                u = torch.tensor(reference.values)
                residual = sample.operator.residual(u).numpy()
                parity = (reference.assembly.stiffness @ reference.values-reference.assembly.load)[sample.operator.free]
                q7 = (a7.stiffness @ reference.values-a7.load)[sample.operator.free]
                samples[split].append((spec['family'], sample, reference, case, dict(
                    residual_parity_max=float(np.max(np.abs(residual-parity))),
                    fem_residual_norm=float(np.linalg.norm(residual)),
                    quadrature7_residual_norm=float(np.linalg.norm(q7)), scale=sample.operator.scale)))
        for old in original['metrics']['runs']:
            checkpoint = baseline/old['variant']/f"seed_{old['seed']}"/'training/checkpoint.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            cfg = state['config']
            model = make_pignn_model(cfg['width'], cfg['depth'], cfg['architecture'])
            model.load_state_dict(state['best_model'])
            normalization = [torch.tensor(a, dtype=torch.float64) for a in cfg['normalization']]
            for split in samples:
                for index, (family, sample, reference, case, checks) in enumerate(samples[split]):
                    prediction = predict(model, sample, normalization)
                    loss = sample.operator.loss(prediction)
                    gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
                    metrics = p1_metrics(sample.mesh, prediction.detach().numpy(), reference.values)
                    discrepancy = (max(abs(metrics[k]-old['validation'][index][k]) for k in ('relative_fem_l2', 'relative_fem_h1'))
                                   if split == 'validation' else None)
                    rows.append(dict(variant=old['variant'], seed=old['seed'], split=split, family=family,
                                     identity=sample.identity, **checks, **metrics, physics_loss=loss.item(),
                                     gradient_norm=sum(g.square().sum().item() for g in gradients if g is not None)**.5,
                                     saved_metric_discrepancy=discrepancy))
    return write_manifest(dest/'manifest.json', {'baseline': str(baseline)}, {'rows': rows}, perf_counter()-started)


def transfer_postmortem(study, variant, protocol, output):
    """Read-only resolution-transfer replay of one frozen checkpoint.

    This post-holdout audit cannot be used for model selection. It records the
    raw prediction, both fixed fine smoothers, Galerkin correction, equation
    residual and energy errors at every declared resolution, plus feature-scale
    shifts and normalized-input sensitivities.
    """
    from physgraph.models.fem_messages import local_fem_correction, prepare_coarse_space
    from physgraph.io.source_snapshot import snapshot_source
    from physgraph.visualization.pignn_diagnostics import diagnostic_figure
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('output must be empty')
    config = json.loads(Path(protocol).read_text())
    protocol_sha = __import__('hashlib').sha256(Path(protocol).read_bytes()).hexdigest()
    seed = config['seeds'][0]
    checkpoint = Path(study)/variant/f'seed_{seed}'/'training/checkpoint.pt'
    checkpoint_sha = __import__('hashlib').sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    cfg = state['config']
    model = make_pignn_model(cfg['width'], cfg['depth'], cfg['architecture'],
                             node_features=cfg.get('node_feature_count', 9),
                             edge_features=cfg.get('edge_feature_count', 8))
    model.load_state_dict(state['best_model']); model.eval()
    normal = [torch.tensor(a, dtype=torch.float64) for a in cfg['normalization']]
    source = snapshot_source(dest/'source.zip')
    started = perf_counter(); rows = []
    with cpu_runtime(1):
        for n in config['resolutions']:
            for item in config['cases']:
                identity, mesh, case = build_instance(item['instance'], n)
                sample = prepare_sample(identity, mesh, case.problem,
                                        geometry_features=cfg.get('geometry_features', False),
                                        operator_features=cfg.get('operator_features', False))
                operator = sample.operator
                reference = solve(mesh, case.problem)
                with torch.no_grad():
                    raw = predict(model, sample, normal)
                    fine_steps = cfg.get('correction_steps', 4)
                    coarse_size = cfg.get('coarse_size', 8)
                    pre = local_fem_correction(raw, operator, fine_steps//2)
                    p, factor = prepare_coarse_space(operator, sample.nodes, coarse_size)
                    coarse_rhs = p.T @ operator.residual(pre, free_only=False)
                    coarse = operator.constrain(pre-p @ torch.cholesky_solve(coarse_rhs[:, None], factor)[:, 0])
                    final = local_fem_correction(coarse, operator, fine_steps-fine_steps//2)
                diagonal = torch.zeros_like(operator.values).index_add(
                    0, operator.triangles.flatten(),
                    operator.matrices.diagonal(dim1=1, dim2=2).flatten())[operator.free].numpy()
                a = (operator.cholesky @ operator.cholesky.T).numpy()
                eigenvalues = np.linalg.eigvalsh(a/np.sqrt(diagonal[:, None]*diagonal[None, :]))
                independent_a = reference.assembly.stiffness
                independent_b = reference.assembly.load
                prescribed = operator.prescribed.numpy()
                free = np.flatnonzero(~prescribed)
                rhs_norm = max(float(np.linalg.norm(independent_b[free])),
                               float(np.linalg.norm((independent_a@reference.values)[free])), 1e-30)
                gradients = {}
                stages = {}
                for name, field in (('raw', raw), ('pre', pre), ('coarse', coarse), ('final', final)):
                    values = field.detach().numpy()
                    delta = values-reference.values
                    energy_numerator = float(delta@(independent_a@delta))
                    energy_denominator = float(reference.values@(independent_a@reference.values))
                    residual = independent_a@values-independent_b
                    weak_residual = operator.residual(field, free_only=False).detach().numpy()
                    p1_grad = []
                    for tri in mesh.triangles:
                        _, basis = element_geometry(mesh.nodes[tri])
                        p1_grad.append(float(np.linalg.norm((delta[tri])@basis)))
                    gradients[name] = p1_grad
                    stages[name] = p1_metrics(mesh, values, reference.values) | {
                        'physics_energy_loss': float(operator.loss(field).item()),
                        'relative_energy_error': float(np.sqrt(max(energy_numerator, 0.)/
                                                                max(energy_denominator, 1e-30))),
                        'assembled_free_residual_absolute': float(np.linalg.norm(residual[free])),
                        'assembled_free_residual_relative_rhs': float(np.linalg.norm(residual[free])/rhs_norm),
                        'weak_vs_independent_residual_max': float(np.max(np.abs(weak_residual-residual))),
                    }
                # Input sensitivities are computed on the frozen, uncorrected model.
                node_input = sample.nodes.detach().clone().requires_grad_(True)
                edge_input = sample.edges.detach().clone().requires_grad_(True)
                raw_input = model((node_input-normal[0])/normal[1], (edge_input-normal[2])/normal[3],
                                  sample.edge_index, operator.prescribed, operator.values)
                input_grads = torch.autograd.grad(operator.loss(raw_input), (node_input, edge_input),
                                                  allow_unused=True)
                grad_norms = [0. if grad is None else float(torch.linalg.vector_norm(grad)) for grad in input_grads]
                feature_report = _feature_report(sample, normal, cfg.get('geometry_features', False),
                                                 cfg.get('operator_features', False))
                row = dict(case=item['name'], category=item.get('category'), family=item['instance']['family'],
                           identity=identity, resolution=n, seed=seed, free_dofs=len(operator.free),
                           coarse_dofs=p.shape[1], jacobi_min_eigenvalue=float(eigenvalues[0]),
                           jacobi_max_eigenvalue=float(eigenvalues[-1]), stages=stages,
                           input_gradient_norms={'nodes': grad_norms[0], 'edges': grad_norms[1]},
                           mesh_features=feature_report,
                           energy_contraction=stages['final']['physics_energy_loss']/
                                              max(stages['raw']['physics_energy_loss'], 1e-30))
                rows.append(row)
                archive = dict(nodes=mesh.nodes, triangles=mesh.triangles, reference=reference.values,
                               raw=raw.detach().numpy(), pre=pre.detach().numpy(), coarse=coarse.detach().numpy(),
                               final=final.detach().numpy(),
                               free_mask=~prescribed)
                for name, field in (('raw', raw), ('pre', pre), ('coarse', coarse), ('final', final)):
                    values = field.detach().numpy()
                    residual = independent_a@values-independent_b
                    archive[f'{name}_residual'] = residual
                    archive[f'{name}_gradient_error'] = np.asarray(gradients[name])
                np.savez_compressed(dest/f"{item['name']}_n{n}_stages.npz", **archive)
                if n == max(config['resolutions']) and item['instance']['family'] in ('cylinder', 'airfoil'):
                    for stage in ('raw', 'final'):
                        residual = independent_a@archive[stage]-independent_b
                        residual[prescribed] = 0.
                        diagnostic_figure(dest/f"{item['name']}_n{n}_{stage}.png", mesh,
                                          archive[stage], reference.values, residual)
    return write_manifest(dest/'manifest.json', {'study': str(study), 'variant': variant,
                          'checkpoint_sha256': checkpoint_sha, 'protocol': str(protocol),
                          'protocol_sha256': protocol_sha, 'source': source,
                          'purpose': 'post-holdout diagnosis only; not model selection'},
                          {'rows': rows}, perf_counter()-started)
