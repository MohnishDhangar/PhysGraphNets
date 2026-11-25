"""CPU FP64 scalar graph training with genuinely optional FEM labels."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.graph.dirichlet_lift import dirichlet_lift, reconstruct_prediction
from physgraph.graph.mesh import build_graph, physical_features
from physgraph.io.manifest import write_manifest
from physgraph.losses.weak_form import prepare_weak_form
from physgraph.models.gnn import GraphNetwork
from physgraph.training.gnn import source_fingerprint


@dataclass(frozen=True)
class PhysicsSample:
    identity: str
    mesh: object
    operator: object
    nodes: torch.Tensor
    edges: torch.Tensor
    edge_index: torch.Tensor
    target: torch.Tensor | None = None
    geometry_features: bool = False
    operator_features: bool = False
    lift: torch.Tensor | None = None


def prepare_sample(identity, mesh, problem, *, target=None, energy_limit=1024,
                   geometry_features=False, operator_features=False, boundary_lifting=False):
    if any(type(flag) is not bool for flag in (geometry_features, operator_features, boundary_lifting)):
        raise ValueError('physical feature flags must be boolean')
    graph = build_graph(mesh)
    inputs = physical_features(mesh, graph, problem)
    coordinates = graph.nodes
    displacement, length, node_area = graph.displacement, graph.length, graph.node_area
    if geometry_features:
        domain_scale = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
        mesh_scale = float(np.median(graph.length))
        if not np.isfinite([domain_scale, mesh_scale]).all() or min(domain_scale, mesh_scale) <= 0:
            raise ValueError('geometry feature scales must be positive and finite')
        center = .5*(mesh.nodes.min(0)+mesh.nodes.max(0))
        coordinates = (graph.nodes-center)/domain_scale
        displacement = graph.displacement/mesh_scale
        length = graph.length/mesh_scale
        node_area = graph.node_area/(mesh_scale**2)
    operator = prepare_weak_form(mesh, problem, energy_limit=energy_limit)
    coefficients, trace = inputs['coefficients'], inputs['dirichlet_values']
    lift = None
    if boundary_lifting:
        mean, centered, envelope = dirichlet_lift(mesh, problem.boundary, operator)
        coefficients[:, 2] -= mean*coefficients[:, 1]
        trace[inputs['dirichlet_mask']] -= mean
        lift = torch.tensor(np.column_stack((mean+centered, envelope)))
    node_columns = [coordinates, coefficients, trace,
                    inputs['dirichlet_mask'], graph.boundary, node_area]
    edge_columns = [displacement, length, graph.outward_normal, inputs['neumann_flux'],
                    inputs['neumann_mask'], graph.edge_boundary]
    if geometry_features:
        node_columns.extend((np.full((len(mesh.nodes), 1), np.log(domain_scale)),
                             np.full((len(mesh.nodes), 1), np.log(mesh_scale))))
        edge_columns.append(np.full((len(graph.length), 1), np.log(mesh_scale)))
    if operator_features:
        # These are quadrature-assembled physical inputs, not solution labels.
        # The nodal weak load distinguishes smooth sources that alias at nodes.
        rhs = torch.zeros_like(operator.values).index_add(
            0, operator.triangles.flatten(), operator.loads.flatten())+operator.boundary_load
        diagonal = torch.zeros_like(operator.values).index_add(
            0, operator.triangles.flatten(), operator.matrices.diagonal(dim1=1, dim2=2).flatten())
        if boundary_lifting:
            # Center the quadrature weak load by the same constant as the nodal forcing.
            reaction_load = torch.zeros_like(rhs).index_add(
                0, operator.triangles.flatten(), operator.matrices.sum(2).flatten())
            rhs = rhs-mean*reaction_load
        node_columns.extend((rhs.numpy()[:, None], torch.log(diagonal.clamp_min(1e-30)).numpy()[:, None]))
    if boundary_lifting:
        node_columns.extend((centered, envelope))
    nodes = np.column_stack(node_columns)
    edges = np.column_stack(edge_columns)
    label = None if target is None else torch.tensor(np.array(target), dtype=torch.float64)
    if label is not None and (label.shape != (len(mesh.nodes),) or not torch.isfinite(label).all()):
        raise ValueError('invalid optional FEM target')
    return PhysicsSample(identity, mesh, operator,
                         torch.tensor(nodes), torch.tensor(edges), torch.tensor(graph.edge_index), label,
                         geometry_features, operator_features, lift)


def data_loss(prediction, sample, objective='mse', h1_weight=1.):
    if sample.target is None:
        raise ValueError('supervised/hybrid mode requires FEM targets')
    error = prediction-sample.target
    if objective == 'mse':
        return (sample.operator.mass*error.square()).sum()/sample.operator.mass.sum()
    if objective != 'sobolev':
        raise ValueError('unknown data objective')
    from types import SimpleNamespace
    from physgraph.losses.gnn import sobolev_loss
    batch = SimpleNamespace(triangles=sample.mesh.triangles, node_features=sample.mesh.nodes,
                            fem_solution=sample.target.numpy(), triangle_ptr=[0, len(sample.mesh.triangles)])
    return sobolev_loss(prediction, batch, h1_weight)


def sample_checksum(sample, *, include_target=False):
    digest = hashlib.sha256(sample.identity.encode())
    for tensor in (sample.nodes, sample.edges, sample.edge_index, sample.operator.triangles,
                   sample.operator.matrices, sample.operator.loads, sample.operator.boundary_load,
                   sample.operator.values, sample.operator.mass, sample.operator.free):
        a = tensor.numpy()
        digest.update(str((a.dtype.str, a.shape)).encode()+a.tobytes())
    if sample.lift is not None:
        digest.update(sample.lift.numpy().tobytes())
    digest.update(repr((sample.operator.scale, sample.operator.mass_factor)).encode())
    if include_target:
        if sample.target is None:
            raise ValueError('missing FEM target')
        digest.update(sample.target.numpy().tobytes())
    return digest.hexdigest()


def predict(model, sample, normalization, *, apply_correction=True):
    mean, scale, edge_mean, edge_scale = normalization
    field = model((sample.nodes-mean)/scale, (sample.edges-edge_mean)/edge_scale,
                  sample.edge_index, sample.operator.prescribed, sample.operator.values)
    field = reconstruct_prediction(field, sample.lift, sample.operator.prescribed, sample.operator.values)
    if apply_correction and getattr(model, 'correction_steps', 0):
        from physgraph.models.fem_messages import local_fem_correction, two_level_correction
        if getattr(model, 'coarse_size', 0):
            field = two_level_correction(field, sample.operator, sample.nodes, model.correction_steps, model.coarse_size)
        else:
            field = local_fem_correction(field, sample.operator, model.correction_steps)
    return field


def fit_input_normalization(training, method):
    # Input statistics are fit only on training data. No solution normalization.
    def statistics(samples, attribute):
        if method == 'node_pooled':
            joined = torch.cat([getattr(sample, attribute) for sample in samples])
            mean = joined.mean(0)
            scale = joined.std(0, correction=0)
            return mean, torch.where(scale > 1e-12, scale, torch.ones_like(scale))
        # Give each physical identity equal influence. Refinements of the same
        # identity are averaged within that group, and dense graphs do not
        # dominate normalization merely by containing more nodes/edges.
        grouped = {}
        for sample in samples:
            values = getattr(sample, attribute)
            moments = (values.mean(0), values.square().mean(0))
            grouped.setdefault(sample.identity, []).append(moments)
        first, second = [], []
        for moments in grouped.values():
            first.append(torch.stack([item[0] for item in moments]).mean(0))
            second.append(torch.stack([item[1] for item in moments]).mean(0))
        mean = torch.stack(first).mean(0)
        variance = (torch.stack(second).mean(0)-mean.square()).clamp_min(0)
        scale = variance.sqrt()
        return mean, torch.where(scale > 1e-12, scale, torch.ones_like(scale))
    return (*statistics(training, 'nodes'), *statistics(training, 'edges'))


def train(*, training, validation, output, mode='physics', norm='energy', objective='mse',
          physics_weight=1., data_weight=1., h1_weight=1., epochs=100, width=32, depth=3,
          learning_rate=.001, seed=0, resume=None, architecture='local', correction_steps=0,
          max_gradient_norm=None, coarse_size=0, balancing='fixed',
          input_normalization='identity_balanced', validation_norm=None):
    """Select by validation objective only; never accept a test dataset.

    Physics mode neither hashes nor reads labels, including during selection.
    Samples from one physical identity cannot straddle fit/selection sets.
    """
    training, validation = tuple(training), tuple(validation)
    physics_objectives = ('energy', 'mass', 'potential')
    if mode not in ('physics', 'supervised', 'hybrid') or norm not in physics_objectives:
        raise ValueError('unknown training mode or norm')
    if validation_norm is not None and (mode == 'supervised' or validation_norm not in physics_objectives):
        raise ValueError('validation norm must be a physics objective in physics or hybrid mode')
    if objective not in ('mse', 'sobolev'):
        raise ValueError('unknown supervision objective')
    if architecture not in ('local', 'general_local', 'general_global'):
        raise ValueError('unknown PIGNN architecture')
    if type(correction_steps) is not int or correction_steps < 0:
        raise ValueError('invalid correction steps')
    if type(coarse_size) is not int or coarse_size < 0 or (coarse_size and correction_steps < 2):
        raise ValueError('invalid coarse size or insufficient fine steps')
    if balancing not in ('fixed', 'gradient') or (balancing == 'gradient' and mode != 'hybrid'):
        raise ValueError('gradient balancing is supported only for hybrid objectives')
    if input_normalization not in ('identity_balanced', 'node_pooled'):
        raise ValueError('input_normalization must be identity_balanced or node_pooled')
    if max_gradient_norm is not None and (not np.isfinite(max_gradient_norm) or max_gradient_norm <= 0):
        raise ValueError('invalid gradient clipping norm')
    if not training or not validation or {s.identity for s in training} & {s.identity for s in validation}:
        raise ValueError('nonempty disjoint physical train/validation identities required')
    feature_modes = {(s.geometry_features, s.operator_features, s.lift is not None) for s in training+validation}
    if len(feature_modes) != 1:
        raise ValueError('all samples must use the same physical feature modes')
    for samples in (training, validation):
        keys = [sample_checksum(s, include_target=mode != 'physics') for s in samples]
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate identical samples are unsupported')
    if any(type(v) is not int or v < minimum for v, minimum in ((epochs, 1), (seed, 0))):
        raise ValueError('invalid epochs/seed')
    if (not np.isfinite([physics_weight, data_weight, h1_weight, learning_rate]).all()
            or min(physics_weight, data_weight, h1_weight) < 0 or learning_rate <= 0
            or (mode != 'supervised' and physics_weight == 0)
            or (mode != 'physics' and data_weight == 0)):
        raise ValueError('invalid objective weights or learning rate')
    node_counts = {int(s.nodes.shape[1]) for s in training+validation}
    edge_counts = {int(s.edges.shape[1]) for s in training+validation}
    if len(node_counts) != 1 or len(edge_counts) != 1:
        raise ValueError('all samples must use the same node/edge feature schema')
    if architecture == 'local' and (node_counts != {9} or edge_counts != {8}):
        raise ValueError('the legacy local architecture supports only the original 9/8 feature schema')
    normalization = fit_input_normalization(training, input_normalization)
    normal_json = [a.tolist() for a in normalization]
    geometry_feature_mode, operator_feature_mode, boundary_lifting = next(iter(feature_modes))
    config = dict(mode=mode, norm=norm, objective=objective, architecture=architecture, physics_weight=physics_weight,
                  correction_steps=correction_steps, max_gradient_norm=max_gradient_norm,
                  coarse_size=coarse_size, balancing=balancing,
                  data_weight=data_weight, h1_weight=h1_weight, learning_rate=learning_rate,
                  input_normalization=input_normalization,
                  seed=seed, width=width, depth=depth, source_sha256=source_fingerprint(),
                  training_inputs={s.identity+':'+str(len(s.nodes))+':'+sample_checksum(
                      s, include_target=mode != 'physics')[:12]: sample_checksum(
                      s, include_target=mode != 'physics') for s in training},
                  validation_inputs={s.identity+':'+str(len(s.nodes))+':'+sample_checksum(
                      s, include_target=mode != 'physics')[:12]: sample_checksum(
                      s, include_target=mode != 'physics') for s in validation},
                  normalization_sha256=hashlib.sha256(json.dumps(normal_json).encode()).hexdigest(),
                  normalization=normal_json, node_feature_count=next(iter(node_counts)),
                  edge_feature_count=next(iter(edge_counts)), geometry_features=geometry_feature_mode,
                  operator_features=operator_feature_mode, precision='float64', device='cpu',
                  torch_version=str(torch.__version__))
    if boundary_lifting:
        config['boundary_lifting'] = True
    if validation_norm is not None:
        config['validation_norm'] = validation_norm
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('output directory must be empty; evidence is never overwritten')
    started = perf_counter()
    def components(model, samples, physics_objective):
        physics, data = [], []
        for sample in samples:
            prediction = predict(model, sample, normalization)
            if mode != 'supervised':
                physics.append(sample.operator.loss(prediction, physics_objective))
            if mode != 'physics':
                data.append(data_loss(prediction, sample, objective, h1_weight))
        zero = torch.zeros((), dtype=torch.float64)
        return (torch.stack(physics).mean() if physics else zero,
                torch.stack(data).mean() if data else zero)
    history, best, best_model, start = [], float('inf'), None, 0
    with cpu_runtime(1), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = make_pignn_model(width, depth, architecture, correction_steps, coarse_size,
                                 next(iter(node_counts)), next(iter(edge_counts)))
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, foreach=False)
        if resume is not None:
            state = torch.load(resume, weights_only=True, map_location='cpu')
            if state['schema_version'] != 1 or state['config'] != config:
                raise ValueError('PIGNN checkpoint provenance mismatch')
            model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
            history, best, best_model, start = state['history'], state['best_validation'], state['best_model'], state['epoch']
            if epochs <= start:
                raise ValueError('target epoch must exceed saved epoch')
        for epoch in range(start, epochs):
            model.train(); optimizer.zero_grad()
            physics, data = components(model, training, norm)
            total = physics_weight*physics+data_weight*data
            # Record component gradient magnitudes to expose hybrid imbalance.
            def gradient_vector(loss):
                if not loss.requires_grad:
                    return torch.zeros(sum(p.numel() for p in model.parameters()), dtype=torch.float64)
                grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                  for p, g in zip(model.parameters(), grads)])
            pg, dg = gradient_vector(physics), gradient_vector(data)
            pn, dn = pg.norm().item(), dg.norm().item()
            cosine = (pg @ dg).item()/(pn*dn) if pn*dn > 0 else None
            wp, wd = physics_weight, data_weight
            if balancing == 'gradient' and pn*dn > 0:
                geometric_mean = (physics_weight*pn*data_weight*dn)**.5
                wp *= float(np.clip(geometric_mean/(physics_weight*pn), .001, 1000.))
                wd *= float(np.clip(geometric_mean/(data_weight*dn), .001, 1000.))
                total = wp*physics+wd*data
            if not torch.isfinite(total) or not np.isfinite([pn, dn]).all():
                raise ValueError('nonfinite training objective/gradients')
            total.backward()
            gradient_norm = sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None)**.5
            if not np.isfinite(gradient_norm):
                raise ValueError('nonfinite combined gradients')
            if max_gradient_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_gradient_norm)
            optimizer.step()
            model.eval()
            with torch.no_grad():
                vp, vd = components(model, validation, validation_norm or norm)
                score = (physics_weight*vp+data_weight*vd).item()
            if not np.isfinite(score):
                raise ValueError('nonfinite validation objective')
            if score < best:
                best = score
                best_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history.append(dict(epoch=epoch+1, physics_loss=physics.item(), data_loss=data.item(),
                                training_loss=total.item(), validation_loss=score,
                                physics_gradient_norm=pn, data_gradient_norm=dn,
                                gradient_cosine=cosine, combined_gradient_norm=gradient_norm,
                                effective_physics_weight=wp, effective_data_weight=wd,
                                clipping_factor=min(1., max_gradient_norm/(gradient_norm+1e-30)) if max_gradient_norm else 1.,
                                nonfinite_event=False))
            state = dict(schema_version=1, artifact='scalar_pignn', config=config, epoch=epoch+1,
                         model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                         best_model=best_model, best_validation=best, history=history)
            torch.save(state, dest/'checkpoint.tmp')
            (dest/'checkpoint.tmp').replace(dest/'checkpoint.pt')
        model.load_state_dict(best_model)
        for name, samples in (('train', training), ('validation', validation)):
            for i, sample in enumerate(samples):
                with torch.no_grad():
                    field = predict(model, sample, normalization).numpy()
                np.savez_compressed(dest/f'{name}_{i}.npz', nodes=sample.mesh.nodes,
                                    triangles=sample.mesh.triangles, prediction=field,
                                    dirichlet_mask=sample.operator.prescribed.numpy(),
                                    dirichlet_values=sample.operator.values.numpy())
    return write_manifest(dest/'manifest.json', config | {'epochs': epochs},
                          {'history': history, 'best_validation': best, 'test_evaluated': False,
                           'acceptance': {'status': 'PENDING', 'reason': 'training is not qualification'}},
                          perf_counter()-started)


def make_pignn_model(width, depth, architecture, correction_steps=0, coarse_size=0,
                     node_features=9, edge_features=8):
    if architecture == 'local':
        if node_features != 9 or edge_features != 8:
            raise ValueError('the legacy local architecture requires 9 node and 8 edge features')
        model = GraphNetwork(width, depth)
    else:
        from physgraph.models.general_gnn import GeneralGraphNetwork
        if architecture not in ('general_local', 'general_global'):
            raise ValueError('unknown PIGNN architecture')
        model = GeneralGraphNetwork(width, depth, node_features=node_features,
                                    edge_features=edge_features,
                                    global_exchange=architecture == 'general_global')
    model.correction_steps = correction_steps
    model.coarse_size = coarse_size
    return model
