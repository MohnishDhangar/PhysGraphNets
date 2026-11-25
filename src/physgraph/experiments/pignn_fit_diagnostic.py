"""Bounded, label-aware diagnostic fitting on development cases."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch

from physgraph.datasets.pignn import build_instance
from physgraph.evaluation.pignn import evaluate_prediction
from physgraph.evaluation.pignn_analysis import relative_quadratic
from physgraph.fem.elliptic import solve
from physgraph.fem.geometry import element_geometry
from physgraph.training.gnn import source_fingerprint
from physgraph.training.pignn import (data_loss, fit_input_normalization, make_pignn_model,
                                        predict, prepare_sample, sample_checksum)


@dataclass(frozen=True)
class Example:
    row: dict
    resolution: int
    sample: object
    case: object
    fem: object
    areas: np.ndarray
    gradients: np.ndarray

    @property
    def metadata(self):
        return {**self.row, 'resolution': self.resolution, 'nodes': len(self.sample.mesh.nodes),
                'triangles': len(self.sample.mesh.triangles), 'free_dofs': len(self.sample.operator.free)}

    def errors(self, values):
        mass = self.fem.assembly.mass
        reference = self.fem.values
        triangles = self.sample.mesh.triangles
        delta = values-reference
        e_grad = np.einsum('ei,eid->ed', delta[triangles], self.gradients)
        ref_grad = np.einsum('ei,eid->ed', reference[triangles], self.gradients)
        h1 = np.sqrt((self.areas*(e_grad**2).sum(1)).sum()/max((self.areas*(ref_grad**2).sum(1)).sum(), 1e-24))
        return relative_quadratic(values, reference, mass), float(h1)


def prepare(row, resolution, labels=False, features=True, *, boundary_lifting=False):
    identity, mesh, case = build_instance(row['specification'], resolution)
    if identity != row['identity']:
        raise ValueError('prepared identity disagrees with the frozen development pool')
    fem = solve(mesh, case.problem)
    sample = prepare_sample(identity, mesh, case.problem, target=fem.values if labels else None,
                            energy_limit=0, geometry_features=features, boundary_lifting=boundary_lifting)
    areas, gradients = zip(*(element_geometry(mesh.nodes[triangle]) for triangle in mesh.triangles))
    return Example(row, resolution, sample, case, fem, np.array(areas), np.array(gradients))


def _parameters(model):
    return tuple(model.parameters())


def _fit_score(model, example, normalization):
    prediction = predict(model, example.sample, normalization)
    return prediction, example.sample.operator.loss(prediction, 'mass')


def _selection(model, examples, normalization):
    with torch.no_grad():
        return float(np.mean([_fit_score(model, example, normalization)[1].item() for example in examples]))


def _probe(model, examples, normalization):
    rows = []
    with torch.no_grad():
        for example in examples:
            field, score = _fit_score(model, example, normalization)
            l2, h1 = example.errors(field.numpy())
            rows.append(example.metadata | {'relative_fem_l2': l2, 'relative_fem_h1': h1,
                                            'selection_score': score.item()})
    return rows


def _case_gradients(model, train, normalization, objective):
    records, gradients = [], []
    for example in train:
        field = predict(model, example.sample, normalization)
        operator = example.sample.operator
        loss = operator.loss(field, objective)
        vector = torch.cat([g.ravel() for g in torch.autograd.grad(loss, _parameters(model))])
        gradients.append(vector)
        records.append(example.metadata | {'signed_training_loss': loss.item(), 'gradient_norm': vector.norm().item()})
    average = torch.stack(gradients).mean(0)
    for row, vector in zip(records, gradients):
        row['cosine_to_joint'] = (float(vector @ average / (vector.norm()*average.norm()))
                                  if vector.norm() > 0 and average.norm() > 0 else None)
    return records


def fixed_case_weights(initial):
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1 or len(initial) == 0 or not np.isfinite(initial).all() or np.any(initial < 0):
        raise ValueError('initial residuals must be finite and nonnegative')
    scale = np.clip(np.median(initial)/np.maximum(initial, 1e-12), .1, 10.)
    return scale/scale.mean()


def _fixed_square(shape, width, depth):
    from physgraph.models.global_gnn import GlobalGraphNetwork

    class FixedSquare(GlobalGraphNetwork):
        def forward(self, nodes, edges, edge_index, prescribed, values, graph_index=None):
            graph_index = torch.zeros(len(nodes), dtype=torch.long)
            return super().forward(nodes, edges, edge_index, prescribed, values, graph_index)

    features = (shape.nodes[0], shape.edges[0])
    identity = tuple(tensor for values in features for tensor in (torch.zeros_like(values), torch.ones_like(values)))
    return FixedSquare(width, depth), identity


def fit(training, development, setting, dest=None, *, resume=None):
    """One full-batch Adam update per epoch with graph-wise gradient accumulation."""
    if {item.sample.identity for item in training} & {item.sample.identity for item in development}:
        raise ValueError('development fit has overlapping physical identities')
    classify = setting.get('class', 'L0')
    physics_objective = setting.get('objective', 'potential')
    if any(example.sample.target is not None for example in training+development) != (classify in ('L1', 'L2')):
        raise ValueError('case targets do not match the declared label class')
    if any(example.sample.target is not None for example in development):
        raise ValueError('development examples may only be scored independently of labels')
    seed = setting['seed']
    torch.manual_seed(seed)
    normalization = fit_input_normalization([e.sample for e in training], 'identity_balanced')
    shape = training[0].sample
    width, depth = setting.get('width', 16), setting.get('depth', 2)
    architecture = setting.get('architecture', 'general_global')
    if architecture == 'global_square':
        model, normalization = _fixed_square(shape, width, depth)
    else:
        model = make_pignn_model(width, depth, architecture, node_features=shape.nodes.shape[1],
                                 edge_features=shape.edges.shape[1])
    optimizer = torch.optim.Adam(_parameters(model), lr=.003, foreach=False)
    if setting.get('schedule') == 'cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, setting['epochs'], eta_min=.0003)
    else:
        sched = None
    scale = np.ones(len(training))
    if setting.get('initial_balance'):
        with torch.no_grad():
            initial = np.array([_fit_score(model, e, normalization)[1].item() for e in training])
        scale = fixed_case_weights(initial)
    snapshots, history = [], []
    start = perf_counter()
    best, best_epoch, best_state = float('inf'), 0, None
    checkpoints = set(setting.get('checkpoints', ()))
    probe = setting.get('probe', True)
    signature = None
    if dest is not None or resume is not None:
        signature = dict(source=source_fingerprint(), settings={k:v for k,v in setting.items() if k != 'seconds'},
                         train=[sample_checksum(e.sample, include_target=classify!='L0') for e in training],
                         dev=[sample_checksum(e.sample) for e in development])
    first_epoch = 1
    if resume is not None:
        previous = torch.load(resume, weights_only=True, map_location='cpu')
        if previous['signature'] != signature or previous['epoch'] >= setting['epochs']:
            raise ValueError('incompatible or already-complete diagnostic checkpoint')
        model.load_state_dict(previous['last_model'])
        optimizer.load_state_dict(previous['optimizer'])
        if sched is not None:
            sched.load_state_dict(previous['scheduler'])
        torch.set_rng_state(previous['rng'])
        best_state, best_epoch, best = previous['model'], previous['best_epoch'], previous['best_score']
        history, snapshots = previous['history'], previous['snapshots']
        first_epoch = previous['epoch']+1
    for epoch in range(first_epoch, setting['epochs']+1):
        model.train()
        optimizer.zero_grad()
        total = 0.
        for weight, example in zip(scale, training):
            field = predict(model, example.sample, normalization)
            physics = example.sample.operator.loss(field, physics_objective)
            if classify == 'L2':
                loss = data_loss(field, example.sample, 'sobolev')
            elif classify == 'L1':
                loss = physics + .001*data_loss(field, example.sample, 'sobolev')
            else:
                loss = physics
            scaled = float(weight)*loss/len(training)
            scaled.backward()
            total += scaled.item()
        if not np.isfinite(total):
            raise FloatingPointError('nonfinite fit loss')
        optimizer.step()
        if sched is not None:
            sched.step()
        model.eval()
        budget_end = perf_counter()-start >= setting.get('seconds', float('inf'))
        # Match selection cadence across variants, including longer schedules.
        if epoch == 1 or epoch % setting.get('score_every', 10) == 0 or epoch in checkpoints or epoch == setting['epochs']:
            score = _selection(model, development, normalization)
            if not np.isfinite(score):
                raise FloatingPointError('nonfinite checkpoint score')
            history.append({'epoch': epoch, 'train_loss': total, 'selection_score': score,
                            'elapsed_seconds': perf_counter()-start})
            if score < best:
                best, best_epoch = score, epoch
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            if probe and (epoch in checkpoints or epoch == setting['epochs'] or budget_end):
                snapshots.append({'epoch': epoch, 'score': score, 'rows': _probe(model, development, normalization),
                                  'train_rows': _probe(model, training, normalization)})
        if budget_end:
            break
    fit_duration = perf_counter()-start
    if not probe:
        return {'epochs': epoch, 'fit_seconds': fit_duration}
    last_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)

    checksum = None
    if dest is not None:
        path = Path(dest)
        path.mkdir(parents=True)
        checkpoint = path/'checkpoint.pt'
        torch.save({'model': best_state, 'last_model': last_state,
                    'optimizer': optimizer.state_dict(), 'normalization': normalization, 'epoch': epoch,
                    'best_epoch': best_epoch, 'best_score': best, 'training': setting,
                    'scheduler': None if sched is None else sched.state_dict(), 'history': history,
                    'snapshots': snapshots, 'signature': signature, 'rng': torch.get_rng_state()}, checkpoint)
        checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    rows = []
    for split, examples in (('train', training), ('dev', development)):
        for example in examples:
            with torch.no_grad():
                field, score = _fit_score(model, example, normalization)
            metrics, _ = evaluate_prediction(example.sample, example.case, field.numpy(), reference=example.fem)
            error = field.numpy()-example.fem.values
            energy = float(error @ (example.fem.assembly.stiffness @ error))
            rows.append(example.metadata | metrics | {'split': split, 'selection_score': score.item(),
                        'energy_error': float(np.sqrt(max(energy, 0.)))})
    l2s = [np.mean([r['relative_fem_l2'] for r in trial['rows']]) for trial in snapshots]
    h1s = [np.mean([r['relative_fem_h1'] for r in trial['rows']]) for trial in snapshots]
    scores = [trial['score'] for trial in snapshots]

    def correlation(values):
        if len(scores) < 2 or np.ptp(scores) == 0 or np.ptp(values) == 0:
            return None
        return float(spearmanr(scores, values).statistic)

    return {'epochs': epoch, 'best_epoch': best_epoch, 'best_score': best,
            'fit_seconds': fit_duration, 'checkpoint_sha256': checksum,
            'parameter_count': sum(p.numel() for p in model.parameters()), 'history': history,
            'snapshots': snapshots, 'score_spearman_l2': correlation(l2s), 'score_spearman_h1': correlation(h1s),
            'case_gradients': _case_gradients(model, training, normalization, physics_objective) if classify == 'L0' else [],
            'rows': rows, 'class': classify, 'seed': seed,
            'status': 'BUDGET_EXHAUSTED' if epoch < setting['epochs'] else 'COMPLETED'}
