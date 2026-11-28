"""Bounded supervised and weak-divergence training on native FE trajectories."""
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch

from physgraph.datasets.flow_pignn import identity, split_manifest
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.flow_transfer import field_mass
from physgraph.models.flow_pignn import FlowGraphBatch, FlowScales, MeshGraphFlowNet


@dataclass(frozen=True)
class TrainingConfig:
    width: int = 24
    depth: int = 3
    seed: int = 12
    epochs: int = 2
    unroll_steps: int = 2
    learning_rate: float = .002
    divergence_weight: float = 0.


def fit_scales(training):
    velocities, pressures = [], []
    for trajectory in training:
        mesh = trajectory.mesh
        for frame in trajectory.frames:
            velocities.append(frame.velocity/mesh.speed)
            if frame.pressure is not None:
                pressures.append(frame.pressure/mesh.speed**2)
    velocity = np.sqrt(np.mean(np.concatenate(velocities)**2, axis=0))
    pressure = np.sqrt(np.mean(np.concatenate(pressures)**2))
    return FlowScales(tuple(float(x) for x in np.maximum(velocity, .001)), float(max(pressure, .001)))


def _sparse(matrix):
    coo = matrix.tocoo()
    return torch.sparse_coo_tensor(np.vstack((coo.row, coo.col)), coo.data, coo.shape,
                                   dtype=torch.float64).coalesce()


class FlowLoss:
    def __init__(self, graph, physics):
        mesh = graph.mesh
        self.mass_u = _sparse(field_mass(mesh.space, 2))
        self.mass_p = _sparse(field_mass(mesh.space, 1))
        self.uscale = mesh.speed
        self.area = mesh.quality["area"]
        self.length = mesh.length
        self.div = self.weights = None
        if physics:
            operators = FlowOperators(mesh.space, mesh.viscosity, quadrature_order=4, viscous_form="laplacian")
            self.div = _sparse(operators.divergence)
            self.weights = torch.tensor(operators.pressure_integrals)

    def divergence(self, velocity):
        residual = (self.div @ velocity.T.reshape(-1, 1)).ravel()
        return torch.sum(residual.square()/self.weights)*(self.length/self.uscale)**2/self.area

    def __call__(self, u, p, target_u, target_p):
        du, dp = (u-target_u)/self.uscale, (p-target_p)[:, None]/self.uscale**2
        return torch.stack(((du*(self.mass_u @ du)).sum()/self.area,
                            (dp*(self.mass_p @ dp)).sum()/self.area,
                            self.divergence(u) if self.div is not None else u.new_zeros(())))


def train_flow(train, validation, config, *, split, deadline=None):
    verified = split_manifest(train, validation)
    if any(split["groups"][name] != verified["groups"][name] for name in ("train", "validation")):
        raise ValueError("training inputs disagree with pinned split")
    if (min(config.epochs, config.unroll_steps) < 1 or not np.isfinite(
            [config.learning_rate, config.divergence_weight]).all()
            or config.learning_rate <= 0 or config.divergence_weight < 0):
        raise ValueError("invalid training budget or weights")
    if any(len(t.frames) <= config.unroll_steps for t in train + validation):
        raise ValueError("unroll exceeds contiguous training or validation windows")
    scales = fit_scales(train)

    def prepare(trajectories):
        prepared = []
        for t in trajectories:
            graph = FlowGraphBatch(t.mesh, scales, t.frames[0].pressure_datum)
            prepared.append((graph, FlowLoss(graph, config.divergence_weight > 0),
                             [graph.tensors(frame) for frame in t.frames], [s.time for s in t.frames]))
        return prepared

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = MeshGraphFlowNet(config.width, config.depth)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        training, checking = prepare(train), prepare(validation)
        weights = torch.tensor([1., 1., config.divergence_weight], dtype=torch.float64)

        def epoch(dataset, update):
            rows = []
            for graph, loss, targets, times in dataset:
                horizon = config.unroll_steps
                for i in range(len(times)-horizon):
                    if deadline is not None and perf_counter() >= deadline:
                        raise TimeoutError("bounded training deadline reached")
                    u, p = targets[i]
                    terms = []
                    for j in range(i+1, i+horizon+1):
                        u, p = model(graph, u, p, times[j], times[j]-times[j-1])
                        terms.append(loss(u, p, *targets[j]))
                    components = torch.stack(terms).mean(0)
                    objective = weights @ components
                    if not torch.isfinite(objective):
                        raise FloatingPointError("nonfinite training objective")
                    if update:
                        optimizer.zero_grad()
                        objective.backward()
                        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise FloatingPointError("missing or nonfinite gradients")
                        optimizer.step()
                    rows.append(components.detach().tolist())
            return np.mean(rows, axis=0).tolist()

        best, best_metric, history = None, float("inf"), []
        for index in range(config.epochs):
            fitted = epoch(training, True)
            with torch.no_grad():
                held = epoch(checking, False)
            metric = held[0]+held[1]
            history.append(dict(epoch=index+1, training=fitted, validation=held, metric=metric))
            if metric < best_metric:
                best_metric = metric
                from copy import deepcopy
                best = dict(model=deepcopy(model.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
                            rng=torch.get_rng_state(), best_epoch=index+1)
    return dict(**best, schema=1, training_config=asdict(config), torch_version=str(torch.__version__),
                optimizer_name="Adam", scales=asdict(scales), scale_sha256=identity(asdict(scales)),
                split_sha256=split["sha256"], geometry_sha256=sorted({t.mesh.mesh_id for t in train}),
                parameters=sum(p.numel() for p in model.parameters()), best_validation=best_metric, history=history)
