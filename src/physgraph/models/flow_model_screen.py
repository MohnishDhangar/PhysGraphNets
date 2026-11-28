"""Small native graph models for comparing flow acceleration strategies."""
import numpy as np
import torch
from torch import nn


class FlowGraph:
    """Prepared P2 graph, with the pressure state restricted to its P1 basis."""

    def __init__(self, space, case):
        self.space, self.case = space, case
        mesh = space.mesh
        cells = space.cells
        i, j = np.triu_indices(6, 1)
        edges = np.unique(np.sort(np.stack((cells[:, i], cells[:, j]), axis=-1).reshape(-1, 2), axis=1), axis=0)
        self.src, self.dst = torch.as_tensor(np.concatenate((edges, edges[:, ::-1])).T, dtype=torch.long)
        self.degree = torch.bincount(self.dst, minlength=len(space.points)).clamp_min(1)[:, None]
        pos = torch.from_numpy(space.points.copy())/case.height
        self.relative = pos[self.src]-pos[self.dst]
        self.relative = torch.cat((self.relative, self.relative.norm(dim=1, keepdim=True)), dim=1)
        self.np = len(mesh.nodes)
        corners = np.empty((len(space.points)-self.np, 2), dtype=int)
        for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0)), 3):
            corners[cells[:, k]-self.np] = cells[:, [a, b]]
        self.midpoint_vertices = torch.as_tensor(corners, dtype=torch.long)
        edge_dofs = {tuple(sorted(e)): self.np+k for k, e in enumerate(corners)}
        tags = ('left', 'right', 'bottom', 'top', 'cylinder')
        masks = np.zeros((len(space.points), len(tags)))
        for (a, b), tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags):
            masks[[a, b, edge_dofs[tuple(sorted((a, b)))]], tags.index(tag)] = 1.
        self.fixed = np.flatnonzero(masks[:, [0, 2, 3, 4]].any(axis=1))
        self.inlet = np.flatnonzero(masks[:, 0])
        self.outlet_pressure = np.flatnonzero(masks[:self.np, 1])
        self.speed = torch.tensor([case.peak_speed, case.peak_speed, case.peak_speed**2], dtype=torch.float64)
        self.features = torch.column_stack((pos, torch.from_numpy(masks),
                              torch.full((len(pos),), case.viscosity/(case.height*case.peak_speed))))

    def join(self, velocity, pressure):
        return torch.column_stack((torch.as_tensor(velocity), self.lift_pressure(torch.as_tensor(pressure))))

    def lift_pressure(self, pressure):
        return torch.cat((pressure, pressure[self.midpoint_vertices].mean(dim=1)))

    def impose(self, state, time):
        """Apply exact time-dependent traces and keep pressure in native P1."""
        velocity = state[:, :2].clone()
        velocity[self.fixed] = 0.
        velocity[self.inlet] = torch.from_numpy(self.case.inlet(self.space.points[self.inlet], time))
        return torch.column_stack((velocity, self.lift_pressure(state[:self.np, 2])))

    def average(self, messages):
        acc = messages.new_zeros((len(self.space.points), messages.shape[1]))
        acc.index_add_(0, self.dst, messages)
        return acc/self.degree


def _mlp(inp, width, out):
    return nn.Sequential(nn.Linear(inp, width), nn.SiLU(), nn.Linear(width, out))


class ScreenGraphNetwork(nn.Module):
    """Encode edge messages once, with an optional graph Laplacian and RK2."""

    def __init__(self, width, scheme):
        super().__init__()
        self.scheme = scheme
        self.encode = _mlp(12, width, width)
        self.message = _mlp(2*width+3, width, width)
        self.decode = _mlp(2*width, width, 3)
        self.register_buffer('scale', torch.ones(3, dtype=torch.float64))
        self.double()

    def increment(self, graph, field, time):
        inputs = torch.column_stack((graph.features, field/graph.speed,
                                     field.new_full((len(field),), time/graph.case.duration)))
        hidden = self.encode(inputs)
        messages = self.message(torch.cat((hidden[graph.src], hidden[graph.dst], graph.relative), dim=1))
        if self.scheme == 'laplace_rk2':
            messages = messages+hidden[graph.src]-hidden[graph.dst]
        correction = self.decode(torch.cat((hidden, graph.average(messages)), dim=1))
        return correction*self.scale*graph.speed

    def forward(self, graph, state, time, dt):
        if self.scheme == 'laplace_rk2':
            midpoint = graph.impose(state+.5*self.increment(graph, state, time-dt), time-.5*dt)
            return graph.impose(state+self.increment(graph, midpoint, time-.5*dt), time)
        return graph.impose(state+self.increment(graph, state, time), time)
