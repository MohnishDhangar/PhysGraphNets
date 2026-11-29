"""Optional CPU Torch, native P2 velocity and P1 pressure graph surrogate."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from torch import nn

from physgraph.datasets.flow_pignn import DATUMS, FlowState


@dataclass(frozen=True)
class FlowScales:
    velocity: tuple = (1., 1.)
    pressure: float = 1.


class FlowGraphBatch:
    """A single graph; adjacency depends on connectivity and geometry only."""

    def __init__(self, mesh, scales=FlowScales(), pressure_datum="zero_outlet"):
        if (pressure_datum not in DATUMS or len(scales.velocity) != 2
                or not all(np.isfinite(x) and x > 0 for x in (*scales.velocity, scales.pressure))):
            raise ValueError("invalid graph normalization or pressure convention")
        self.mesh, self.scales, self.pressure_datum = mesh, scales, pressure_datum
        cells = mesh.space.cells
        edges = np.unique(np.sort(cells[:, list(combinations(range(6), 2))].reshape(-1, 2), axis=1), axis=0)
        i, j = np.vstack((edges, edges[:, ::-1])).T
        xyz = mesh.space.points
        dx = (xyz[i] - xyz[j])/mesh.length
        self.src, self.dst = torch.tensor(i), torch.tensor(j)
        self.edge = torch.tensor(np.column_stack((dx, np.linalg.norm(dx, axis=1))), dtype=torch.float64)
        self.count = torch.bincount(self.dst, minlength=mesh.nu).to(torch.float64)[:, None]
        self.fixed = torch.tensor(mesh.fixed)
        self.outlet = torch.tensor(mesh.outlet)
        self.area = torch.tensor(mesh.vertex_area)
        self.uscale = torch.tensor(scales.velocity, dtype=torch.float64)*mesh.speed
        self.pscale = scales.pressure*mesh.speed**2
        self.is_p1 = torch.arange(mesh.nu) < mesh.np
        self.geometry = torch.tensor(np.column_stack((np.sqrt(mesh.node_area)/mesh.length,
                                                      mesh.tag_mask, self.is_p1)), dtype=torch.float64)

    def tensors(self, state, *, diagnostic_cross_datum=False):
        self.mesh.validate(state)
        if (state.pressure is not None and state.pressure_datum != self.pressure_datum
                and not diagnostic_cross_datum):
            raise ValueError("input pressure convention differs from the graph's trained convention")
        return torch.tensor(state.velocity, dtype=torch.float64), (
            None if state.pressure is None else torch.tensor(state.pressure, dtype=torch.float64))

    def state(self, time, velocity, pressure):
        datum = self.pressure_datum
        return FlowState(time, velocity.detach().numpy(), pressure.detach().numpy(), datum)

    def features(self, velocity, pressure, trace, dt):
        availability = self.is_p1 & (pressure is not None)
        p = velocity.new_zeros(self.mesh.nu)
        if pressure is not None:
            p = torch.cat((pressure/self.pscale, p[self.mesh.np:]))
        mesh = self.mesh
        controls = velocity.new_tensor([dt*mesh.speed/mesh.length, mesh.viscosity/(mesh.speed*mesh.length),
                                        *(self.pressure_datum == datum for datum in DATUMS)])
        inlet_amplitude = trace.norm(dim=1).max().expand(mesh.nu, 1)/mesh.speed
        return torch.cat((self.geometry, velocity/self.uscale, p[:, None], availability[:, None],
                          trace/mesh.speed, inlet_amplitude, controls.expand(mesh.nu, -1)), dim=1)

    def absolute_pressure(self, pressure):
        if self.pressure_datum == "zero_outlet":
            return pressure.masked_fill(self.outlet, 0.)
        if self.pressure_datum == "mean_zero":
            return pressure - (self.area @ pressure)/self.area.sum()
        return pressure


def _mlp(inputs, width, outputs, normalize=False):
    layers = [nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs)]
    if normalize:
        layers.append(nn.LayerNorm(outputs))
    return nn.Sequential(*layers)


class MeshGraphFlowNet(nn.Module):
    """Velocity derivative in units of U²/L and an absolute P1 pressure head."""

    def __init__(self, width=24, depth=3):
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be positive")
        self.node = _mlp(19, width, width, True)
        self.edge = _mlp(3, width, width, True)
        self.messages = nn.ModuleList(_mlp(3*width, width, width, True) for _ in range(depth))
        self.nodes = nn.ModuleList(_mlp(2*width, width, width, True) for _ in range(depth))
        self.velocity = _mlp(width, width, 2)
        self.pressure = _mlp(width, width, 1)
        self.double()

    def forward(self, graph, velocity, pressure, time, dt):
        if not np.isfinite([time, dt]).all() or dt < 0 or time < dt:
            raise ValueError("invalid step or endpoint time")
        trace = torch.as_tensor(graph.mesh.trace(time), dtype=velocity.dtype)
        if dt == 0:
            return torch.where(graph.fixed[:, None], trace, velocity), pressure
        node = self.node(graph.features(velocity, pressure, trace, dt))
        edge = self.edge(graph.edge)
        for messages, nodes in zip(self.messages, self.nodes, strict=True):
            edge = edge + messages(torch.cat((edge, node[graph.src], node[graph.dst]), dim=1))
            aggregate = torch.zeros_like(node).index_add(0, graph.dst, edge)/graph.count
            node = node + nodes(torch.cat((node, aggregate), dim=1))
        u = velocity + dt*(graph.mesh.speed/graph.mesh.length)*graph.uscale*self.velocity(node)
        u = torch.where(graph.fixed[:, None], trace, u)
        p = graph.absolute_pressure(self.pscale_output(graph, node))
        if not torch.isfinite(u).all() or not torch.isfinite(p).all():
            raise FloatingPointError("nonfinite graph prediction")
        return u, p

    def pscale_output(self, graph, node):
        return self.pressure(node[:graph.mesh.np]).squeeze(-1)*graph.pscale
