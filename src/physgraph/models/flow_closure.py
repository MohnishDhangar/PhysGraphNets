"""Antisymmetric graph flux closure for the coarse FE momentum load."""
import numpy as np
import torch
from torch import nn


class MomentumGraph:
    def __init__(self, space):
        cells = space.cells
        i, j = np.triu_indices(cells.shape[1], k=1)
        edges = np.unique(np.sort(np.stack([cells[:, i], cells[:, j]], axis=-1).reshape(-1, 2), axis=1), axis=0)
        self.left, self.right = torch.as_tensor(edges.T, dtype=torch.long)
        self.points = torch.as_tensor(space.points, dtype=torch.float64)
        length = np.linalg.norm(space.points[edges[:, 1]]-space.points[edges[:, 0]], axis=1)
        self.spacing = float(np.median(length))
        self.offset = (self.points[self.right]-self.points[self.left])/self.spacing
        self.left_wall = torch.as_tensor(space.boundary[edges[:, 0], None], dtype=torch.float64)
        self.right_wall = torch.as_tensor(space.boundary[edges[:, 1], None], dtype=torch.float64)

    def features(self, states, peak_speed, viscosity, time_fraction):
        values = torch.as_tensor(states, dtype=torch.float64)/peak_speed
        left, right = values[self.left], values[self.right]
        context = torch.as_tensor(
            [peak_speed*self.spacing/viscosity, time_fraction], dtype=torch.float64).expand(len(left), -1)
        forward = torch.cat((left, right, self.offset, self.left_wall, self.right_wall, context), dim=1)
        reverse = torch.cat((right, left, -self.offset, self.right_wall, self.left_wall, context), dim=1)
        return forward, reverse


class MomentumClosure(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.register_buffer('feature_scale', torch.ones(10, dtype=torch.float64))
        self.register_buffer('load_scale', torch.ones((), dtype=torch.float64))
        self.edge_model = nn.Sequential(nn.Linear(10, width), nn.SiLU(), nn.Linear(width, width),
                                        nn.SiLU(), nn.Linear(width, 2)).double()

    def forward(self, graph, features):
        forward, reverse = features
        raw = self.edge_model(torch.cat((forward, reverse), dim=0)/self.feature_scale)
        direct, opposite = raw.chunk(2, dim=0)
        flux = .5*(direct-opposite)
        load = flux.new_zeros((len(graph.points), 2))
        load.index_add_(0, graph.left, flux)
        load.index_add_(0, graph.right, -flux)
        return load
