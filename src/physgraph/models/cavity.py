"""CPU coarse-conditioned single- and two-level graph reconstruction."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from physgraph.models.general_gnn import GeneralGraphNetwork


@dataclass(frozen=True)
class CavityGraph:
    points: torch.Tensor
    edges: torch.Tensor
    index: torch.Tensor
    fixed: torch.Tensor
    weights: torch.Tensor


def cavity_graph(space):
    triangles = space.cells[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3)
    pairs = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    index = np.unique(np.vstack((pairs, pairs[:, ::-1])), axis=0).T.copy()
    points = space.points
    dx = points[index[0]]-points[index[1]]
    fixed = np.zeros((len(points), 4), dtype=bool)
    fixed[:, :2] = space.boundary[:, None]
    fixed[:, 3] = np.isclose(points[:, 0], 0.) | np.isclose(points[:, 0], 1.)
    vertices = space.mesh.nodes[space.mesh.triangles]
    area = .5*np.linalg.det(vertices[:, 1:]-vertices[:, :1])
    weights = np.zeros(len(space.mesh.nodes))
    np.add.at(weights, space.mesh.triangles, area[:, None]/np.full((len(area), 3), 3.))
    return CavityGraph(torch.from_numpy(points), torch.from_numpy(np.column_stack((dx, np.linalg.norm(dx, axis=1)))),
                       torch.from_numpy(index), torch.from_numpy(fixed), torch.from_numpy(weights))


class CavityReconstruction(nn.Module):
    def __init__(self, width, depth, *, two_level, field_scale, correction_scale):
        super().__init__()
        self.register_buffer('field_scale', torch.as_tensor(field_scale, dtype=torch.float64))
        self.register_buffer('correction_scale', torch.as_tensor(correction_scale, dtype=torch.float64))
        self.coarse = GeneralGraphNetwork(width, max(1, depth-1), outputs=4, node_features=12,
                                          edge_features=3) if two_level else None
        self.fine = GeneralGraphNetwork(width, depth, outputs=4, node_features=12+4*int(two_level),
                                        edge_features=3)

    def features(self, graph, fields, parameters):
        return torch.cat((graph.points, fields/self.field_scale, parameters.expand(len(fields), -1),
                          graph.fixed[:, (0, 2, 3)].double()), dim=1)

    def forward(self, coarse_graph, fine_graph, mapping, coarse, baseline, parameters):
        inputs = self.features(fine_graph, baseline, parameters)
        if self.coarse is not None:
            features = self.features(coarse_graph, coarse, parameters)
            hidden = self.coarse(features, coarse_graph.edges, coarse_graph.index,
                                 torch.zeros_like(coarse_graph.fixed), torch.zeros_like(coarse))
            inputs = torch.cat((inputs, torch.sparse.mm(mapping, hidden)), dim=1)
        residual = self.fine(inputs, fine_graph.edges, fine_graph.index, fine_graph.fixed,
                             torch.zeros_like(baseline))
        answer = baseline+residual*self.correction_scale
        w = fine_graph.weights
        gauge = torch.dot(w, answer[:len(w), 2])/w.sum()
        return torch.cat((answer[:, :2], answer[:, 2:3]-gauge, answer[:, 3:]), dim=1)
