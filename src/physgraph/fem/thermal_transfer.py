"""Geometric P1/P2 point sampling and nested P1 transfer."""
import numpy as np
from scipy.spatial import cKDTree

from physgraph.fem.geometry import element_geometry
from physgraph.fem.stokes import p2_basis


class TriangleSampler:
    def __init__(self, nodes, cells):
        self.vertices = nodes[cells]
        centers = self.vertices.mean(axis=1)
        self.radius = float(np.linalg.norm(self.vertices-centers[:, None], axis=2).max())
        self.tree = cKDTree(centers)
        self.gradients = np.stack([element_geometry(vertices)[1] for vertices in self.vertices])

    def barycentric(self, points, owners):
        delta = points-self.vertices[owners, 0]
        return np.einsum('...id,...d->...i', self.gradients[owners], delta)+[1., 0., 0.]

    def locate(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('probes must be finite (N,2) coordinates')
        candidates = self.tree.query_ball_point(points, self.radius*(1+1e-12), return_sorted=True)
        owners = np.empty(len(points), dtype=int)
        bary = np.empty((len(points), 3))
        for i, cells in enumerate(candidates):
            weights = self.barycentric(points[i], cells)
            inside = np.flatnonzero(np.min(weights, axis=1) >= -1e-12)
            if not len(inside):
                raise ValueError(f'point is outside the triangular mesh: {points[i]}')
            selected = inside[0]
            owners[i], bary[i] = cells[selected], weights[selected]
        return owners, bary


def p1_transfer(coarse, fine, values):
    """Interpolate a P1 field in the original fine-node order."""
    values = np.asarray(values)
    if values.shape != (len(coarse.nodes),) or not np.isfinite(values).all():
        raise ValueError('P1 transfer requires one finite value per source node')
    owners, bary = TriangleSampler(coarse.nodes, coarse.triangles).locate(fine.nodes)
    return np.sum(values[coarse.triangles[owners]]*bary, axis=1)


def sample_fields(nodes, cells, field_cells, values, points, degree):
    owners, bary = TriangleSampler(nodes, cells).locate(points)
    if degree not in (1, 2):
        raise ValueError('field degree must be P1 or P2')
    phi = bary if degree == 1 else p2_basis(bary, np.zeros((3, 2)))[0]
    return np.einsum('qi,qi...->q...', phi, values[field_cells[owners]])
