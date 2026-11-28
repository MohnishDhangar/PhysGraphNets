"""Coarse P1 pressure features for fine P1 reconstruction."""
import numpy as np

from physgraph.fem.geometry import element_geometry
from physgraph.fem.thermal_transfer import TriangleSampler


class PressurePatch:
    """Sample an area-averaged gradient patch without solving a fine system."""

    def __init__(self, mesh, points):
        self.cells = mesh.triangles
        vertices = mesh.nodes[self.cells]
        geometry = [element_geometry(cell) for cell in vertices]
        areas, gradients = zip(*geometry)
        self.areas = np.array(areas)
        self.gradients = np.array(gradients)
        a, b = (0, 1, 2), (1, 2, 0)
        self.edges = vertices[:, b]-vertices[:, a]
        self.spacing = float(np.linalg.norm(self.edges, axis=-1).max())
        self.node_area = np.zeros(len(mesh.nodes))
        np.add.at(self.node_area, self.cells, self.areas[:, None])
        self.owners, self.bary = TriangleSampler(mesh.nodes, self.cells).locate(points)

    def sample(self, pressure):
        """Return the P2 edge enrichment and the recovered gradient mismatch."""
        element = np.einsum('ci,cid->cd', pressure[self.cells], self.gradients)
        recovered = np.zeros((len(self.node_area), 2))
        np.add.at(recovered, self.cells, (element*self.areas[:, None])[:, None, :])
        recovered /= self.node_area[:, None]
        local = recovered[self.cells[self.owners]]
        a, b = (0, 1, 2), (1, 2, 0)
        midpoint = np.einsum('qed,qed->qe', local[:, a]-local[:, b], self.edges[self.owners])/8
        enrichment = np.sum(4*self.bary[:, a]*self.bary[:, b]*midpoint, axis=1)
        mismatch = np.einsum('qi,qid->qd', self.bary, local)-element[self.owners]
        return np.column_stack((enrichment/self.spacing**2, mismatch/self.spacing))
