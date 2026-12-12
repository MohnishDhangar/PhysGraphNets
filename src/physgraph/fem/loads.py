"""Reusable element-volume quadrature for a fixed P1 mesh."""
from dataclasses import dataclass

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.fem.quadrature import triangle_rule
from physgraph.physics.base import ScalarFunction, sample_scalar


@dataclass(frozen=True)
class P1VolumeLoad:
    triangles: np.ndarray
    node_count: int
    points: np.ndarray
    test_weights: np.ndarray
    areas: np.ndarray

    def element_loads(self, forcing: ScalarFunction) -> np.ndarray:
        values = sample_scalar(forcing,self.points,'forcing').reshape(len(self.triangles),-1)
        return self.areas[:,None]*(values @ self.test_weights)

    def nodal_load(self, forcing: ScalarFunction) -> np.ndarray:
        return np.bincount(self.triangles.ravel(),weights=self.element_loads(forcing).ravel(),
                           minlength=self.node_count)


def prepare_volume_load(mesh: Mesh2D, quadrature_order: int = 4) -> P1VolumeLoad:
    """Cache volume integration data and retain the mesh's element ordering."""
    bary,weights = triangle_rule(quadrature_order)
    vertices = mesh.nodes[mesh.triangles]
    x,y = (vertices[:,j]-vertices[:,0] for j in (1,2))
    areas = .5*(x[:,0]*y[:,1]-x[:,1]*y[:,0])
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError('volume load requires positive CCW triangles')
    points = (bary @ vertices).reshape(-1,2)
    return P1VolumeLoad(mesh.triangles.copy(),len(mesh.nodes),points,weights[:,None]*bary,areas)
