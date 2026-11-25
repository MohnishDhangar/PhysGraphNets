"""FEM-metric discrepancies for heat fields on shared physical domains."""
import numpy as np

from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import triangle_rule
from physgraph.fem.thermal_transfer import TriangleSampler, p1_transfer


def _norms(weights, differences, gradients):
    return dict(l2=float(np.sqrt(np.dot(weights, np.sum(differences**2, axis=1)))),
                h1=float(np.sqrt(np.dot(weights, np.sum(gradients**2, axis=1)))))


def nodal_errors(mesh, approximate, reference):
    bary, weights = triangle_rule(3)
    areas, grads = zip(*(element_geometry(mesh.nodes[tri]) for tri in mesh.triangles))
    return _local_errors(np.asarray(areas), np.asarray(grads), bary, weights,
                         approximate[mesh.triangles]-reference[mesh.triangles])


def _local_errors(areas, grads, bary, weights, local):
    values = local @ bary.T * np.sqrt(weights)
    gradients = np.einsum('ci,cid->cd', local, grads)
    return _norms(areas, values, gradients)


def compare_levels(coarse, fine, coarse_values, fine_values):
    """Integrate the original coarse polynomial and the transferred P1 field."""
    sampler = TriangleSampler(coarse.nodes, coarse.triangles)
    fine_vertices = fine.nodes[fine.triangles]
    owners, _ = sampler.locate(fine_vertices.mean(axis=1))
    bary = sampler.barycentric(fine_vertices, owners[:, None])
    if np.min(bary) < -1e-12:
        raise ValueError('direct common-domain comparison requires a nested mesh pair')
    native = np.einsum('cij,cj->ci', bary, coarse_values[coarse.triangles[owners]])
    areas, gradients = zip(*(element_geometry(vertices) for vertices in fine_vertices))
    basis, weights = triangle_rule(3)
    direct = _local_errors(np.asarray(areas), np.asarray(gradients), basis, weights,
                           native-fine_values[fine.triangles])
    transferred = p1_transfer(coarse, fine, coarse_values)
    return dict(direct=direct, transferred=nodal_errors(fine, transferred, fine_values),
                interpolation_consistency=float(np.max(np.abs(transferred[fine.triangles]-native))))
