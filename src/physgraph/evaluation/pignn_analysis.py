"""Sparse nodal error, geometry and failure anatomy for scalar P1 fields."""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra, laplacian, shortest_path
from scipy.sparse.linalg import eigsh


def relative_quadratic(field, reference, matrix):
    error = field-reference
    numerator = max(float(error @ (matrix @ error)), 0.)
    denominator = max(float(reference @ (matrix @ reference)), 1e-24)
    return float(np.sqrt(numerator/denominator))


@lru_cache(maxsize=32)
def _topology(size, connectivity):
    triangles = np.frombuffer(connectivity, dtype=np.int64).reshape(-1, 3)
    first = triangles[:, [0, 1, 2]].ravel()
    second = triangles[:, [1, 2, 0]].ravel()
    rows, columns = np.r_[first, second], np.r_[second, first]
    adjacency = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(size, size)).tocsr()
    adjacency.data[:] = 1
    diameter = int(shortest_path(adjacency, directed=False, unweighted=True).max())
    return adjacency, diameter


def error_anatomy(mesh, reference, boundary, values, weights):
    """Analyze nodal error with the reduced, lumped-mass graph Laplacian."""
    error = values-reference
    size = len(values)
    connectivity = np.asarray(mesh.triangles, dtype=np.int64).tobytes()
    adjacency, diameter = _topology(size, connectivity)
    prescribed = boundary.dirichlet_nodes
    free = np.setdiff1d(np.arange(size), prescribed)
    distance = dijkstra(adjacency, directed=False, indices=prescribed, unweighted=True, min_only=True)
    distances = {str(int(hop)): float(np.sqrt(np.average(error[distance == hop]**2,
                                                          weights=weights[distance == hop])))
                 for hop in np.unique(distance[free])}
    neumann = np.unique(boundary.neumann_edges)
    near = np.union1d(neumann, adjacency[neumann].nonzero()[1])
    adjacent = np.intersect1d(free, near)
    interior = np.setdiff1d(free, near)

    def rms(nodes):
        return float(np.sqrt(np.average(error[nodes]**2, weights=weights[nodes]))) if len(nodes) else None

    count = min(8, len(free)//2)
    low = high = None
    if count:
        scale = diags(weights[free]**-.5)
        operator = scale @ laplacian(adjacency).tocsr()[free][:, free] @ scale
        vector = error[free]*np.sqrt(weights[free])
        energy = float(vector@vector)
        if energy > 0.:
            initial = np.random.default_rng(177).standard_normal(len(free))
            modes = [eigsh(operator, k=count, which=end, v0=initial)[1] for end in ('SA', 'LA')]
            low, high = [float(np.sum((basis.T@vector)**2)/energy) for basis in modes]
    return dict(graph_diameter=diameter, distance_rms=distances, neumann_neighbor_rms=rms(adjacent),
                interior_rms=rms(interior), neumann_neighbor_nodes=len(adjacent),
                low_mode_fraction=low, high_mode_fraction=high, modes_per_end=count)
