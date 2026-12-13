"""CPU traversal diagnostics on the triangle skeleton. No model dependencies."""

from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .geometry import check
from .quality import mesh_id, stats


def skeleton(mesh):
    rows = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.unique(np.sort(rows, axis=1), axis=0)
    arcs = np.vstack((edges, edges[:, ::-1]))
    n = len(mesh.nodes)
    graph = csr_matrix((np.ones(len(arcs), dtype=np.int8), arcs.T), shape=(n, n))
    return edges, arcs, graph


def reach(mesh, probes, repeats=3):
    check(1 <= repeats <= 10, "invalid graph timing budget")
    times = []
    for _ in range(repeats):
        t = perf_counter()
        edges, arcs, graph = skeleton(mesh)
        times.append(perf_counter() - t)
    count = int(connected_components(graph, directed=False, return_labels=False))
    check(count == 1, "disconnected graph")

    def nodes(tag):
        idx = np.unique(mesh.boundary_edges[mesh.boundary_edge_tags == tag])
        check(len(idx) > 0, "missing " + tag)
        return idx

    xy = mesh.nodes
    n = len(xy)

    def distance(start):
        return dijkstra(graph, indices=start, unweighted=True, min_only=True)

    def far(d):
        ids = np.flatnonzero(d == d.max())
        x, y = xy[ids].T
        return ids[np.lexsort((y, x))[0]]

    start = np.lexsort((xy[:, 1], xy[:, 0]))[0]
    lower = distance([far(distance([start]))]).max()
    d = distance(nodes("obstacle"))
    probes = np.asarray(probes, float)
    check(
        probes.ndim == 2 and probes.shape[1] == 2 and np.isfinite(probes).all(),
        "invalid probe coordinates",
    )
    tree = cKDTree(xy)
    delta, closest = tree.query(probes)
    eps = 128 * np.finfo(float).eps * np.max(abs(xy))
    # Break nearest-vertex ties by physical coordinates, independent of numbering.
    for i, (p, radius) in enumerate(zip(probes, delta, strict=True)):
        ids = np.array(tree.query_ball_point(p, radius + eps))
        x, y = xy[ids].T
        closest[i] = ids[np.lexsort((y, x))[0]]
    delta = np.linalg.norm(xy[closest] - probes, axis=1)
    # Reject solid and out-of-channel probe positions, even if a vertex is nearby.
    from .geometry import cross

    tri = xy[mesh.triangles]
    sides = np.roll(tri, -1, axis=1) - tri
    tolerance = eps * np.linalg.norm(sides, axis=2)
    for p in probes:
        check(
            np.any((cross(sides, p - tri) >= -tolerance).all(axis=1)),
            "probe outside fluid mesh",
        )
    degree = np.diff(graph.indptr)
    histogram = np.bincount(degree)
    return dict(
        mesh_id=mesh_id(mesh),
        vertices=n,
        unique_edges=len(edges),
        arcs=len(arcs),
        p2=n + len(edges),
        degree=stats(degree),
        degree_histogram=histogram.tolist(),
        components=count,
        diameter_lower_bound=int(lower),
        inlet_to_body=int(d[nodes("inlet")].min()),
        body_to_outlet=int(d[nodes("right")].min()),
        probe_xy=probes.tolist(),
        probe_hops=d[closest].astype(int).tolist(),
        probe_offset_m=delta.tolist(),
        fraction={str(k): float((d <= k).mean()) for k in [3, 6, 10, 15, 20, 30]},
        median_construction_s=float(np.median(times)),
        construction_s=times,
        connectivity_bytes=edges.nbytes + arcs.nbytes,
        csr_bytes=sum(a.nbytes for a in [graph.data, graph.indices, graph.indptr]),
        mixed_frame_fp64_bytes=8 * (3 * n + 2 * len(edges)),
    )
