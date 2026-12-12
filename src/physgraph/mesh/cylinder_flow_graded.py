"""Fixed-budget interior redistribution for the DFG pressure probes and wake."""
import numpy as np
from scipy.spatial import cKDTree

from physgraph.mesh.cylinder_flow import _triangulate_cylinder, cylinder_flow_mesh


def graded_cylinder_flow_mesh(case, level, *, ring_offsets, wake_x_offsets, wake_half_width, wake_counts):
    """Keep the original exterior facets and total P1/P2 budget.

    Reposition the interior radial layers, add a rectangular wake lattice, and
    fill the remaining budget with deterministic farthest-point selection from
    the original background sites.
    """
    base = cylinder_flow_mesh(case, level)
    center = np.asarray(case.center)
    ring_offsets = np.asarray(ring_offsets)
    xs = center[0]+np.asarray(wake_x_offsets)
    radius = np.linalg.norm(base.nodes-center, axis=1)
    if (ring_offsets.shape != (3,) or not np.isfinite(ring_offsets).all()
            or np.any(np.diff(ring_offsets) <= 0) or ring_offsets[0] <= 0
            or ring_offsets[-1]+case.radius >= min(*center, case.length-center[0], case.height-center[1])
            or xs.shape != (2,) or not case.radius < xs[0]-center[0] < xs[1]-center[0] < case.length-center[0]
            or not 0 < wake_half_width < min(center[1], case.height-center[1])
            or len(wake_counts) != 2 or any(type(n) is not int or n < 2 for n in wake_counts)):
        raise ValueError("invalid graded cylinder refinement budget")

    boundary = base.nodes[base.boundary]
    cylinder_vertices = np.unique(base.boundary_edges[base.boundary_edge_tags == "cylinder"])
    directions = (base.nodes[cylinder_vertices]-center)/case.radius
    rings = [center+(case.radius+offset)*directions for offset in ring_offsets]
    ys = center[1]+np.asarray([-wake_half_width, wake_half_width])
    x_grid, y_grid = np.meshgrid(np.linspace(*xs, wake_counts[0]), np.linspace(*ys, wake_counts[1]))
    wake = np.column_stack((x_grid.ravel(), y_grid.ravel()))
    wake = wake[np.linalg.norm(wake-center, axis=1) > case.radius+ring_offsets[-1]+.01]
    fixed = np.unique(np.vstack((boundary, *rings, wake)), axis=0)
    # The original third point layer is .32/level from the obstacle.
    dx, dy = np.diff(xs).item()/(wake_counts[0]-1), np.diff(ys).item()/(wake_counts[1]-1)
    x, y = base.nodes.T
    inside_block = ((x >= xs[0]-dx/2) & (x <= xs[1]+dx/2)
                    & (y >= ys[0]-dy/2) & (y <= ys[1]+dy/2))
    background = base.nodes[~base.boundary & (radius > case.radius+.32/level+1e-12) & ~inside_block]
    remaining = len(base.nodes)-len(fixed)
    if not 0 <= remaining <= len(background):
        raise ValueError("graded sites cannot fill the declared vertex budget")
    distances = cKDTree(fixed).query(background)[0]
    retained = []
    for _ in range(remaining):
        selected = int(np.argmax(distances))
        point = background[selected]
        retained.append(point)
        distances = np.minimum(distances, np.linalg.norm(background-point, axis=1))
        distances[selected] = -1.
    points = np.unique(np.vstack((fixed, np.asarray(retained).reshape(-1, 2))), axis=0)
    if len(points) != len(base.nodes):
        raise ValueError("graded redistribution changed the vertex budget")
    result = _triangulate_cylinder(case, points, len(cylinder_vertices))

    def facets(mesh):
        return {(tag, tuple(sorted(map(tuple, mesh.nodes[edge]))))
                for tag, edge in zip(mesh.boundary_edge_tags, mesh.boundary_edges, strict=True)}

    if facets(result) != facets(base) or len(result.triangles) != len(base.triangles):
        raise ValueError("graded redistribution changed the boundary or cell budget")
    return result
