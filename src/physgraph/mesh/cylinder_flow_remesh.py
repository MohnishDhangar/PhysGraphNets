"""Seeded same-cylinder redistributions preserving every boundary facet."""
import numpy as np
from scipy.spatial import cKDTree

from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.stokes_boundary import stokes_facets
from physgraph.mesh.cylinder_flow import _triangulate_cylinder, cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality


def _facets(mesh):
    return {tuple(sorted(map(tuple, mesh.nodes[list(f.vertices)]))): (f.tag, f.normal)
            for f in stokes_facets(mesh)}


def cylinder_flow_remesh(case, level, *, seed, distribution):
    """Select an interior budget by spatial exclusion with a seeded tie break."""
    original = cylinder_flow_mesh(case, level)
    perimeter = original.nodes[original.boundary]
    count = len(original.nodes) - len(perimeter)
    rng = np.random.default_rng(seed)
    center = np.asarray(case.center)
    if distribution == "uniform":
        rings = np.empty((0, 2))
    elif distribution == "cylinder_and_wake":
        obstacle = perimeter[np.abs(np.linalg.norm(perimeter-center, axis=1)-case.radius) < 1e-12]
        rings = np.vstack([center + (obstacle-center)*(1 + offset/case.radius) for offset in (.004, .010)])
    else:
        raise ValueError("unknown cylinder interior distribution")
    fixed = np.vstack((perimeter, rings))
    candidates = rng.uniform((0., 0.), (case.length, case.height), (10*count, 2))
    radial = np.linalg.norm(candidates-center, axis=1)
    x, y = candidates.T
    wall_clearance = np.minimum.reduce((x,case.length-x,y,case.height-y))
    candidates = candidates[(radial > case.radius+(.012 if len(rings) else .002)) & (wall_clearance>.0025)]
    if len(candidates) < count-len(rings):
        raise ValueError("insufficient independent interior sites")
    distance = cKDTree(fixed).query(candidates)[0]
    x, y = (candidates-center).T
    weight = (1. + 1.15*np.exp(-((y/.075)**2))*(x > 0)*np.exp(-np.maximum(x, 0)/.85)
              if len(rings) else np.ones(len(candidates)))
    points = []
    for _ in range(count-len(rings)):
        index = int(np.argmax(distance*weight))
        point = candidates[index]
        points.append(point)
        distance = np.minimum(distance, np.linalg.norm(candidates-point, axis=1))
        distance[index] = -1.
    remesh = _triangulate_cylinder(case, np.unique(np.vstack((fixed, points)), axis=0), 16*level)
    before, after = _facets(original), _facets(remesh)
    if before.keys() != after.keys() or any(
            tag != after[key][0] or not np.array_equal(normal, after[key][1])
            for key, (tag, normal) in before.items()):
        raise ValueError("remeshing changed boundary tags, polygon or outward normals")
    if len(remesh.triangles) != len(original.triangles) or mesh_quality(remesh)["min_area"] <= 0.:
        raise ValueError("remeshing changed topology or produced a degenerate cell")
    dofs = lambda mesh: 2*len(taylor_hood_space(mesh).points) + len(mesh.nodes)
    if not .9 <= dofs(remesh)/dofs(original) <= 1.1:
        raise ValueError("remesh differs from the locked P2/P1 DOF budget")
    return remesh
