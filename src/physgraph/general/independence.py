"""Physical mesh overlaps independent of vertex and cell numbering."""

from dataclasses import asdict, dataclass
from math import fsum

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from physgraph.experiments.stage3b.scoring import polygon_intersection

from .geometry import check, cross
from .quality import Screens, audit, cell_sets


def _fan(points):
    # Oriented fan decomposition is signed even for a non-star-shaped body.
    for i in range(1, len(points) - 1):
        t = points[[0, i, i + 1]]
        sign = np.sign(cross(t[1] - t[0], t[2] - t[0]))
        if sign:
            yield (t if sign > 0 else t[::-1]), sign


def common_area(first, second):
    check(
        first.spec["channel"] == second.spec["channel"],
        "requires identical rectangular domain",
    )
    full = first.length * first.height
    left, right = first.descriptors["area"], second.descriptors["area"]
    if first.geometry["approximation_id"] == second.geometry["approximation_id"]:
        return full - left
    a, b = (np.asarray(case.geometry["outline"]) for case in (first, second))
    terms = []
    for t, s in _fan(a):
        for u, r in _fan(b):
            if np.any(t.max(axis=0) < u.min(axis=0)) or np.any(
                u.max(axis=0) < t.min(axis=0)
            ):
                continue
            clipped = polygon_intersection(t, u)
            if len(clipped) > 2:
                v = np.array(clipped) - clipped[0]
                terms.append(0.5 * r * s * cross(v, np.roll(v, -1, axis=0)).sum())
    intersection = fsum(terms)
    check(
        -1e-12 * full <= intersection <= min(left, right) + 1e-12 * full,
        "unreliable common area",
    )
    return float(full - left - right + intersection)


@dataclass(frozen=True)
class Criteria:
    max_cell_share: float = 0.01
    max_density_ratio: float = 1.25
    max_wall_ratio: float = 1.35
    refinement_factor: float = 1.5
    match_ulps: int = 256
    min_interior_motion: float = 0.80

    def validate(self):
        check(
            0 <= self.max_cell_share < 1
            and 1 <= self.max_density_ratio < np.inf
            and 1 <= self.max_wall_ratio < np.inf
            and 1 < self.refinement_factor < np.inf
            and 1 <= self.match_ulps <= 4096
            and 0 < self.min_interior_motion <= 1,
            "invalid comparison criteria",
        )


def _members(mesh, vertex_ids):
    edges, ids, owners, touches, _, _ = cell_sets(mesh)
    boundary = mesh.boundary_edges

    def keys(a):
        return {tuple(e) for e in np.sort(vertex_ids[a], axis=1)}

    interior = ~mesh.boundary[mesh.triangles].any(axis=1)
    h = np.linalg.norm(
        np.roll(mesh.nodes[mesh.triangles], 1, axis=1) - mesh.nodes[mesh.triangles],
        axis=2,
    ).max(axis=1)
    return dict(
        vertices=set(vertex_ids),
        edges=keys(edges),
        triangles=keys(mesh.triangles),
        boundary=keys(boundary),
        body_segments=keys(edges[ids]),
        obstacle_adjacent=keys(mesh.triangles[touches]),
        first_layer=keys(mesh.triangles[owners]),
        interior=keys(mesh.triangles[interior]),
    ), h


def _topology_map(left, right):
    """Transport numbering from the directed bottom-left facet through oriented cells.

    This anchored comparison covers the admitted one-channel topology. Coordinates
    of free nodes never enter the traversal. A relabelled mesh cannot masquerade as
    new connectivity by displacing its vertices.
    """
    if (len(left.nodes), len(left.triangles)) != (
        len(right.nodes),
        len(right.triangles),
    ):
        return None

    def atlas(m):
        tags = dict(
            zip(map(tuple, m.boundary_edges), m.boundary_edge_tags, strict=True)
        )
        corner = np.lexsort((m.nodes[:, 1], m.nodes[:, 0]))[0]
        root = next(e for e in tags if e[0] == corner)
        opposite = {}
        for i, j, k in m.triangles.tolist():
            opposite[i, j], opposite[j, k], opposite[k, i] = k, i, j
        return root, tags, opposite

    start, first, u = atlas(left)
    other, second, v = atlas(right)
    ids = dict(zip(start, other, strict=True))
    queue = [start]
    seen = set()
    while queue:
        i, j = queue.pop()
        x, y = ids[i], ids[j]
        if first.get((i, j)) != second.get((x, y)):
            return None
        if (i, j) not in u:
            if (x, y) in v:
                return None
            continue
        if (i, j) in seen:
            continue
        k, z = u[i, j], v.get((x, y))
        if z is None or ids.setdefault(k, z) != z:
            return None
        seen.update([(i, j), (j, k), (k, i)])
        queue.extend([(k, j), (i, k)])
    if len(set(ids.values())) != len(left.nodes) or len(seen) != 3 * len(
        left.triangles
    ):
        return None
    return np.array([ids[i] for i in range(len(ids))])


def compare(left, a, right, b, criteria=Criteria(), screens=Screens()):
    criteria.validate()
    l, r = audit(left, a, screens), audit(right, b, screens)
    common = common_area(a, b)
    tol = criteria.match_ulps * np.finfo(float).eps * max(a.spec["channel"])
    for m in (left, right):
        check(
            cKDTree(m.nodes).query(m.nodes, k=2)[0][:, 1].min() > 2 * tol,
            "ambiguous vertex matching tolerance",
        )
    dist, index = cKDTree(left.nodes).query(right.nodes)
    mapping = np.where(dist <= tol, index, len(left.nodes) + np.arange(len(index)))
    u, h = _members(left, np.arange(len(left.nodes)))
    v, k = _members(right, mapping)
    counts = {}
    for key, x in u.items():
        y = v[key]
        common_count = len(x & y)
        counts[key] = dict(
            left=len(x),
            right=len(y),
            shared=common_count,
            fraction_smaller=common_count / min(len(x), len(y)) if x and y else None,
        )

    def ratio(x, y):
        return max(x / y, y / x)

    def independent(key):
        frac = counts[key]["fraction_smaller"]
        return frac is not None and frac <= criteria.max_cell_share

    density = ratio(l["triangles"] / l["fluid_area"], r["triangles"] / r["fluid_area"])
    wall = ratio(l["wall_lengths"]["median"], r["wall_lengths"]["median"])
    height = ratio(l["first_layer_height"]["median"], r["first_layer_height"]["median"])
    physical = a.geometry["geometry_id"] == b.geometry["geometry_id"]
    same = a.geometry["approximation_id"] == b.geometry["approximation_id"]
    layout = (
        physical
        and same
        and density <= criteria.max_density_ratio
        and l["status"] == r["status"] == "PASS"
    )
    balanced = max(wall, height) <= criteria.max_wall_ratio
    degrees = []
    for m in (left, right):
        edges = cell_sets(m)[0]
        degrees.append(np.bincount(edges.ravel())[~m.boundary])
    tv = float(wasserstein_distance(*degrees)) if all(d.size for d in degrees) else None
    overlap = counts["interior"]["fraction_smaller"]
    fixed = (
        layout
        and u["boundary"] == v["boundary"]
        and u["obstacle_adjacent"] == v["obstacle_adjacent"]
    )
    interior_only = bool(
        fixed and overlap is not None and 1 - overlap >= criteria.min_interior_motion
    )
    inside = layout and balanced and independent("interior")
    shared_nodes = u["vertices"] & v["vertices"]
    matched = [{e for e in row["edges"] if set(e) <= shared_nodes} for row in (u, v)]
    skin = (
        layout
        and balanced
        and independent("first_layer")
        and independent("obstacle_adjacent")
    )
    transported = _topology_map(left, right)
    localized = False
    moved = None
    if transported is not None:
        delta = np.linalg.norm(left.nodes - right.nodes[transported], axis=1)
        body_nodes = np.unique(left.triangles[cell_sets(left)[3]])
        changed = np.flatnonzero(delta > tol)
        moved = dict(vertices=len(changed), maximum_m=float(delta.max()))
        localized = bool(
            layout
            and balanced
            and changed.size
            and np.all(np.isin(changed, body_nodes))
            and not left.boundary[changed].any()
        )
    coarse, fine = (l, r) if len(h) <= len(k) else (r, l)
    smaller = (
        all(
            fine[key]["median"] <= coarse[key]["median"] * (1 + 1e-10)
            for key in ("first_layer_height", "wall_lengths")
        )
        and fine["regions"]["full"]["h"]["median"]
        < coarse["regions"]["full"]["h"]["median"]
    )
    return dict(
        left=l["mesh_id"],
        right=r["mesh_id"],
        match_tolerance_m=float(tol),
        counts=counts,
        physical_match=physical,
        same_polygon=same,
        same_body_segments=u["body_segments"] == v["body_segments"],
        common_fluid_area=common,
        excluded=[max(0.0, q["fluid_area"] - common) for q in (l, r)],
        density_ratio=density,
        median_wall_ratio=wall,
        median_height_ratio=height,
        interior_degree_wasserstein=tv,
        edges_changed_on_shared_nodes=len(matched[0] ^ matched[1]),
        same_indexed_triangles=bool(np.array_equal(left.triangles, right.triangles)),
        same_oriented_connectivity=transported is not None,
        vertex_motion=moved,
        element_h_wasserstein_m=float(wasserstein_distance(h, k)),
        interior_triangle_jaccard_change=1
        - len(u["interior"] & v["interior"])
        / max(1, len(u["interior"] | v["interior"])),
        criteria=asdict(criteria),
        screen=dict(
            interior_layout=inside or interior_only,
            isolated_interior_motion=interior_only,
            wall_layout=skin,
            localized_wall_motion=localized,
            spatial_refinement=bool(
                physical
                and same
                and density >= criteria.refinement_factor
                and smaller
                and fine["regions"]["full"]["h"]["p95"]
                < coarse["regions"]["full"]["h"]["p95"]
                and fine["wall_lengths"]["median"] < coarse["wall_lengths"]["median"]
                and l["status"] == r["status"] == "PASS"
            ),
            boundary_approximation=physical
            and not same
            and density <= criteria.max_density_ratio
            and l["status"] == r["status"] == "PASS",
            unseen_mesh_candidate=inside
            and skin
            and independent("triangles")
            and transported is None,
        ),
    )
