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

    def validate(self):
        check(
            0 <= self.max_cell_share < 1
            and 1 <= self.max_density_ratio < np.inf
            and 1 <= self.max_wall_ratio < np.inf
            and 1 < self.refinement_factor < np.inf
            and 1 <= self.match_ulps <= 4096,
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
    inside = layout and independent("interior")
    skin = (
        layout
        and balanced
        and independent("first_layer")
        and independent("obstacle_adjacent")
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
        element_h_wasserstein_m=float(wasserstein_distance(h, k)),
        interior_triangle_jaccard_change=1
        - len(u["interior"] & v["interior"])
        / max(1, len(u["interior"] | v["interior"])),
        criteria=asdict(criteria),
        screen=dict(
            interior_layout=inside,
            wall_layout=skin,
            spatial_refinement=bool(
                physical
                and same
                and density >= criteria.refinement_factor
                and smaller
                and l["status"] == r["status"] == "PASS"
            ),
            boundary_approximation=physical
            and not same
            and density <= criteria.max_density_ratio
            and l["status"] == r["status"] == "PASS",
            unseen_mesh_candidate=inside and skin and independent("triangles"),
        ),
    )
