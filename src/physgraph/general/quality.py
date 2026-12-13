"""Channel topology, resolution distributions and section counts for affine P2/P1."""

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree

from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.boundary import exterior_edges
from physgraph.mesh.quality import mesh_quality

from .geometry import Geometry, check, cross, encode
from .meshing import Plan


def stats(values):
    v = np.asarray(values)
    if not v.size:
        return None
    return dict(
        zip(
            ("min", "p05", "median", "p95", "max"),
            np.percentile(v, [0, 5, 50, 95, 100]).tolist(),
            strict=True,
        )
    )


def mesh_id(mesh):
    """Numbering is part of the coefficient contract. A physical comparison ignores it."""
    h = sha256(b"channel-mesh/1")
    for x, dt in (
        (mesh.nodes, "<f8"),
        (mesh.triangles, "<i8"),
        (mesh.boundary_edges, "<i8"),
    ):
        h.update(encode(x.shape))
        h.update(np.asarray(x, dtype=dt).tobytes())
    h.update(encode(mesh.boundary_edge_tags.tolist()))
    return h.hexdigest()


def check_boundary(mesh, case: Plan | Geometry):
    """Prove tag locations, complete directed cycles and collinear subdivision."""
    if isinstance(case, Geometry):
        from types import SimpleNamespace

        from .validation import admit

        case = SimpleNamespace(
            length=case.channel[0],
            height=case.channel[1],
            geometry=case.resolve(),
            descriptors=admit(case),
        )
    q = mesh_quality(mesh)
    check(
        q["holes"] == 1 and len(np.unique(mesh.nodes, axis=0)) == len(mesh.nodes),
        "require one hole and distinct mesh coordinates",
    )
    check(
        mesh.boundary_edges is not None
        and set(map(tuple, exterior_edges(mesh)))
        == set(map(tuple, mesh.boundary_edges)),
        "require fluid-left oriented boundary",
    )
    tags = mesh.boundary_edge_tags
    check(
        set(tags) == {"inlet", "wall", "right", "obstacle"},
        "missing or ambiguous boundary roles",
    )
    a, b = mesh.nodes[mesh.boundary_edges].transpose(1, 0, 2)
    check(
        np.all(mesh.nodes >= 0) and np.all(mesh.nodes <= [case.length, case.height]),
        "out-of-channel nodes",
    )
    for role, axis, value in [
        ("inlet", 0, 0),
        ("right", 0, case.length),
        ("wall", 1, [0, case.height]),
    ]:
        idx = tags == role
        check(
            np.all(a[idx, axis] == b[idx, axis])
            and np.all(np.isin(a[idx, axis], value)),
            "misplaced " + role,
        )
    p = np.asarray(case.geometry["outline"])
    tol = case.descriptors["tolerance_m"]
    # Match every reversed (solid-left) mesh facet to exactly one parent chord.
    v = np.roll(p, -1, axis=0) - p
    length = np.linalg.norm(v, axis=1)
    unit = v / length[:, None]
    coverage = np.zeros(len(p))
    for x, y in zip(b[tags == "obstacle"], a[tags == "obstacle"], strict=True):
        lo = ((x - p) * unit).sum(axis=1)
        hi = ((y - p) * unit).sum(axis=1)
        mask = (
            (abs(cross(unit, x - p)) <= tol)
            & (abs(cross(unit, y - p)) <= tol)
            & (lo >= -tol)
            & (hi <= length + tol)
            & (hi > lo)
        )
        check(mask.sum() == 1, "body chord mismatch or inconsistent orientation")
        coverage[mask] += (hi - lo)[mask]
    check(
        np.all(abs(coverage - length) <= tol * max(1, len(a)))
        and abs(q["area"] + case.descriptors["area"] - case.length * case.height)
        <= tol * (case.length + case.height),
        "uncovered outline or incorrect fluid area",
    )
    return q


def section_count(tri, a, b):
    """Minimum triangles covering a straight open section, ignoring point contacts."""
    a, b = np.asarray(a), np.asarray(b)
    side = np.roll(tri, -1, axis=1) - tri
    length = np.linalg.norm(side, axis=2)
    s = cross(side, a - tri) / length
    slope = cross(side, b - a) / length
    tol = 128 * np.finfo(float).eps * max(np.max(abs(tri)), np.linalg.norm(b - a))
    ok = ((abs(slope) > tol) | (s >= -tol)).all(axis=1)
    cut = np.divide(-s, slope, out=np.zeros_like(s), where=abs(slope) > tol)
    lo = np.maximum(0, np.where(slope > tol, cut, 0).max(axis=1))
    hi = np.minimum(1, np.where(slope < -tol, cut, 1).min(axis=1))
    eps = tol / np.linalg.norm(b - a)
    use = ok & (hi - lo > eps)
    intervals = sorted(zip(lo[use], hi[use], strict=True))
    count = 0
    covered = 0.0
    k = 0
    while covered < 1 - eps:
        end = covered
        while k < len(intervals) and intervals[k][0] <= covered + eps:
            end = max(end, intervals[k][1])
            k += 1
        if end <= covered:
            return 0
        count += 1
        covered = end
    return count


@dataclass(frozen=True)
class Screens:
    # Provisional engineering triage only. The original control used 3 degrees and 12.
    min_angle: float = 3.0
    max_edge_ratio: float = 12.0
    min_section_cells: int = 3

    def validate(self):
        check(
            0 <= self.min_angle <= 60
            and 1 <= self.max_edge_ratio < np.inf
            and type(self.min_section_cells) is int
            and self.min_section_cells >= 1,
            "invalid mesh screens",
        )


def cell_sets(mesh):
    t = mesh.triangles
    body = np.sort(mesh.boundary_edges[mesh.boundary_edge_tags == "obstacle"], axis=1)
    adjacent = np.isin(t, body.ravel()).any(axis=1)
    # A triangle can have two obstacle facets in a concavity.
    keys = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    edges, ids, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    index = {tuple(e): i for i, e in enumerate(edges)}
    body_ids = np.array([index[tuple(e)] for e in body])
    order = np.argsort(ids.ravel()) // 3
    offset = np.cumsum(count) - count
    owners = order[offset[body_ids]]
    i = offset[count == 2]
    return edges, body_ids, owners, adjacent, order[i], order[i + 1]


def audit(mesh, case: Plan, criteria=Screens()):
    criteria.validate()
    q = check_boundary(mesh, case)
    xy = mesh.nodes
    tri = xy[mesh.triangles]
    area = signed_areas(mesh)
    center = tri.mean(axis=1)
    edges, ids, owners, body, i, j = cell_sets(mesh)
    edge_h = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    side = np.roll(tri, -1, axis=1) - tri
    sizes = np.linalg.norm(side, axis=2)
    angles = np.degrees(
        np.arctan2(2 * area[:, None], -(side * np.roll(side, 1, axis=1)).sum(axis=2))
    )
    h = sizes.max(axis=1)
    ratio = h / sizes.min(axis=1)
    aspect = h * h / (2 * area)
    first = 2 * area[owners] / edge_h[ids]
    neighbor = np.maximum(h[i] / h[j], h[j] / h[i])

    def region(mask):
        return dict(
            triangles=int(mask.sum()),
            area=float(area[mask].sum()),
            h=stats(h[mask]),
            min_angle=stats(angles[mask].min(axis=1)),
            max_angle=stats(angles[mask].max(axis=1)),
            aspect=stats(aspect[mask]),
            edge_ratio=stats(ratio[mask]),
        )

    x0, x1, y0, y1 = case.sizes["box"]
    x, y = center.T
    corners = np.zeros(len(tri), bool)
    if len(case.corners):
        corners = (
            cKDTree(case.boundary[case.corners]).query(center)[0]
            <= 0.22 * case.sizes["transition"]
        )
    near = cKDTree(case.boundary).query(center)[0] <= 0.5 * case.sizes["transition"]
    layer = np.zeros(len(tri), bool)
    layer[owners] = True
    masks = dict(
        full=np.ones_like(corners),
        near_body=near,
        corner=corners,
        wake=(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1),
        obstacle_adjacent=body,
        first_layer=layer,
    )
    sections = [section_count(tri, a, b) for a, b in case.descriptors["passages"]]
    screens = dict(
        angle=bool(angles.min() >= criteria.min_angle),
        ratio=bool(ratio.max() <= criteria.max_edge_ratio),
        clearance=bool(min(sections) >= criteria.min_section_cells),
    )
    return dict(
        mesh_id=mesh_id(mesh),
        vertices=len(xy),
        edges=len(edges),
        triangles=len(tri),
        mixed_scalars=3 * len(xy) + 2 * len(edges),
        fluid_area=q["area"],
        obstacle_area=-q["boundary_signed_areas"][0],
        orientation="CCW",
        connected_components=1,
        manifold=True,
        boundary=q["boundary_by_tag"],
        regions={name: region(mask) for name, mask in masks.items()},
        adjacent_size_ratio=stats(neighbor),
        wall_lengths=stats(edge_h[ids]),
        first_layer_height=stats(first),
        p2_wall_normal_spacing=stats(first / 2),
        clearance_cells=sections,
        min_clearance_cells=min(sections),
        criteria=asdict(criteria),
        screens=screens,
        status="PASS" if all(screens.values()) else "REVIEW",
    )
