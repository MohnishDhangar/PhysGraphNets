"""Conservative single-ring admission and physical descriptors. All distances in m."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .geometry import Geometry, check, cross


@dataclass(frozen=True)
class Admission:
    wall_gap: float = 0.0
    max_blockage: float = 1.0
    min_passage: float = 0.0
    ulps: int = 128

    def validate(self):
        check(
            np.isfinite(
                [self.wall_gap, self.max_blockage, self.min_passage, self.ulps]
            ).all()
            and min(self.wall_gap, self.min_passage) >= 0
            and 0 < self.max_blockage <= 1
            and self.ulps >= 16,
            "invalid geometry admission limits",
        )


def chord_bound(g: Geometry):
    """Upper bound on positional interpolation error, using sup |r''| * dt²/8."""
    k = g.parameters
    if g.family in ("circle", "rounded_rectangle"):
        bound = k["radius"]
    elif g.family == "ellipse":
        bound = max(k["a"], k["b"])
    elif g.family == "harmonic":
        amp = np.linalg.norm(k["coefficients"], axis=1)
        bound = k["radius"] * (1 + amp @ (np.arange(len(amp)) + 2) ** 2)
    elif g.family == "naca":
        # Each upper/lower cosine-spaced half includes its endpoints. sqrt(x)=|cos(t/2)|.
        power = np.arange(1, 5)
        bound = k["chord"] * (
            0.5
            + 5
            * k["thickness"]
            * (
                0.2969 / 4
                + np.array([0.126, 0.3516, 0.2843, 0.1036]) @ (power * (power + 1) / 4)
            )
        )
    else:
        return 0.0
    return float(bound * (2 * np.pi / g.samples) ** 2 / 8)


def sample_to_error(g: Geometry, max_error: float):
    """Increase samples where curvature or high-frequency modes demand it."""
    g.resolve()
    check(
        np.isfinite(max_error) and max_error > 0, "require positive finite chord error"
    )
    n = g.samples * np.sqrt(chord_bound(g) / max_error)
    check(n <= 2048, "chord error would exceed contour budget")
    return replace(g, samples=max(g.samples, 4 * int(np.ceil(n / 4))))


def _distances(p, v, length, tol):
    """Segment crossings and doubly local vertex-to-edge distances, in O(N) memory."""
    index = np.arange(len(p))
    end = p + v
    separation = np.inf
    gaps = []
    unit = v / length[:, None]
    for i, a in enumerate(p):
        nonadj = (index > i + 1) & ~((i == 0) & (index == len(p) - 1))
        b = end[i]
        # Bounding boxes prune separated collinear segments. Compare signed
        # distances to the supporting lines, so tol has dimensions of length.
        overlap = (np.minimum(a, b) <= np.maximum(p, end) + tol).all(axis=1) & (
            np.maximum(a, b) >= np.minimum(p, end) - tol
        ).all(axis=1)
        j = np.flatnonzero(nonadj & overlap)
        if len(j):

            def straddles(x, y):
                return (np.minimum(x, y) <= tol) & (np.maximum(x, y) >= -tol)

            s = straddles(cross(unit[i], p[j] - a), cross(unit[i], end[j] - a))
            t = straddles(cross(unit[j], a - p[j]), cross(unit[j], b - p[j]))
            check(not np.any(s & t), "self-intersection, overlap or ambiguous contact")
        # Orthogonal projections include endpoints. Retain a passage witness
        # only when distance cannot decrease on either incident side.
        j = index[(index != i) & ((index + 1) % len(p) != i)]
        ray = a - p[j]
        d = np.clip(np.sum(ray * unit[j], axis=1), 0, length[j])
        x = p[j] + d[:, None] * unit[j]
        delta = x - a
        dist = np.linalg.norm(delta, axis=1)
        separation = min(separation, dist.min())
        here = (delta @ unit[i] <= tol) & (delta @ unit[i - 1] >= -tol)
        start = (d > tol) | (np.sum(delta * unit[j - 1], axis=1) <= tol)
        finish = (d < length[j] - tol) | (
            np.sum(delta * unit[(j + 1) % len(p)], axis=1) >= -tol
        )
        for k in np.flatnonzero(here & start & finish):
            # Only fluid-side witnesses. A segment facing into the solid
            # does not define a fluid clearance.
            m = (x[k] + a) / 2
            straddle = (p[:, 1] > m[1]) != (end[:, 1] > m[1])
            u = p[straddle]
            w = v[straddle]
            inside = (
                np.count_nonzero(u[:, 0] + (m[1] - u[:, 1]) * w[:, 0] / w[:, 1] > m[0])
                % 2
            )
            if not inside:
                gaps.append((float(dist[k]), a.tolist(), x[k].tolist()))
    check(separation > tol, "unresolved separation between nonincident features")
    return float(separation), gaps


def admit(g: Geometry, policy=Admission()):
    policy.validate()
    record = g.resolve()
    p = np.asarray(record["outline"])
    box = np.asarray(g.channel, float)
    tol = float(policy.ulps * np.finfo(float).eps * max(box))
    check(len(np.unique(p, axis=0)) == len(p), "duplicate vertex")
    v = np.roll(p, -1, axis=0) - p
    length = np.linalg.norm(v, axis=1)
    check(np.all(length > tol), "near-zero edge")
    prev = np.roll(v, 1, axis=0)
    z = cross(prev, v)
    dot = np.sum(prev * v, axis=1)
    check(
        not np.any(
            (np.abs(z) <= tol * np.maximum(length, np.roll(length, 1))) & (dot < 0)
        ),
        "backtracking edges",
    )
    q = p - p[0]
    area = float(cross(q, np.roll(q, -1, axis=0)).sum() / 2)
    check(area > tol * length.sum(), "degenerate polygon or ambiguous orientation")
    lower, upper = p.min(axis=0), p.max(axis=0)
    gap = float(min(*lower, *(box - upper)))
    err = chord_bound(g)
    check(gap > tol + err, "outside, wall contact or unresolved analytic clearance")
    check(gap - err >= policy.wall_gap, "insufficient wall clearance")
    w, h = upper - lower
    check(
        (h + 2 * err) / box[1] <= policy.max_blockage,
        "excessive blockage or inadequate sampling",
    )
    separation, gaps = _distances(p, v, length, tol)
    throat = min([gap] + [d for d, _, _ in gaps])
    lower_bound = min([gap - err] + [d - 2 * err for d, _, _ in gaps])
    check(
        lower_bound > tol and lower_bound >= policy.min_passage,
        "unresolved narrow passage",
    )
    turns = np.arctan2(z, dot)
    curvature = 2 * np.sin(turns) / np.linalg.norm(prev + v, axis=1)
    # Four obstacle-to-domain witnesses, plus detected concave bottlenecks.
    paths = []
    for axis in range(2):
        for side in (0.0, box[axis]):
            a = p[np.argmin(abs(p[:, axis] - side))]
            b = a.copy()
            b[axis] = side
            paths.append([a.tolist(), b.tolist()])
    paths.extend([a, b] for d, a, b in gaps)
    source_orientation = "CCW"
    if g.family in ("polygon", "polyline"):
        local = np.array(g.parameters["vertices"], dtype=float)
        local -= local[0]
        if cross(local, np.roll(local, -1, axis=0)).sum() < 0:
            source_orientation = "CW"
    return dict(
        area=area,
        perimeter=float(length.sum()),
        bbox=[lower.tolist(), upper.tolist()],
        dimensions=[float(w), float(h)],
        aspect=float(w / h),
        blockage=float(h / box[1]),
        clearance=gap,
        minimum_passage=throat,
        passage_lower_bound=lower_bound,
        passages=paths,
        minimum_feature=float(min(length.min(), separation)),
        shortest_edge=float(length.min()),
        angles_deg=(180 - np.rad2deg(turns)).tolist(),
        curvature_per_m=curvature.tolist() if err else None,
        convex=bool(np.all(z >= -tol * np.maximum(length, np.roll(length, 1)))),
        orientation="CCW",
        input_orientation=source_orientation,
        tolerance_m=tol,
        chord_bound_m=err,
        policy=asdict(policy),
    )
