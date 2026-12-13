"""Geometry v1 in metres. Input vertices are body-local, positive rotation is CCW."""

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from physgraph.mesh.airfoil import half_thickness

ROLES = dict(inlet="inlet", outlet="outlet", wall="wall", body="obstacle")
PARAMETERS = dict(
    circle="radius",
    ellipse="a b",
    square="side",
    rectangle="width height",
    rounded_rectangle="width height radius",
    regular_polygon="sides radius",
    polygon="vertices",
    polyline="vertices",
    harmonic="radius coefficients",
    naca="chord thickness",
)


DEFINITIONS = {
    "circle": "radius * (cos(t),sin(t))",
    "ellipse": "(a*cos(t),b*sin(t))",
    "square": "max(abs(x),abs(y)) = side/2",
    "rectangle": "max(2*abs(x)/width,2*abs(y)/height) = 1",
    "rounded_rectangle": "rectangle inset by radius, Minkowski sum with disk of radius",
    "regular_polygon": "CCW circumcircle vertices at t = 2*pi*j/sides",
    "polygon": "straight segments between successive vertices, implicit closing edge",
    "polyline": "straight segments with explicit closure",
    "harmonic": "r(t) = radius*(1+sum(a_k*cos(k*t)+b_k*sin(k*t))), k starts at 1",
    "naca": "closed symmetric NACA, -0.1036 quartic coefficient, chord midpoint origin",
}


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def canonical(points):
    """Only reverse or cyclically shift. Keep collinear vertices and full precision."""
    p = np.asarray(points, float).copy()
    check(
        p.ndim == 2
        and p.shape[1] == 2
        and 3 <= len(p) <= 4096
        and np.isfinite(p).all(),
        "require a single finite planar ring with 3..4096 vertices",
    )
    p[p == 0] = 0
    q = p - p[0]
    if cross(q, np.roll(q, -1, axis=0)).sum() < 0:
        p = p[::-1]
    return np.roll(p, -np.lexsort((p[:, 1], p[:, 0]))[0], axis=0)


def _local(family, k, n):
    theta = 2 * np.pi * np.arange(n) / n
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    if family == "circle":
        return circle * k["radius"]
    if family == "ellipse":
        return circle * [k["a"], k["b"]]
    if family == "regular_polygon":
        count = k["sides"]
        check(type(count) is int and 3 <= count <= 512, "invalid side count")
        return _local("circle", k, count)
    if family in ("polygon", "polyline"):
        p = np.asarray(k["vertices"], float)
        check(p.ndim == 2 and len(p) >= 3, "expected one polygon")
        if family == "polyline":
            check(np.array_equal(p[0], p[-1]), "polyline must explicitly close")
            p = p[:-1]
        return canonical(p)
    if family == "naca":
        x = (1 + np.cos(theta)) / 2
        y = half_thickness(x, k["thickness"])
        return k["chord"] * np.column_stack([x - 0.5, np.where(theta <= np.pi, y, -y)])
    if family == "harmonic":
        c = np.array(k["coefficients"], float)
        check(
            c.ndim == 2
            and c.shape[1] == 2
            and 1 <= len(c) <= 12
            and np.linalg.norm(c, axis=1).sum() <= 0.45
            and n >= 8 * len(c),
            "harmonics require 1..12 modes, summed amplitude <=0.45 and 8 samples/mode",
        )
        phase = np.outer(theta, np.arange(1, len(c) + 1))
        return (
            circle
            * (k["radius"] * (1 + np.cos(phase) @ c[:, 0] + np.sin(phase) @ c[:, 1]))[
                :, None
            ]
        )
    w, h = (k["side"],) * 2 if family == "square" else (k["width"], k["height"])
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    if family != "rounded_rectangle":
        return corners * [w / 2, h / 2]
    r = k["radius"]
    check(r < min(w, h) / 2, "corner radius must be less than both half dimensions")
    return np.vstack(
        [
            s * ([w / 2 - r, h / 2 - r]) + r * np.column_stack([np.cos(t), np.sin(t)])
            for i, s in enumerate(corners)
            for t in [np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, n // 4 + 1)]
        ]
    )


@dataclass(frozen=True)
class Geometry:
    family: str
    parameters: dict
    center: tuple = (0.3, 0.2)
    channel: tuple = (2.2, 0.41)
    rotation_deg: float = 0.0
    length: float = 0.1
    samples: int = 48
    units: str = "m"
    source: str = "analytic"
    lineage: str = ""
    parent: str = ""
    schema: str = "geometry/1"
    roles: dict = field(default_factory=lambda: ROLES.copy())

    def resolve(self):
        check(
            self.schema == "geometry/1" and self.units == "m" and self.roles == ROLES,
            "unsupported schema, units or roles",
        )
        check(
            all(isinstance(x, str) for x in [self.source, self.lineage, self.parent])
            and self.source.strip(),
            "missing source",
        )
        check(
            isinstance(self.family, str)
            and self.family in PARAMETERS
            and isinstance(self.parameters, dict)
            and set(self.parameters) == set(PARAMETERS[self.family].split()),
            "unknown family or parameter mismatch",
        )
        check(
            type(self.samples) is int
            and 12 <= self.samples <= 2048
            and not self.samples % 4,
            "samples must be a multiple of 4 in [12,2048]",
        )
        check(
            type(self.rotation_deg) in (float, int)
            and type(self.length) in (float, int)
            and np.asarray(self.channel).dtype.kind in "iuf"
            and np.asarray(self.center).dtype.kind in "iuf",
            "dimensions and placement must be real numbers",
        )
        box = np.array(self.channel, float)
        center = np.array(self.center, float)
        check(
            box.shape == center.shape == (2,)
            and np.all(box > 0)
            and self.length > 0
            and np.isfinite([*box, *center, self.rotation_deg, self.length]).all(),
            "invalid dimensions or placement",
        )
        k = self.parameters.copy()
        for key, value in k.items():
            if key in ("vertices", "coefficients"):
                check(
                    np.asarray(value).dtype.kind in "iuf",
                    "coordinates and coefficients must be real numbers",
                )
            elif key != "sides":
                check(
                    type(value) in (float, int) and np.isfinite(value) and value > 0,
                    "invalid " + key,
                )
                k[key] = float(value)
        local = _local(self.family, k, self.samples)
        if "vertices" in k:
            k["vertices"] = local.tolist()
            if self.family == "polyline":
                k["vertices"].append(k["vertices"][0])
        if "coefficients" in k:
            k["coefficients"] = np.asarray(k["coefficients"], float).tolist()
        angle = float(self.rotation_deg % 360)
        a = np.deg2rad(angle)
        rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        outline = canonical(center + local @ rotation)
        spec = asdict(self)
        spec.update(
            parameters=k,
            center=center.tolist(),
            channel=box.tolist(),
            rotation_deg=angle,
            length=float(self.length),
        )
        physical = {
            key: spec[key]
            for key in (
                "schema",
                "units",
                "channel",
                "center",
                "rotation_deg",
                "family",
                "parameters",
            )
        }
        gid = digest(physical)
        return dict(
            spec=spec,
            geometry_id=gid,
            definition=DEFINITIONS[self.family],
            outline=outline.tolist(),
            dimensions=np.ptp(outline, axis=0).tolist(),
            approximation_id=digest(["chords/1", box.tolist(), outline.tolist()]),
        )

    @classmethod
    def restore(cls, record):
        try:
            obj = cls(**record["spec"])
        except (TypeError, KeyError) as e:
            raise ValueError("missing or unsupported geometry metadata") from e
        check(
            encode(obj.resolve()) == encode(record),
            "geometry digest or outline mismatch",
        )
        return obj


def from_channel(case):
    """Preserve even a nonstandard historical sampled body as measured, without fitting."""
    opts = dict(
        center=tuple(case.center),
        channel=(case.length, case.height),
        length=case.scales[1],
        source="teacher.Channel/" + case.geometry_id,
        parent=case.geometry_id,
    )
    body = canonical(case.polygon())
    spec = case.spec["geometry"]
    if len(spec.get("cos_xy", [])) == len(spec.get("sin_xy", [])) == 1:
        (a, b), (c, d) = spec["cos_xy"][0], spec["sin_xy"][0]
        if (
            b == c == 0
            and min(a, d) > 0
            and 12 <= len(body) <= 2048
            and len(body) % 4 == 0
        ):
            candidate = Geometry("ellipse", dict(a=a, b=d), samples=len(body), **opts)
            if np.array_equal(body, candidate.resolve()["outline"]):
                return candidate
    sampled = Geometry("polygon", {"vertices": (body - case.center).tolist()}, **opts)
    check(
        np.array_equal(body, sampled.resolve()["outline"]),
        "adapter cannot preserve historical coordinates exactly",
    )
    return sampled


def from_dfg(case, mesh):
    """Map DFG's undirected exterior tags to fluid-left edges without changing any cell."""
    from dataclasses import replace

    from physgraph.fem.boundary import exterior_edges

    tags = {
        "left": "inlet",
        "right": "right",
        "bottom": "wall",
        "top": "wall",
        "cylinder": "obstacle",
    }
    check(set(mesh.boundary_edge_tags) == set(tags), "unexpected DFG boundary groups")
    lookup = {
        tuple(sorted(edge)): tags[tag]
        for edge, tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags, strict=True)
    }
    edges = exterior_edges(mesh)
    mapped = np.array([lookup[tuple(sorted(x))] for x in edges])
    body = np.unique(edges[mapped == "obstacle"])
    g = Geometry(
        "circle",
        dict(radius=case.radius),
        tuple(case.center),
        (case.length, case.height),
        length=2 * case.radius,
        samples=len(body),
        source="cylinder_flow_mesh",
        lineage=case.name,
    )
    x, y = (mesh.nodes[body] - case.center).T
    order = np.argsort(np.arctan2(y, x))
    check(
        np.array_equal(
            canonical(mesh.nodes[body[order]]), np.array(g.resolve()["outline"])
        ),
        "DFG contour differs from declared regular polygon",
    )
    return g, replace(mesh, boundary_edges=edges, boundary_edge_tags=mapped)
