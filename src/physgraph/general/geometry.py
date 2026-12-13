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
            self.family in PARAMETERS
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
            if key not in ("vertices", "coefficients", "sides"):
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
            outline=outline.tolist(),
            dimensions=np.ptp(outline, axis=0).tolist(),
            approximation_id=digest(["chords/1", box.tolist(), outline.tolist()]),
        )

    @classmethod
    def restore(cls, record):
        obj = cls(**record["spec"])
        check(
            encode(obj.resolve()) == encode(record),
            "geometry digest or outline mismatch",
        )
        return obj


def from_channel(case):
    """Preserve even a nonstandard historical sampled body as measured, without fitting."""
    return Geometry(
        "polygon",
        {"vertices": (case.polygon() - case.center).tolist()},
        tuple(case.center),
        (case.length, case.height),
        length=case.scales[1],
        source="teacher.Channel/" + case.geometry_id,
        parent=case.geometry_id,
    )
