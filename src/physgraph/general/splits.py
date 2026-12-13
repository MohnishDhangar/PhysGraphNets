"""Partition whole trajectories by transitive relatedness. No field frames are accepted."""

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

from .geometry import canonical, check, digest
from .validation import admit


@dataclass(frozen=True)
class Identity:
    trajectory: str
    geometry: str
    family: str
    mesh: str
    condition: str
    method: str
    resolution: float
    chain: str
    outline: tuple
    lineage: str = ""
    parent: str = ""
    symmetry: str = ""
    perturbation: str = ""
    repeat: str = ""
    predecessor: str = ""

    @classmethod
    def from_geometry(cls, g, **kwargs):
        admit(g)
        r = g.resolve()
        return cls(
            geometry=r["geometry_id"],
            family=g.family,
            outline=tuple(map(tuple, r["outline"])),
            parent=g.parent,
            lineage=g.lineage,
            **kwargs,
        )

    @classmethod
    def from_reference(cls, series, g, *, condition, method, resolution, **relations):
        """Bind a verified interval to its physical outline and original recovery chain.

        Operating conditions must be catalogued independently of geometry and
        numerical choices. A physical problem digest includes the body, so using
        it here would incorrectly label the same inflow as an unseen condition.
        """
        meta = series.meta
        record = g.resolve()
        check(
            meta["geometry_id"] == record["geometry_id"]
            and meta["approximation_id"] == record["approximation_id"]
            and meta["precision"] == "float64"
            and condition != meta["problem_id"],
            "incompatible reference, outline or operating condition",
        )
        return cls.from_geometry(
            g,
            trajectory=meta["trajectory_id"],
            mesh=meta["mesh_id"],
            chain=meta["run"]["recovery"]["chain"],
            condition=condition,
            method=method,
            resolution=resolution,
            **relations,
        )


MODES = (
    "geometry",
    "within_family",
    "outside_family",
    "unseen_mesh",
    "condition",
    "joint",
    "resolution",
    "method",
)
LABELS = ("train", "validation", "test")


def _signature(outline, n=128):
    p = canonical(outline)
    check(
        p.ndim == 2 and p.shape[1] == 2 and len(p) >= 3 and np.isfinite(p).all(),
        "require a shape witness",
    )
    z = p[:, 0] + 1j * p[:, 1]
    z = np.r_[z, z[0]]
    ds = np.abs(np.diff(z))
    check(ds.min() > 0, "repeated point in shape witness")
    x = np.interp(np.arange(n) * ds.sum() / n, np.r_[0, np.cumsum(ds)], z)
    x -= x.mean()
    x /= np.linalg.norm(x)
    return np.fft.fft(x), np.fft.fft(x[::-1].conjugate())


def shape_distance(first, second):
    """Minimum RMS after normalizing RMS radius, shift, pose and reflection."""
    peak = max(abs(np.fft.ifft(first[0] * s.conjugate())).max() for s in second)
    return float(np.sqrt(max(0.0, 2 - 2 * peak)))


def groups(records, mode="geometry", near=0.035):
    check(
        mode in MODES and 0 <= near < 1,
        "invalid evaluation mode or similarity tolerance",
    )
    rows = sorted(records, key=lambda r: r.trajectory)
    check(
        rows and len({r.trajectory for r in rows}) == len(rows),
        "empty or duplicate trajectory identity",
    )
    parent = {r.trajectory: r.trajectory for r in rows}
    signatures = {}
    geometry = {}
    meshes = {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    links = []

    def unite(a, b, reason):
        x, y = sorted([find(a), find(b)])
        if x != y:
            parent[y] = x
            links.append([a, b, reason])

    catalog = {}
    strict = mode in ("geometry", "within_family", "outside_family", "joint")
    for r in rows:
        check(
            all(
                isinstance(k, str) and k.strip()
                for k in [
                    r.trajectory,
                    r.geometry,
                    r.family,
                    r.mesh,
                    r.condition,
                    r.method,
                    r.chain,
                ]
            )
            and type(r.resolution) in (float, int)
            and 0 < r.resolution < np.inf
            and all(
                isinstance(k, str) and (not k or k.strip())
                for k in (
                    r.lineage,
                    r.parent,
                    r.symmetry,
                    r.perturbation,
                    r.repeat,
                    r.predecessor,
                )
            ),
            "incomplete trajectory identity",
        )
        check(
            geometry.setdefault(r.geometry, r.family) == r.family,
            "geometry maps to conflicting families",
        )
        metadata = (r.geometry, r.method, r.resolution)
        check(
            meshes.setdefault(r.mesh, metadata) == metadata,
            "same mesh has conflicting geometry, method or resolution",
        )
        # Collapse aliases and restart trees, even when intermediate parents are absent.
        tokens = [
            ("run", r.trajectory),
            ("run", r.predecessor),
            ("chain", r.chain),
            ("repeat", r.repeat),
            ("same_request", (r.geometry, r.mesh, r.condition)),
        ]
        if mode != "condition":
            tokens.append(("mesh", r.mesh))
        if strict:
            tokens.extend(
                [
                    ("shape", r.geometry),
                    ("shape", r.parent),
                    ("lineage", r.lineage),
                    ("symmetry", r.symmetry),
                    ("perturbation", r.perturbation),
                ]
            )
        if mode == "outside_family":
            tokens.append(("family", r.family))
        if mode in ("joint", "condition"):
            tokens.append(("condition", r.condition))
        if mode in ("method", "resolution"):
            tokens.append((mode, getattr(r, mode)))
        for kind, x in tokens:
            if x:
                unite(r.trajectory, catalog.setdefault((kind, x), r.trajectory), kind)
        token = digest(r.outline)
        if strict:
            unite(
                r.trajectory,
                catalog.setdefault(("outline", token), r.trajectory),
                "identical outline",
            )
        if token not in signatures:
            signatures[token] = (r.trajectory, _signature(r.outline))
    if strict:
        for (a, s), (b, t) in combinations(signatures.values(), 2):
            if find(a) != find(b) and shape_distance(s, t) <= near:
                unite(a, b, "near")
    result = {}
    for k in parent:
        result.setdefault(find(k), []).append(k)
    return list(result.values()), links


def audit(records, assignment, mode="geometry", near=0.035):
    rows = sorted(records, key=lambda r: r.trajectory)
    components, links = groups(rows, mode, near)
    check(
        set(assignment) == {r.trajectory for r in rows}
        and set(assignment.values()) <= set(LABELS),
        "unknown, missing or invalid partition",
    )
    violations = []
    for group in components:
        if len({assignment[t] for t in group}) != 1:
            violations.append(
                dict(reason="related trajectories cross partitions", members=group)
            )
    train = [r for r in rows if assignment[r.trajectory] == "train"]
    if not train:
        violations.append(dict(reason="no training group"))
    for r in rows:
        if assignment[r.trajectory] == "train":
            continue
        peers = [p for p in train if p.geometry == r.geometry]
        matches = [p for p in peers if p.condition == r.condition]
        if mode == "within_family":
            ok = any(p.family == r.family for p in train)
        elif mode == "condition":
            ok = any(p.mesh == r.mesh for p in peers)
        elif mode == "resolution":
            ok = any(p.method == r.method for p in matches) and r.resolution > max(
                p.resolution for p in matches
            )
        elif mode in ("method", "unseen_mesh"):
            ok = any(
                p.resolution == r.resolution
                and (mode == "method" or p.method == r.method)
                for p in matches
            )
        else:
            ok = True
        if not ok:
            violations.append(
                dict(
                    reason="missing matching training control", trajectory=r.trajectory
                )
            )
    return dict(
        passed=not violations, violations=violations, components=components, links=links
    )


def manifest(
    records,
    mode="geometry",
    *,
    near=0.035,
    seed="phase-c-1",
    assignment=None,
    ratios=(0.6, 0.2, 0.2),
):
    """Default allocation is illustrative. Reject impossible holdouts, never split a group."""
    rows = sorted(records, key=lambda r: r.trajectory)
    components, _ = groups(rows, mode, near)
    check(
        len(ratios) == 3
        and min(ratios) >= 0
        and ratios[0] > 0
        and np.isclose(sum(ratios), 1.0, rtol=0, atol=1e-12),
        "invalid target ratios",
    )
    if assignment is None:
        available = [label for label, r in zip(LABELS, ratios, strict=True) if r > 0]
        check(
            len(components) >= len(available),
            "too few independent groups for requested partitions",
        )
        rank = {r.trajectory: r.resolution for r in rows}
        ordered = sorted(
            components,
            key=lambda g: (
                min(rank[k] for k in g) if mode == "resolution" else -len(g),
                digest([seed, g]),
            ),
        )
        assignment = {}
        remaining = dict(zip(LABELS, np.array(ratios) * len(rows), strict=True))
        for i, group in enumerate(ordered):
            missing = [k for k in available if k not in assignment.values()]
            choices = missing if len(ordered) - i == len(missing) else available
            label = "train" if i == 0 else max(choices, key=remaining.get)
            assignment.update({t: label for t in group})
            remaining[label] -= len(group)
    result = audit(rows, assignment, mode, near)
    check(result["passed"], "invalid holdout " + str(result["violations"]))
    body = dict(
        schema="trajectory-split/1",
        mode=mode,
        seed=seed,
        near_rms=near,
        targets=list(ratios),
        records=[asdict(r) for r in rows],
        assignment=assignment,
        audit=result,
    )
    return body | dict(split_id=digest(body))


def verify_manifest(data, expected_id):
    """Rebuild relations and require a caller-held digest outside the manifest."""
    try:
        records = [Identity(**row) for row in data["records"]]
        rebuilt = manifest(
            records,
            data["mode"],
            near=data["near_rms"],
            seed=data["seed"],
            assignment=data["assignment"],
            ratios=data["targets"],
        )
    except (TypeError, KeyError) as exc:
        raise ValueError("incomplete partition record") from exc
    check(
        rebuilt["split_id"] == expected_id and digest(rebuilt) == digest(data),
        "split identity or audit mismatch",
    )
    return rebuilt["audit"]
