"""Generate trusted .geo text only. The mesher runs out of process."""

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.foundation.geometry import import_linear
from physgraph.foundation.records import digest as file_hash

from .geometry import ROLES, Geometry, check, digest
from .validation import Admission, admit


@dataclass(frozen=True)
class Recipe:
    """Relative sizes in units of max(projected height, 0.4 streamwise width)."""

    algorithm: int = 6
    wall: float = 0.095
    boundary: float = 0.115
    far: float = 0.68
    wake: float = 0.22
    corner: float = 0.065
    turn_deg: float = 22.0
    smooth: int = 3
    gap_cells: int = 5
    wake_heights: float = 7.0
    inlet_direction: tuple = (1.0, 0.0)
    speed: float = 1.0
    duration: float = 8.0
    preserve_chords: bool = False
    subdivide: int = 1

    def validate(self):
        check(
            tuple(self.inlet_direction) == (1.0, 0.0), "only +x channel flow supported"
        )
        check(
            type(self.algorithm) is int
            and self.algorithm in (5, 6)
            and type(self.smooth) is int
            and 0 <= self.smooth <= 20
            and type(self.gap_cells) is int
            and 1 <= self.gap_cells <= 64
            and type(self.preserve_chords) is bool
            and type(self.subdivide) is int
            and 1 <= self.subdivide <= 32,
            "invalid algorithm, smoothing or boundary policy",
        )
        sizes = [
            self.wall,
            self.boundary,
            self.far,
            self.wake,
            self.corner,
            self.wake_heights,
            self.speed,
            self.duration,
            self.turn_deg,
        ]
        check(
            all(type(x) in (int, float) and 0 < x < np.inf for x in sizes)
            and self.turn_deg < 180
            and max(sizes[:2] + sizes[3:5]) <= self.far,
            "invalid sizes, turn threshold or wake conditions",
        )


@dataclass(frozen=True)
class Plan:
    """Minimal read-only case adapter for the frozen 2.2 importer."""

    geometry: dict
    descriptors: dict
    recipe: dict
    sizes: dict
    boundary: np.ndarray
    corners: np.ndarray

    @property
    def spec(self):
        return self.geometry["spec"]

    @property
    def length(self):
        return self.spec["channel"][0]

    @property
    def height(self):
        return self.spec["channel"][1]

    def polygon(self):
        return self.boundary

    def record(self):
        return dict(
            geometry=self.geometry,
            descriptors=self.descriptors,
            recipe=self.recipe,
            sizes=self.sizes,
            boundary_nodes=len(self.boundary),
            boundary_id=digest(self.boundary.tolist()),
            corner_indices=self.corners.tolist(),
        )


def plan(g: Geometry, r=Recipe(), policy=Admission()):
    r.validate()
    d = admit(g, policy)
    record = g.resolve()
    p = np.array(record["outline"])
    (_, y0), (x1, y1) = d["bbox"]
    w, h = d["dimensions"]
    scale = max(h, 0.4 * w)
    wall = min(scale * r.wall, d["minimum_passage"] / r.gap_cells)
    boundary = min(r.boundary * scale, d["minimum_passage"] / r.gap_cells)
    wake_box = [
        x1,
        min(g.channel[0], x1 + h * r.wake_heights, x1 + r.speed * r.duration),
        max(0.0, y0 - 0.5 * h),
        min(g.channel[1], y1 + 0.5 * h),
    ]
    sizes = dict(
        wall=wall,
        far=r.far * scale,
        wake=r.wake * scale,
        corner=min(wall, r.corner * scale),
        transition=scale,
        box=wake_box,
        boundary=boundary,
    )
    # Reject requests outside the small offline working envelope before allocating.
    check(
        np.prod(g.channel) / sizes["far"] ** 2 < 100000
        and scale / min(wall, sizes["corner"], sizes["wake"]) < 300
        and (wake_box[1] - wake_box[0])
        * (wake_box[3] - wake_box[2])
        / sizes["wake"] ** 2
        < 100000
        and d["perimeter"] / boundary < 4096,
        "meshing budget exceeded, review clearances and sizes",
    )
    edge = np.roll(p, -1, axis=0) - p
    counts = np.ceil(np.linalg.norm(edge, axis=1) / boundary).astype(int)
    if r.preserve_chords:
        counts[:] = 1
    counts *= r.subdivide
    check(counts.sum() <= 4096, "too many boundary nodes")
    ring = np.vstack(
        [
            a + np.arange(n)[:, None] / n * e
            for a, e, n in zip(p, edge, counts, strict=True)
        ]
    )
    sharp = abs(np.asarray(d["angles_deg"]) - 180) >= r.turn_deg
    indices = (np.cumsum(counts) - counts)[sharp]
    return Plan(record, d, asdict(r), sizes, ring, indices)


def script(case: Plan):
    r, h = case.recipe, case.sizes
    x, y = case.length, case.height
    points = np.vstack(([[0, 0], [x, 0], [x, y], [0, y]], case.boundary[::-1]))
    n = len(points)
    sides = ",".join(map(str, range(5, n + 1)))
    out = [
        "Mesh.MshFileVersion=2.2;",
        "Mesh.Binary=0;",
        "Mesh.ElementOrder=1;",
        "Mesh.MeshSizeExtendFromBoundary=0;",
        "Mesh.MeshSizeFromPoints=0;",
        "Mesh.MeshSizeFromCurvature=0;",
        f"Mesh.Algorithm={r['algorithm']};",
        f"Mesh.Smoothing={r['smooth']};",
    ]
    out.extend(
        f"Point({i})={{{a:.17g},{b:.17g},0}};" for i, (a, b) in enumerate(points, 1)
    )
    for i in range(1, n + 1):
        j = 1 if i == 4 else 5 if i == n else i + 1
        out.append(f"Line({i})={{{i},{j}}};")
    groups = dict(inlet="4", outlet="2", wall="1,3", obstacle=sides)
    out.extend(
        f'Physical Curve("{name}")={{{groups[role]}}};' for name, role in ROLES.items()
    )
    out += [
        "Curve Loop(1)={1,2,3,4};",
        f"Curve Loop(2)={{{sides}}};",
        "Plane Surface(1)={1,2};",
        'Physical Surface("fluid")={1};',
        f"Transfinite Curve {{{sides}}}=2;",
    ]
    scale = h["transition"]

    def distance(i, entities, small, start, end):
        out.extend(
            [
                f"Field[{i}]=Distance;",
                f"Field[{i}].{entities};",
                f"Field[{i + 1}]=Threshold;",
                f"Field[{i + 1}].InField={i};",
                f"Field[{i + 1}].SizeMin={small};",
                f"Field[{i + 1}].SizeMax={h['far']};",
                f"Field[{i + 1}].DistMin={start};",
                f"Field[{i + 1}].DistMax={end};",
            ]
        )

    distance(1, f"CurvesList={{{sides}}}", h["wall"], 0.1 * scale, 2 * scale)
    out += [
        "Field[1].Sampling=20;",
        "Field[3]=Box;",
        f"Field[3].VIn={h['wake']};",
        f"Field[3].VOut={h['far']};",
        f"Field[3].Thickness={scale};",
    ]
    out.extend(
        f"Field[3].{key}={v};"
        for key, v in zip(("XMin", "XMax", "YMin", "YMax"), h["box"], strict=True)
    )
    fields = "2,3"
    if len(case.corners):
        sharp = ",".join(map(str, n - case.corners))
        distance(4, f"PointsList={{{sharp}}}", h["corner"], 0.06 * scale, 0.8 * scale)
        fields += ",5"
    out += [
        "Field[6]=Min;",
        f"Field[6].FieldsList={{{fields}}};",
        "Background Field=6;",
    ]
    return "\n".join(out) + "\n"


def read(case: Plan, path):
    path = Path(path)
    check(0 < path.stat().st_size <= 64 * 2**20, "empty or over-budget MSH file")
    with path.open("rb") as f:
        check(
            f.readline(64).strip() == b"$MeshFormat"
            and f.readline(64).strip() == b"2.2 0 8",
            "only ASCII MSH 2.2 0 8 with affine triangles is admitted",
        )
    try:
        mesh, quality, _ = import_linear(case, path)
    except (IndexError, KeyError, UnicodeError, OverflowError) as e:
        raise ValueError("malformed MSH 2.2 data or non-ASCII bytes") from e
    return mesh, quality


def generate(case: Plan, directory, tool="gmsh", timeout=60, reserve=25_000_000_000):
    executable = shutil.which(tool)
    if not executable:
        raise FileNotFoundError("provide an external executable Gmsh path")
    exe = Path(executable).absolute()
    env = dict(
        os.environ,
        PATH=str(exe.parent) + os.pathsep + os.environ["PATH"],
        PYTHONDONTWRITEBYTECODE="1",
    )
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=False)
    check(
        shutil.disk_usage(target).free > reserve + 32_000_000,
        "insufficient space for meshing and reserve",
    )
    geo = target / "mesh.geo"
    msh = target / "mesh.msh"
    geo.write_text(script(case), encoding="ascii")

    def run(*args):
        try:
            proc = subprocess.run(
                [str(exe), *args],
                cwd=target,
                env=env,
                capture_output=True,
                check=False,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Gmsh timeout") from e
        log = proc.stdout + proc.stderr
        if proc.returncode != 0 or "Error" in log:
            raise RuntimeError("Gmsh failed " + log[-800:])
        return log.strip()

    version = run("--version")
    start = perf_counter()
    log = run("mesh.geo", "-2", "-nt", "1", "-v", "2", "-o", "mesh.msh")
    elapsed = perf_counter() - start
    check(msh.is_file(), "Gmsh returned without a mesh")
    return dict(
        version=version,
        seconds=elapsed,
        mesh_sha256=file_hash(msh),
        geo_sha256=file_hash(geo),
        warnings=log[-500:],
    )


def motion_control(mesh, region, fraction=0.32):
    """One relaxed Laplacian sweep, confined to a chosen set of free nodes."""
    from dataclasses import replace

    from physgraph.experiments.stage3b.geometry import signed_areas

    check(0 < fraction <= 0.5, "invalid relaxation")
    check(region in ("interior", "body"), "unknown motion region")
    body = mesh.boundary_edges[mesh.boundary_edge_tags == "obstacle"]
    t = mesh.triangles
    adjacent = np.zeros_like(mesh.boundary)
    adjacent[t[np.isin(t, body).any(axis=1)]] = True
    locked = mesh.boundary | (adjacent if region == "interior" else ~adjacent)
    x = mesh.nodes
    edges = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    i, j = np.vstack((edges, edges[:, ::-1])).T
    mean = (
        np.column_stack([np.bincount(i, weights=c[j]) for c in x.T])
        / np.bincount(i)[:, None]
    )
    moved = x.copy()
    moved[~locked] += fraction * (mean - x)[~locked]
    candidate = replace(mesh, nodes=moved)
    signed_areas(candidate)
    return candidate
