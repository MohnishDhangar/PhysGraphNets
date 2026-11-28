"""Native tagged Taylor–Hood state and whole-trajectory split contracts."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from physgraph.fem.boundary import exterior_edges
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.quality import mesh_quality

TAGS = ("left", "right", "bottom", "top", "cylinder")
DATUMS = ("zero_outlet", "mean_zero", "natural_traction")


def identity(parameters):
    return sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class FlowState:
    time: float
    velocity: np.ndarray
    pressure: np.ndarray | None
    pressure_datum: str


class FlowMeshSample:
    """SI metres/seconds/m/s/kinematic pressure, constant positive viscosity."""

    def __init__(self, mesh, *, physical_id, length, speed, viscosity, boundary_velocity):
        scales = np.array([length, speed, viscosity])
        if not physical_id or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("invalid physical identity or scales")
        self.quality = mesh_quality(mesh)
        self.space = taylor_hood_space(mesh)
        if mesh.boundary_edges is None or len(mesh.boundary_edges) != len(exterior_edges(mesh)):
            raise ValueError("require one tag per exterior edge")
        tags = set(mesh.boundary_edge_tags)
        if tags - set(TAGS) or set(boundary_velocity) != tags - {"right"} or "right" not in tags:
            raise ValueError("unsupported boundary tags or missing essential traces")
        self.physical_id, self.length, self.speed, self.viscosity = physical_id, length, speed, viscosity
        self.np, self.nu = len(mesh.nodes), len(self.space.points)
        self.boundary_velocity = dict(boundary_velocity)
        self.tag_mask = np.zeros((self.nu, len(TAGS)), dtype=bool)
        self.vertex_area = np.zeros(self.np)
        self.node_area = np.zeros(self.nu)
        xyz = mesh.nodes[mesh.triangles]
        a, b = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
        areas = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])/2
        np.add.at(self.vertex_area, mesh.triangles.ravel(), np.repeat(areas/3, 3))
        np.add.at(self.node_area, self.space.cells.ravel(), np.repeat(areas/6, 6))
        edges = np.unique(np.sort(mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        midpoint = {tuple(edge): self.np+i for i, edge in enumerate(edges)}
        for edge, tag in zip(mesh.boundary_edges, mesh.boundary_edge_tags, strict=True):
            i, j = sorted(edge)
            self.tag_mask[[i, j, midpoint[i, j]], TAGS.index(tag)] = True
        self.outlet = self.tag_mask[:self.np, TAGS.index("right")]
        self.fixed = np.any(self.tag_mask[:, [TAGS.index(tag) for tag in boundary_velocity]], axis=1)
        digest = sha256()
        for array in (mesh.nodes, mesh.triangles, mesh.boundary_edges, mesh.boundary_edge_tags, self.space.cells):
            digest.update(np.ascontiguousarray(array).tobytes())
        self.mesh_id = digest.hexdigest()

    def trace(self, time):
        values = np.zeros((self.nu, 2))
        assigned = np.zeros(self.nu, dtype=bool)
        for tag, function in self.boundary_velocity.items():
            mask = self.tag_mask[:, TAGS.index(tag)]
            trace = np.asarray(function(self.space.points[mask], time))
            if trace.shape != (mask.sum(), 2) or not np.isfinite(trace).all():
                raise ValueError("invalid boundary trace")
            shared = assigned[mask]
            if not np.array_equal(trace[shared], values[mask][shared]):
                raise ValueError("inconsistent prescribed corner velocity")
            values[mask] = trace
            assigned |= mask
        return values

    def validate(self, state):
        u, p = state.velocity, state.pressure
        if state.pressure_datum not in DATUMS or not np.isfinite(state.time) or state.time < 0:
            raise ValueError("invalid pressure convention or time")
        if u.shape != (self.nu, 2) or not np.isfinite(u).all():
            raise ValueError("invalid native P2 velocity")
        if p is None:
            if state.time != 0:
                raise ValueError("missing solved pressure")
            return
        if p.shape != (self.np,) or not np.isfinite(p).all():
            raise ValueError("invalid native P1 pressure")
        if state.time == 0:
            raise ValueError("initial pressure is unavailable in this contract")
        if state.pressure_datum == "zero_outlet" and np.max(abs(p[self.outlet])) > 1e-12:
            raise ValueError("pressure violates outlet datum")
        if state.pressure_datum == "mean_zero" and abs(self.vertex_area @ p)/self.vertex_area.sum() > 1e-12:
            raise ValueError("pressure violates mean-zero datum")


@dataclass(frozen=True)
class FlowTrajectory:
    mesh: FlowMeshSample
    frames: tuple[FlowState, ...]
    source_sha256: str

    def __post_init__(self):
        if len(self.frames) < 2 or not all(a.time < b.time for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("trajectory requires increasing physical times")
        datum = self.frames[0].pressure_datum
        for state in self.frames:
            self.mesh.validate(state)
            if state.pressure_datum != datum:
                raise ValueError("pressure convention changed inside trajectory")


def split_manifest(train, validation, remesh=(), test=()):
    """Remesh is a transfer diagnostic sharing a training identity on a new mesh."""
    groups = dict(train=train, validation=validation, known_geometry_remesh=remesh, held_out=test)
    ids = {name: {t.mesh.physical_id for t in trajectories} for name, trajectories in groups.items()}
    if not train or not validation or any(ids[a] & ids[b] for a, b in
            (("train", "validation"), ("train", "held_out"), ("validation", "held_out"))):
        raise ValueError("require disjoint nonempty training and validation identities and isolated holdout")
    train_meshes = {(t.mesh.physical_id, t.mesh.mesh_id) for t in train}
    if not ids["known_geometry_remesh"] <= ids["train"] or any(
            (t.mesh.physical_id, t.mesh.mesh_id) in train_meshes for t in remesh):
        raise ValueError("remesh must use a new mesh of a training geometry")
    manifest = {name: [dict(physical_id=t.mesh.physical_id, mesh_id=t.mesh.mesh_id,
                            source_sha256=t.source_sha256, times=[s.time for s in t.frames],
                            pressure_times=[s.time for s in t.frames if s.pressure is not None],
                            pressure_datum=t.frames[0].pressure_datum)
                       for t in trajectories] for name, trajectories in groups.items()}
    return dict(schema=1, units="SI_kinematic", groups=manifest, sha256=identity(manifest))
