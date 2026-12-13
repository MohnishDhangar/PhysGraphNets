"""Versioned, immutable, framework-free native Taylor-Hood products."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from physgraph.core.types import Mesh2D
from physgraph.fem.stokes import taylor_hood_space
from physgraph.foundation.mixed import pack, topology, unpack

from .geometry import Geometry, check, digest, encode
from .quality import check_boundary, mesh_id
from .records import array, inspect, key, seal, stage, write_json

UNITS = dict(length="m", time="s", velocity="m/s", pressure="m2/s2", force="N/m")
RESERVE = 25_000_000_000
MESH_SCHEMA = "native-topology/1"
REF_SCHEMA = "native-trajectory/1"
REF_FILES = {"fields.npy", "clock.npy", "diagnostics.json"}
KINDS = {
    "NOT_TESTED",
    "FAILED",
    "BLOCKED",
    "INCONCLUSIVE",
    "QUALIFIED_LOOSE",
    "QUALIFIED_STRICT",
}


def _native(mesh, g):
    check_boundary(mesh, g)
    # Old graph builder also emitted case-specific scales and clocks. Keep these
    # exclusively in the trajectory contract for a reusable static graph.
    d = SimpleNamespace(
        mesh=mesh,
        space=taylor_hood_space(mesh),
        case=SimpleNamespace(scales=(), dt=None, cadence=None),
    )
    graph = topology(d)
    for name in ("dt", "scales", "output_dt"):
        del graph[name]
    graph.update(pressure_cells=mesh.triangles, boundary_tags=mesh.boundary_edge_tags)
    return graph


def static(root, mesh, g, reserve=RESERVE):
    """Store exactly one graph per numbered mesh. Reuse only after rebuilding it."""
    graph = _native(mesh, g)
    check(mesh.nodes.dtype == np.float64, "require FP64 mesh vertices")
    mid = mesh_id(mesh)
    path = Path(root) / "meshes" / mid
    data = dict(
        schema=MESH_SCHEMA, mesh_id=mid, geometry=g.resolve(), basis="affine-P2-P1"
    )
    if path.exists():
        pin = digest(json.loads((path / "manifest.json").read_bytes()))
        _, record = _open_mesh(path, pin)
        check(
            encode(record["geometry"]) == encode(data["geometry"]),
            "conflicting geometry for mesh identity",
        )
    else:
        with stage(path, sum(a.nbytes for a in graph.values()), reserve) as folder:
            np.savez_compressed(folder / "graph.npz", **graph)
            pin = seal(folder, data)
            _open_mesh(folder, pin)
    return dict(mesh_id=mid, static_id=pin)


def _open_mesh(path, pin):
    record = inspect(path, pin, MESH_SCHEMA, {"graph.npz"})
    g = Geometry.restore(record["geometry"])
    with np.load(path / "graph.npz", allow_pickle=False) as f:
        check(len(f.files) == len(set(f.files)), "duplicate graph members")
        stored = {k: f[k] for k in f.files}
    try:
        mask = np.zeros(len(stored["vertices"]), bool)
        mask[stored["boundary"]] = True
        mesh = Mesh2D(
            stored["vertices"],
            stored["triangles"],
            mask,
            stored["boundary"],
            stored["boundary_tags"],
        )
    except (IndexError, KeyError) as e:
        raise ValueError("missing or invalid static topology") from e
    expected = _native(mesh, g)
    check(
        record["basis"] == "affine-P2-P1"
        and mesh.nodes.dtype == np.float64
        and mesh_id(mesh) == record["mesh_id"]
        and stored.keys() == expected.keys()
        and all(
            stored[k].dtype == a.dtype and np.array_equal(a, stored[k])
            for k, a in expected.items()
        ),
        "corrupt mesh identity, normals, weights or DOF maps",
    )
    return stored, record


@dataclass(frozen=True)
class Run:
    physics: dict
    solver: dict
    dt: float
    output_dt: float
    frames: int
    provenance: dict
    eligibility: dict
    recovery: dict
    first_step: int | None = None

    def steps(self):
        check(
            type(self.frames) is int
            and 0 < self.frames <= 10**7
            and all(
                type(x) in (int, float) and 0 < x < np.inf
                for x in [self.dt, self.output_dt]
            ),
            "invalid cadence or frame count",
        )
        ratio = self.output_dt / self.dt
        check(
            np.isfinite(ratio) and ratio >= 1 and abs(ratio - round(ratio)) <= 1.0e-10,
            "outputs must align to integration steps",
        )
        stride = round(ratio)
        first = stride if self.first_step is None else self.first_step
        check(
            type(first) is int
            and first >= 1
            and first + (self.frames - 1) * stride < 2**53
            and stride < 2**53,
            "invalid clock origin or range",
        )
        steps = first + stride * np.arange(self.frames, dtype=np.int64)
        times = steps * self.dt
        check(
            np.isfinite(times).all() and np.all(np.diff(times) > 0),
            "unresolvable physical timestamps",
        )
        return steps

    def validate(self):
        p = self.physics
        check(
            isinstance(p, dict)
            and set(p)
            == {
                "units",
                "boundary",
                "initial",
                "forcing",
                "density",
                "viscosity",
                "scales",
                "pressure_datum",
                "equation",
                "loads",
            },
            "missing or unsupported physical metadata",
        )
        check(
            p["units"] == UNITS
            and p["pressure_datum"] == "natural"
            and p["equation"] == "incompressible-laplacian",
            "unrecognized units, PDE or pressure datum",
        )
        check(
            isinstance(p["boundary"], dict)
            and set(p["boundary"]) == {"inlet", "outlet", "wall", "obstacle"}
            and all(p["boundary"].values())
            and p["initial"]
            and p["forcing"]
            and p["loads"],
            "incomplete boundary, load, initial or source data",
        )
        check(
            isinstance(p["scales"], dict)
            and set(p["scales"]) == {"length", "velocity"}
            and all(
                type(x) in (float, int) and 0 < x < np.inf
                for x in (p["density"], p["viscosity"], *p["scales"].values())
            ),
            "invalid scales or fluid properties",
        )
        loads = p["loads"]
        check(
            isinstance(loads, dict)
            and loads.get("estimator") == "body_laplacian_conormal"
            and loads.get("moment") == "counterclockwise"
            and all(loads.get(k, v) == v for k, v in p["scales"].items()),
            "unknown load convention or inconsistent scales",
        )
        axes = np.asarray([loads.get(k) for k in ("drag", "lift", "origin")])
        check(
            axes.shape == (3, 2)
            and axes.dtype.kind in "iuf"
            and np.isfinite(axes).all()
            and np.allclose(axes[:2] @ axes[:2].T, np.eye(2), atol=1e-12, rtol=0),
            "require finite force origin and orthonormal load axes",
        )
        for record, required in [
            (self.solver, ("method", "source_id", "versions", "options")),
            (self.provenance, ("run_id", "revision", "source_id", "origin")),
            (self.recovery, ("chain", "mode")),
        ]:
            check(
                isinstance(record, dict) and all(record.get(k) for k in required),
                "missing solver, source or recovery metadata",
            )
        check(
            self.solver.get("precision") == "float64"
            and self.provenance.get("kind") == "native-fp64"
            and self.recovery["mode"] in ("rest", "continuation", "restart"),
            "invalid reference or recovery kind",
        )
        check(
            isinstance(self.solver["versions"], dict)
            and isinstance(self.solver["options"], dict),
            "solver versions and options must be objects",
        )
        key(self.solver["source_id"])
        key(self.provenance["source_id"])
        key(self.provenance.get("mesh_id"))
        for token in (
            self.solver["method"],
            self.recovery["chain"],
            self.provenance["origin"],
            self.provenance["revision"],
            self.provenance["run_id"],
        ):
            check(isinstance(token, str) and token.strip(), "invalid identity label")
        config = self.solver["options"].get("configuration", {})
        check(
            isinstance(config, dict)
            and all(
                config.get(k, v) == v
                for k, v in (
                    ("dt", self.dt),
                    ("output_dt", self.output_dt),
                    ("pressure_datum", p["pressure_datum"]),
                    ("integrator", self.solver["method"]),
                )
            ),
            "solver configuration conflicts with the run contract",
        )
        if self.recovery["mode"] != "rest":
            key(self.recovery.get("parent_checkpoint"))
        else:
            check(
                self.recovery.get("parent_checkpoint") is None,
                "a rest start cannot reuse a checkpoint",
            )
        check(
            isinstance(self.eligibility, dict)
            and self.eligibility
            and all(
                isinstance(v, str) and v in KINDS for v in self.eligibility.values()
            )
            and self.eligibility.get("training", "BLOCKED") == "BLOCKED",
            "missing or unrecognized numerical eligibility",
        )
        encode(asdict(self))
        self.steps()


def contract(run, static_record, pin):
    run.validate()
    check(
        run.provenance.get("mesh_id") == static_record["mesh_id"],
        "source and mesh mismatch",
    )
    geometry = static_record["geometry"]
    pid = digest(["physical/1", geometry["geometry_id"], run.physics])
    solver_id = digest(["solver/1", run.solver, run.dt])
    trajectory = digest(
        [
            "trajectory/1",
            pid,
            geometry["approximation_id"],
            static_record["mesh_id"],
            solver_id,
            run.provenance,
            run.recovery,
            run.first_step,
            run.output_dt,
            run.frames,
        ]
    )
    return dict(
        schema=REF_SCHEMA,
        geometry_id=geometry["geometry_id"],
        approximation_id=geometry["approximation_id"],
        problem_id=pid,
        solver_id=solver_id,
        mesh_id=static_record["mesh_id"],
        static_id=pin,
        trajectory_id=trajectory,
        run=asdict(run),
        precision="float64",
        restart=False,
        training_eligible=False,
    )


@dataclass(frozen=True)
class Series:
    meta: dict
    graph: dict
    fields: np.memmap
    times: np.memmap
    diagnostics: list
    reference_id: str

    def frame(self, i):
        return unpack(self.graph, self.fields[i])

    def interval(self, start, stop):
        """Half-open physical-time interval, returned without copying."""
        check(np.isfinite([start, stop]).all() and stop >= start, "invalid interval")
        a, b = np.searchsorted(self.times, [start, stop])
        return self.times[a:b], self.fields[a:b]


def _load(folder, pin, graph, record, static_id):
    meta = inspect(folder, pin, REF_SCHEMA, REF_FILES)
    try:
        run = Run(**meta["run"])
    except (TypeError, KeyError) as e:
        raise ValueError("incomplete run metadata") from e
    check(
        encode(meta)
        == encode(contract(run, record, static_id) | dict(files=meta["files"])),
        "reference identity mismatch",
    )
    n = run.frames
    size = 2 * len(graph["velocity_points"]) + len(graph["vertices"])
    fields = array(folder / "fields.npy", (n, size), np.float64)
    times = array(folder / "clock.npy", (n,), np.float64)
    steps = run.steps()
    check(np.array_equal(times, steps * run.dt), "physical clock mismatch")
    diagnostics = json.loads((folder / "diagnostics.json").read_bytes())
    check(
        isinstance(diagnostics, list) and len(diagnostics) == n,
        "incomplete solver diagnostics",
    )
    for step, row, diag in zip(steps, fields, diagnostics, strict=True):
        unpack(graph, row)
        check(
            isinstance(diag, dict)
            and diag.get("step") == step
            and diag.get("time") == step * run.dt
            and isinstance(diag.get("metrics"), dict)
            and diag["metrics"],
            "diagnostic clock or metrics missing",
        )
        encode(diag)
    return Series(meta, graph, fields, times, diagnostics, pin)


def open_reference(root, trajectory_id, reference_id):
    root = Path(root)
    folder = root / "references" / key(trajectory_id)
    meta = json.loads((folder / "manifest.json").read_bytes())
    check(
        digest(meta) == key(reference_id) and meta["trajectory_id"] == trajectory_id,
        "untrusted reference",
    )
    pin = key(meta["static_id"])
    graph, record = _open_mesh(root / "meshes" / key(meta["mesh_id"]), pin)
    return _load(folder, reference_id, graph, record, pin)


def export(root, link, run, frames, reserve=RESERVE):
    """frames is a stream of (step,time_s,velocity,pressure,solver_metrics)."""
    root = Path(root)
    pin = key(link["static_id"])
    graph, record = _open_mesh(root / "meshes" / key(link["mesh_id"]), pin)
    check(link["mesh_id"] == record["mesh_id"], "mesh identity conflict")
    meta = contract(run, record, pin)
    folder = root / "references" / meta["trajectory_id"]
    size = 2 * len(graph["velocity_points"]) + len(graph["vertices"])
    steps = run.steps()
    with stage(folder, run.frames * (size * 8 + 4096), reserve) as out:
        diagnostics = []
        data = np.lib.format.open_memmap(
            out / "fields.npy", mode="w+", dtype=np.float64, shape=(run.frames, size)
        )
        for i, (step, frame) in enumerate(zip(steps, frames, strict=True)):
            idx, time, u, p, metrics = frame
            check(
                idx == step
                and time == step * run.dt
                and isinstance(metrics, dict)
                and metrics,
                "missing metrics, duplicate step or off-clock field",
            )
            row = pack(graph, u, p)
            data[i] = row
            check(data[i].tobytes() == row.tobytes(), "field write mismatch")
            diagnostics.append(dict(step=int(idx), time=float(time), metrics=metrics))
        data.flush()
        del data
        np.save(out / "clock.npy", steps * run.dt, allow_pickle=False)
        write_json(out / "diagnostics.json", diagnostics)
        ref = seal(out, meta)
        _load(out, ref, graph, record, pin)
    return dict(trajectory_id=meta["trajectory_id"], reference_id=ref)


def derived(root, receipt, reserve=RESERVE):
    """Disposable diagnostic cache. Never a restart state or an admitted reference."""
    series = open_reference(root, **receipt)
    target = Path(root) / "derived" / series.reference_id
    with stage(target, series.fields.nbytes // 2, reserve) as out:
        data = np.lib.format.open_memmap(
            out / "fp32.npy", mode="w+", dtype=np.float32, shape=series.fields.shape
        )
        for a, b in zip(series.fields, data, strict=True):
            b[:] = a
            check(np.isfinite(b).all(), "FP32 overflow")
        data.flush()
        del data
        return seal(
            out,
            dict(
                schema="diagnostic-cache/1",
                reference_id=series.reference_id,
                precision="float32",
                restart=False,
                conservation=False,
                training_eligible=False,
            ),
        )
