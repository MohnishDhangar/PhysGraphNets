"""Check stored native fields by inserting exact data into the unmodified weak operators."""

import json
import os
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.stokes_boundary import stokes_facets
from physgraph.general import temporal
from physgraph.general.dataset import UNITS, Run, export, open_reference, static
from physgraph.general.fixtures import geometries
from physgraph.general.geometry import digest
from physgraph.general.meshing import generate, plan, read
from physgraph.general.records import sha
from physgraph.teacher.diagnostics import Diagnostics

TOOL = os.getenv("GMSH", "gmsh")


def synthetic_run(shape, mesh_id, dt):
    """Metadata for analytical samples. No calls to time evolution."""
    source = sha(Path(temporal.__file__))
    record = digest([source, mesh_id, dt])
    return Run(
        physics={
            "units": UNITS,
            "density": 1.0,
            "viscosity": temporal.BASE.viscosity,
            "equation": "incompressible-laplacian",
            "pressure_datum": "natural",
            "initial": "rest",
            "forcing": "temporal.forcing",
            "boundary": {
                "wall": "temporal.velocity",
                "obstacle": "temporal.velocity",
                "inlet": "temporal.velocity",
                "outlet": "temporal.traction",
            },
            "scales": {"length": shape.length, "velocity": 1.0},
            "loads": {
                "origin": list(shape.center),
                "drag": [1.0, 0.0],
                "lift": [0.0, 1.0],
                "estimator": "body_laplacian_conormal",
                "moment": "counterclockwise",
            },
        },
        solver={
            "method": "exact-time-linear",
            "precision": "float64",
            "source_id": source,
            "options": {"insertion": "BE/BDF2"},
            "versions": {"numpy": np.__version__},
        },
        provenance={
            "run_id": record,
            "revision": source,
            "source_id": source,
            "kind": "native-fp64",
            "origin": "synthetic polynomial control",
            "mesh_id": mesh_id,
        },
        eligibility={"training": "BLOCKED", "CFD": "NOT_TESTED"},
        recovery={"mode": "rest", "chain": record},
        dt=dt,
        output_dt=dt,
        frames=2,
    )


def check_round_trip(root, mesh, shape, dt):
    link = static(root, mesh, shape, reserve=0)
    run = synthetic_run(shape, link["mesh_id"], dt)
    scale = shape.length / 2
    space = taylor_hood_space(mesh)
    case = SimpleNamespace(
        viscosity=temporal.BASE.viscosity,
        density=1.0,
        force_scale=scale,
        scales=(1.0, shape.length),
        spec=run.physics,
        boundary_velocity={k: temporal.velocity for k in ("wall", "inlet", "obstacle")},
    )
    diag = Diagnostics(space, case)

    def samples():
        for step in (1, 2):
            t = step * dt
            u = temporal.velocity(space.points, t)
            p = temporal.pressure(mesh.nodes, t)
            yield step, t, u, p, diag.evaluate(u, p, t)

    receipt = export(root, link, run, samples(), reserve=0)
    series = open_reference(root, **receipt)
    np.testing.assert_array_equal(series.graph["velocity_cells"], space.cells)
    np.testing.assert_array_equal(series.graph["pressure_cells"], mesh.triangles)
    ops = diag.ops
    fixed = np.zeros(ops.nv, bool)
    fixed[diag.fixed] = True
    free = ~np.tile(fixed, 2)
    facets = stokes_facets(mesh)
    fp, fv, moment = temporal.BASE.loads(
        shape.resolve()["outline"], np.asarray(shape.center)
    )
    previous = np.zeros_like(space.points)
    errors = {}
    for i, t in enumerate(series.times):
        u, p = series.frame(i)
        assert u.tobytes() == temporal.velocity(space.points, t).tobytes()
        assert p.tobytes() == temporal.pressure(mesh.nodes, t).tobytes()
        # BE on startup. BDF2 uses the true rest state at step zero.
        derivative = (
            (u - previous) / dt if i == 0 else (3 * u - 4 * previous) / (2 * dt)
        )
        x = u.T.ravel()
        momentum = (
            ops.mass @ derivative.T.ravel()
            + ops.viscous @ x
            + ops.convection(x)
            + ops.divergence.T @ p
            - ops.volume_load(partial(temporal.forcing, time=t))
            - ops.traction_load(facets, {"right": partial(temporal.traction, time=t)})
        )
        d = diag.evaluate(u, p, t)
        parts = diag.load_components(u, p)
        assert d == series.diagnostics[i]["metrics"]
        checks = {
            "momentum": np.max(np.abs(momentum[free])),
            "pressure": np.max(
                abs(
                    np.array([parts["pressure_drag"], parts["pressure_lift"]])
                    - t * fp / scale
                )
            ),
            "viscous": np.max(
                abs(
                    np.array([parts["viscous_drag"], parts["viscous_lift"]])
                    - t * fv / scale
                )
            ),
            "moment": abs(d["moment"] - t * moment / (scale * shape.length)),
            "trace": d["trace"],
            "weak": d["weak_divergence"],
            "flux": abs(d["signed_net_flux"]),
        }
        for key, value in checks.items():
            assert np.isfinite(value) and value < 1e-10
            errors[key] = max(float(value), errors.get(key, 0.0))
        previous = u
    return {
        "mesh_id": link["mesh_id"],
        "triangles": len(mesh.triangles),
        "dt_s": dt,
        "max_abs": errors,
        "receipt": receipt,
    }


@pytest.mark.skipif(not shutil.which(TOOL), reason="requires isolated external Gmsh")
@pytest.mark.parametrize("name", geometries())
def test_manufactured_pipeline(name, tmp_path, record_property):
    shape = geometries()[name]
    case = plan(shape)
    folder = tmp_path / "mesh"
    generate(case, folder, TOOL, reserve=0)
    mesh, _ = read(case, folder / "mesh.msh")
    results = [check_round_trip(tmp_path, mesh, shape, dt) for dt in (0.0025, 0.003125)]
    assert len(list((tmp_path / "meshes").iterdir())) == 1
    assert (
        results[0]["receipt"]["trajectory_id"] != results[1]["receipt"]["trajectory_id"]
    )
    record_property("control", json.dumps({name: results}, sort_keys=True))


def test_source_by_finite_differences():
    # Cross-check the forcing independently of Control.gradient and Control.lap.
    x = np.array([[0.13, 0.18], [0.8, 0.35], [2.0, 0.1]])
    t, h = 0.37, 1e-3
    u = temporal.velocity(x, t)
    rhs = (temporal.velocity(x, t + h) - temporal.velocity(x, t - h)) / (2 * h)
    for j, dx in enumerate(np.eye(2) * h):
        plus, minus = temporal.velocity(x + dx, t), temporal.velocity(x - dx, t)
        rhs += u[:, j, None] * (plus - minus) / (2 * h)
        rhs -= temporal.BASE.viscosity * (plus - 2 * u + minus) / h**2
        rhs[:, j] += (temporal.pressure(x + dx, t) - temporal.pressure(x - dx, t)) / (
            2 * h
        )
    np.testing.assert_allclose(rhs, temporal.forcing(x, t), rtol=0, atol=1e-9)
