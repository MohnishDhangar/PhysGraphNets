import json
from dataclasses import replace

import numpy as np
import pytest

from physgraph.general.dataset import (
    UNITS,
    Run,
    derived,
    export,
    open_reference,
    static,
)
from physgraph.general.geometry import Geometry, digest, encode
from physgraph.general.history import preserve, verify_history
from physgraph.general.records import sha


@pytest.fixture
def example(square, tmp_path):
    m, g = square
    link = static(tmp_path, m, Geometry.restore(g.geometry), reserve=0)
    run = Run(
        physics=dict(
            units=UNITS,
            boundary={k: "test" for k in ("inlet", "outlet", "wall", "obstacle")},
            initial="rest",
            forcing="zero",
            density=1.0,
            viscosity=0.001,
            scales=dict(length=1.0, velocity=1.0),
            equation="incompressible-laplacian",
            pressure_datum="natural",
            loads="laplacian",
        ),
        solver=dict(
            method="test",
            source_id="test",
            versions={"python": "3"},
            options={"test": 1},
            precision="float64",
        ),
        dt=0.003,
        output_dt=0.012,
        frames=3,
        provenance=dict(
            run_id="a",
            revision="test",
            origin="synthetic",
            source_id="b",
            kind="native-fp64",
            mesh_id=link["mesh_id"],
        ),
        eligibility=dict(cfd="NOT_TESTED"),
        recovery=dict(chain="test", mode="rest"),
    )
    rng = np.random.default_rng(1)
    frames = [
        (
            int(i),
            float(i * run.dt),
            rng.normal(size=(48, 2)),
            rng.normal(size=16),
            {"residual": 0.0},
        )
        for i in run.steps()
    ]
    return link, run, frames


def test_round_trip(example, tmp_path, square):
    link, run, frames = example
    m, g = square
    assert static(tmp_path, m, Geometry.restore(g.geometry), reserve=0) == link
    receipt = export(tmp_path, *example, reserve=0)
    series = open_reference(tmp_path, **receipt)
    assert not series.meta["training_eligible"] and not series.meta["restart"]
    assert np.array_equal(series.graph["pressure_cells"], m.triangles)
    assert series.graph["arcs"].shape == (64, 2)
    assert np.array_equal(
        series.graph["velocity_points"][16:],
        m.nodes[series.graph["edges"]].mean(axis=1),
    )
    assert series.graph["vertex_area"].sum() == pytest.approx(8.0)
    assert isinstance(series.fields, np.memmap)
    for i, f in enumerate(frames):
        u, p = series.frame(i)
        assert u.tobytes() == f[2].tobytes() and p.tobytes() == f[3].tobytes()
    t, fields = series.interval(0.012, 0.036)
    assert len(t) == 2 and np.shares_memory(fields, series.fields)
    with pytest.raises(ValueError):
        export(tmp_path, *example, reserve=0)
    with pytest.raises(ValueError):
        open_reference(tmp_path, receipt["trajectory_id"], "0" * 64)
    first = derived(tmp_path, receipt, reserve=0)
    assert first != receipt["reference_id"]
    other = export(
        tmp_path,
        link,
        replace(run, dt=0.006),
        [(i // 2, t, u, p, d) for i, t, u, p, d in frames],
        reserve=0,
    )
    second = open_reference(tmp_path, **other)
    assert second.meta["solver_id"] != series.meta["solver_id"]
    assert second.meta["problem_id"] == series.meta["problem_id"]
    assert len(list((tmp_path / "meshes").iterdir())) == 1


def test_history(tmp_path, example):
    receipt = export(tmp_path, *example, reserve=0)
    controller = dict(next="BDF2", refresh_next=True)
    old = np.ones((48, 2))
    pin = preserve(tmp_path, receipt, 0, 3, old, controller, "1" * 64, reserve=0)
    assert not verify_history(tmp_path, receipt, 0, pin, controller, "1" * 64)[
        "restart"
    ]
    with pytest.raises(ValueError):
        verify_history(tmp_path, receipt, 0, pin, controller, "2" * 64)
    for step, a in [(4, old), (7, old.astype("f4"))]:
        with pytest.raises(ValueError):
            preserve(tmp_path, receipt, 1, step, a, controller, "1" * 64, reserve=0)


def test_defensive(tmp_path, example):
    link, run, frames = example
    for r in [
        replace(run, dt=0.007),
        replace(run, provenance={}),
        replace(run, eligibility={}),
        replace(run, provenance=run.provenance | dict(mesh_id="z")),
        replace(run, physics=run.physics | dict(pressure_datum="mean_zero")),
        replace(run, physics=run.physics | dict(units={})),
        replace(run, recovery=dict(mode="restart", chain="test")),
    ]:
        with pytest.raises(ValueError):
            export(tmp_path, link, r, frames, reserve=0)
    i, t, u, p, d = frames[0]
    for bad in [
        frames[:1],
        frames[::-1],
        frames + frames,
        [(i, t, u.astype("f4"), p, d)],
        [(i, t, u, p[:-1], d)],
        [(i, t, u, p * float("nan"), d)],
    ]:
        with pytest.raises(ValueError):
            export(tmp_path, link, run, bad, reserve=0)
    with pytest.raises(ValueError, match="disk"):
        export(tmp_path, *example, reserve=10**30)

    def torn():
        yield frames[0]
        raise InterruptedError

    with pytest.raises(InterruptedError):
        export(tmp_path, link, run, torn(), reserve=0)
    assert not list((tmp_path / "references").iterdir())


def reseal(folder, name):
    path = folder / "manifest.json"
    data = json.loads(path.read_bytes())
    data["files"][name] = dict(
        bytes=(folder / name).stat().st_size, sha256=sha(folder / name)
    )
    path.write_bytes(encode(data))
    return digest(data)


def test_tamper(tmp_path, example):
    receipt = export(tmp_path, *example, reserve=0)
    folder = tmp_path / "references" / receipt["trajectory_id"]
    path = folder / "fields.npy"
    np.save(path, np.load(path).astype("f4"))
    with pytest.raises(ValueError, match="corrupt"):
        open_reference(tmp_path, **receipt)
    with pytest.raises(ValueError, match="precision"):
        open_reference(tmp_path, receipt["trajectory_id"], reseal(folder, path.name))
    link, run, frames = example
    folder = tmp_path / "meshes" / link["mesh_id"]
    file = folder / "graph.npz"
    with np.load(file) as saved:
        arrays = dict(saved)
    arrays["velocity_cells"][0, 3] += 1
    np.savez(file, **arrays)
    link["static_id"] = reseal(folder, file.name)
    with pytest.raises(ValueError, match="DOF"):
        export(tmp_path, link, run, frames, reserve=0)
