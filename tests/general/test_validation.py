from dataclasses import replace

import numpy as np
import pytest

from physgraph.general.geometry import Geometry
from physgraph.general.validation import Admission, admit, chord_bound, sample_to_error

# A non-star-shaped U with a narrow neck.
U = (
    np.array([[-5, -5], [5, -5], [5, 5], [1, 5], [1, 0], [-1, 0], [-1, 5], [-5, 5]])
    * 0.01
)


def poly(p):
    return Geometry("polygon", dict(vertices=np.asarray(p).tolist()), source="test")


def test_invariance():
    g = poly(U)
    d = admit(g)
    assert not d["convex"] and max(d["angles_deg"]) == pytest.approx(270)
    assert d["minimum_passage"] == pytest.approx(0.02)
    for p in [U[::-1], np.roll(U, 3, axis=0)]:
        assert g.resolve() == poly(p).resolve()
    assert admit(poly(U[::-1]))["input_orientation"] == "CW"
    for s in [0.001, 1, 50]:
        h = replace(
            poly(U * s),
            center=(0.4 * s, 0.2 * s),
            channel=(2.2 * s, 0.41 * s),
            length=0.1 * s,
            rotation_deg=33,
        )
        for ulps in (32, 128, 512):
            e = admit(h, Admission(ulps=ulps))
            assert e["area"] == pytest.approx(d["area"] * s * s)
            assert e["perimeter"] == pytest.approx(d["perimeter"] * s)
            assert e["minimum_passage"] == pytest.approx(0.02 * s)
    with pytest.raises(ValueError, match="passage"):
        admit(g, Admission(min_passage=0.021))


@pytest.mark.parametrize(
    "p",
    [
        [],
        [[0, 0], [0, 0], [1, 1]],
        [[0, 0], [0.01, 0], [0.02, 0]],
        [[0, 0], [0.01, 0], [0.01, np.inf]],
        [[0, 0], [0.1, 0.1], [0, 0.1], [0.1, 0]],
        [[0, 0], [0.1, 0], [0.05, 0], [0, 0.1]],
        [[0, 0], [1e-15, 0], [0.1, 0.05], [0, 0.1]],
        [[0, 0], [0.1, 0], [0.1, 0.1], [0.05, 0], [0, 0.1]],
        [
            [0, 0],
            [0.1, 0],
            [0.1, 0.1],
            [0.02, 0.1],
            [0.02, 0],
            [0.08, 0],
            [0.08, 0.05],
            [0, 0.05],
        ],
        [U, U],
        [[0, 0], [0, 1], [1, 0]],
        [[0, 0], [0.01, 0], [0.01, 0.1], [0, 0]],
    ],
)
def test_reject(p):
    with pytest.raises(ValueError):
        admit(poly(p))


def test_clearance():
    g = Geometry("circle", dict(radius=0.05))
    for x in [-0.1, 0.05, 0.05001]:
        with pytest.raises(ValueError):
            admit(replace(g, center=(x, 0.2)))
    with pytest.raises(ValueError, match="blockage"):
        admit(g, Admission(max_blockage=0.2))
    with pytest.raises(ValueError, match="clearance"):
        admit(g, Admission(wall_gap=0.16))
    k = sample_to_error(g, 1e-5)
    assert chord_bound(k) <= 1e-5 and k.samples > g.samples
    assert k.resolve()["geometry_id"] == g.resolve()["geometry_id"]


@pytest.mark.parametrize(
    "g",
    [
        Geometry("square", dict(side=-0.1)),
        Geometry("rounded_rectangle", dict(width=0.08, height=0.06, radius=0.04)),
        Geometry("naca", dict(chord=0.1, thickness=0.03)),
        Geometry("circle", dict(radius=0.05), units="cm"),
        Geometry("polyline", dict(vertices=U.tolist())),
        Geometry("regular_polygon", dict(radius=0.1, sides=2)),
        Geometry("harmonic", dict(radius=0.05, coefficients=[[0.5, 0.1]])),
    ],
)
def test_parameters(g):
    with pytest.raises(ValueError):
        admit(g)


def test_closed_polyline():
    p = np.vstack([U, U[0]])
    g = Geometry("polyline", dict(vertices=p.tolist()), source="user")
    assert admit(g)["area"] == admit(poly(U))["area"]
