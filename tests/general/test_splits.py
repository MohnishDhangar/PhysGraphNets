from dataclasses import replace

import pytest

from physgraph.general.geometry import Geometry, encode
from physgraph.general.splits import Identity, audit, groups, manifest


def identity(name, g=None):
    return Identity.from_geometry(
        g or Geometry("ellipse", dict(a=0.07, b=0.05)),
        trajectory=name,
        mesh="mesh-" + name,
        condition="flow",
        method="A",
        resolution=1.0,
        chain="chain-" + name,
    )


def test_related():
    g = Geometry("ellipse", dict(a=0.07, b=0.05))
    a = identity("a", g)
    b = identity("b", replace(g, rotation_deg=47))
    c = identity("c", replace(g, parameters=dict(a=0.0701, b=0.05)))
    d = identity("d", Geometry("square", dict(side=0.07), parent=b.geometry))
    e = replace(
        identity("e", Geometry("circle", dict(radius=0.05))), predecessor=d.trajectory
    )
    assert len(groups([a, b, c, d, e])[0]) == 1
    assert not audit([a, b], {"a": "train", "b": "test"})["passed"]
    assert not audit([a, e], {"a": "train", "e": "test"}, "outside_family")[
        "violations"
    ]
    assert not audit([a, d], {"a": "train", "d": "test"}, "within_family")["passed"]
    with pytest.raises(ValueError):
        manifest([a, b, c, d])
    with pytest.raises(ValueError):
        groups([a, a])


def test_modes():
    a = identity("a")
    b = identity("b")
    labels = dict(a="train", b="test")
    for mode, r in [
        ("unseen_mesh", b),
        ("method", replace(b, method="B")),
        ("resolution", replace(b, resolution=2.0)),
        ("condition", replace(b, mesh=a.mesh, condition="shift")),
    ]:
        assert manifest([a, r], mode, assignment=labels)["audit"]["passed"]
        assert not audit([a, replace(r, chain=a.chain)], labels, mode)["passed"]
    assert not audit([a, b], labels, "joint")["passed"]
    assert not audit([a, b], labels, "method")["passed"]
    assert not audit([a, b], labels, "resolution")["passed"]
    c = identity("b", Geometry("ellipse", dict(a=0.09, b=0.03)))
    assert audit([a, c], labels, "within_family")["passed"]
    assert audit([a, replace(c, condition="new")], labels, "joint")["passed"]


def test_determinism():
    rows = [
        identity(str(j), Geometry("regular_polygon", dict(sides=j, radius=0.05)))
        for j in range(3, 6)
    ]
    m = manifest(rows)
    assert set(m["assignment"].values()) == {"train", "validation", "test"}
    assert encode(m) == encode(manifest(reversed(rows)))


def test_continuation_and_hidden_parent():
    rows = [replace(identity(str(j)), predecessor="base") for j in range(3)]
    assert len(groups(rows, "unseen_mesh")[0]) == 1
    a, b = rows[:2]
    assert not audit([a, b], {"0": "train", "1": "test"}, "unseen_mesh")["passed"]


def test_outline_alias_and_reflection():
    import numpy as np

    g = Geometry(
        "harmonic",
        dict(radius=0.053, coefficients=[[0.04, 0.02], [0.19, 0.02], [0.05, -0.08]]),
    )
    a = identity("a", g)
    b = replace(
        identity("b", g), family="polygon", geometry="different-analytical-definition"
    )
    assert len(groups([a, b])[0]) == 1
    mirror = tuple(map(tuple, np.array(b.outline) * [-1.0, 1.0] + [0.8, 0.0]))
    assert len(groups([a, replace(b, outline=mirror)])[0]) == 1


def test_sealed_and_conflicts():
    import json

    from physgraph.general.splits import verify_manifest

    a, b = identity("a"), identity("b")
    m = manifest([a, b], "unseen_mesh", ratios=(0.5, 0, 0.5))
    copy = json.loads(encode(m))
    assert verify_manifest(copy, m["split_id"])["passed"]
    copy["audit"]["passed"] = False
    with pytest.raises(ValueError):
        verify_manifest(copy, m["split_id"])
    for field in (dict(resolution=2), dict(method="changed"), dict(geometry="changed")):
        with pytest.raises(ValueError, match="conflicting"):
            groups([a, replace(b, mesh=a.mesh, **field)])
    assert not audit(
        [a, replace(b, method="B", resolution=2)],
        dict(a="train", b="test"),
        "resolution",
    )["passed"]
