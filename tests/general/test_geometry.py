import json
from dataclasses import replace

import numpy as np
import pytest

from physgraph.general.geometry import Geometry, canonical, encode, from_channel
from physgraph.teacher.case import Channel


def test_historical():
    case = Channel("configs/teacher/ellipse-lift.json")
    g = from_channel(case)
    r = g.resolve()
    np.testing.assert_array_equal(r["outline"], canonical(case.polygon()))
    assert Geometry.restore(json.loads(encode(r))).resolve() == r
    r["outline"][0][1] += 0.001
    with pytest.raises(ValueError):
        Geometry.restore(r)


def test_ids():
    g = Geometry("ellipse", dict(a=0.07, b=0.05))
    r = g.resolve()
    q = replace(g, samples=64).resolve()
    assert (
        r["geometry_id"] == q["geometry_id"]
        and r["approximation_id"] != q["approximation_id"]
    )
    assert replace(g, parent="p").resolve()["geometry_id"] == r["geometry_id"]
    assert replace(g, rotation_deg=15).resolve()["geometry_id"] != r["geometry_id"]


def test_dfg():
    from physgraph.general.geometry import from_dfg
    from physgraph.general.meshing import plan
    from physgraph.general.quality import audit
    from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
    from physgraph.physics.cylinder_flow import CylinderFlowCase

    case = CylinderFlowCase()
    raw = cylinder_flow_mesh(case, 3)
    g, adapted = from_dfg(case, raw)
    assert np.array_equal(adapted.triangles, raw.triangles)
    assert audit(adapted, plan(g))["boundary"]["obstacle"]["edges"] == 48


@pytest.mark.parametrize(
    "name", ["ellipse", "ellipse-lift", "ellipse-v2", "rounded-rectangle", "challenge"]
)
def test_legacy(name):
    from physgraph.general.validation import admit

    c = Channel("configs/teacher/" + name + ".json")
    g = from_channel(c)
    admit(g)
    assert np.array_equal(g.resolve()["outline"], canonical(c.polygon()))
    assert g.parent == c.geometry_id


def test_naca():
    from physgraph.general.validation import admit
    from physgraph.mesh.airfoil import half_thickness, profile_area

    g = Geometry(
        "naca", dict(chord=0.2, thickness=0.12), center=(0.2, 0.2), samples=128
    )
    p = np.array(g.resolve()["outline"])
    x = (p[:, 0] - 0.2) / 0.2 + 0.5
    np.testing.assert_allclose(
        abs(p[:, 1] - 0.2) / 0.2, half_thickness(np.clip(x, 0.0, 1.0)), atol=1.0e-14
    )
    assert admit(g)["area"] == pytest.approx(profile_area(0.12, 0.2), rel=0.001)
