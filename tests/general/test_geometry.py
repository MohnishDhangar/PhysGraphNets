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
