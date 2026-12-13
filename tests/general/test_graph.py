import numpy as np
import pytest

from physgraph.experiments.stage3b.geometry import refine
from physgraph.general.graph import reach, skeleton
from physgraph.general.verification import permute


def test_graph(square):
    m, _ = square
    p = [[2.5, 0.5]]
    e, a, _ = skeleton(m)
    assert np.array_equal(a[len(e) :], e[:, ::-1])
    r = reach(m, p)
    q = reach(refine(m), p)
    assert r["mixed_frame_fp64_bytes"] == 8 * 112 and r["body_to_outlet"] == 1
    assert q["inlet_to_body"] == q["body_to_outlet"] == 2
    assert r["fraction"]["3"] == 1.0 and r["components"] == 1
    assert (
        reach(permute(m).mesh, p)["diameter_lower_bound"] == r["diameter_lower_bound"]
    )
    with pytest.raises(ValueError):
        reach(m, [[1.5, 1.5]])
    with pytest.raises(ValueError):
        reach(m, [[3.1, 0.5]])
    assert (
        reach(m, [[0.5, 0.5]])["probe_hops"]
        == reach(permute(m).mesh, [[0.5, 0.5]])["probe_hops"]
    )
