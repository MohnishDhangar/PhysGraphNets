from dataclasses import replace

import numpy as np
import pytest

from physgraph.experiments.stage3b.geometry import refine
from physgraph.fem.stokes import taylor_hood_space
from physgraph.general.manufactured import Control
from physgraph.general.verification import permute, stokes_control, verify


def test_manufactured(square):
    m, g = square
    mesh = refine(m)
    for space in (taylor_hood_space(mesh), permute(mesh)):
        assert max(verify(space, g).values()) < 1.0e-11
    assert max(stokes_control(mesh).values()) < 1.0e-10
    assert max(stokes_control(permute(mesh).mesh).values()) < 1.0e-10
    with pytest.raises(ValueError):
        verify(
            replace(
                space, mesh=replace(space.mesh, triangles=space.mesh.triangles[:, ::-1])
            ),
            g,
        )
    with pytest.raises(ValueError):
        verify(replace(space, cells=space.cells[:, [0, 1, 2, 4, 5, 3]]), g)


def test_signs(square):
    _, g = square
    fp, fv, m = Control(2).loads(g.boundary, np.array([1.5, 1.5]))
    np.testing.assert_allclose(fp, [-2.0, 3.0])
    np.testing.assert_allclose(fv, [1.2, 0.4])
    assert m == pytest.approx(-1.2)
