import numpy as np
import pytest

from physgraph.core.types import Mesh2D
from physgraph.general.geometry import Geometry
from physgraph.general.meshing import Recipe, plan


@pytest.fixture
def square():
    # 3 by 3 squares with a central hole, each split along its SW-NE diagonal.
    g = Geometry(
        "square", {"side": 1.0}, center=(1.5, 1.5), channel=(3.0, 3.0), length=1.0
    )
    case = plan(g, Recipe(preserve_chords=True))
    x = np.asarray([[i, j] for j in range(4) for i in range(4)], float)
    t = np.array(
        [
            cell
            for a in [0, 1, 2, 4, 6, 8, 9, 10]
            for cell in [[a, a + 1, a + 5], [a, a + 5, a + 4]]
        ]
    )
    outer = [0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4]
    hole = [5, 9, 10, 6]
    edges = np.vstack([np.column_stack([r, np.roll(r, -1)]) for r in [outer, hole]])
    tags = np.repeat(["wall", "right", "wall", "inlet", "obstacle"], [3, 3, 3, 3, 4])
    return Mesh2D(x, t, np.ones(len(x), bool), edges, tags), case
