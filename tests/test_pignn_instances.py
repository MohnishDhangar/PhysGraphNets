import numpy as np
import pytest
from physgraph.datasets.pignn import build_instance


@pytest.mark.parametrize('family', ['square', 'annulus', 'cylinder', 'airfoil'])
def test_physical_identity_excludes_mesh_resolution_and_grading(family):
    a, mesh, case = build_instance({'family': family}, 2)
    b, other, _ = build_instance({'family': family, 'geometry': {'grading': 1.3}}, 3)
    assert a == b
    assert len(mesh.nodes) != len(other.nodes)
    assert np.isfinite(case.problem.forcing(mesh.nodes)).all()


def test_defaults_and_cross_resolution_leakage_rejection(tmp_path):
    a, _, _ = build_instance({}, 3)
    b, _, _ = build_instance({'family': 'square', 'physics': {'offset': 1.}}, 4)
    assert a == b
    with pytest.raises(ValueError, match='must agree'):
        build_instance({'family': 'annulus', 'geometry': {'inner_radius': .3},
                        'physics': {'inner_radius': .4}}, 3)
