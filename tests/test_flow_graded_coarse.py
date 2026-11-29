"""Regression checks for fixed-budget grading and native history transport."""
import numpy as np
import pytest

from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.cylinder_flow_graded import graded_cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase

GRADE = dict(ring_offsets=[.0065,.015,.03],wake_x_offsets=[.10,.70],
             wake_half_width=.104,wake_counts=[21,9])


@pytest.fixture(scope="module")
def meshes():
    case = CylinderFlowCase()
    return case,cylinder_flow_mesh(case,4),graded_cylinder_flow_mesh(case,4,**GRADE)


def test_graded_mesh_preserves_geometry_budget_and_reproduces(meshes):
    case,base,graded = meshes
    repro = graded_cylinder_flow_mesh(case,4,**GRADE)
    np.testing.assert_array_equal(graded.nodes,repro.nodes)
    np.testing.assert_array_equal(graded.triangles,repro.triangles)
    assert taylor_hood_space(base).points.shape == taylor_hood_space(graded).points.shape
    assert base.triangles.shape==graded.triangles.shape
    np.testing.assert_array_equal(base.nodes[base.boundary],graded.nodes[graded.boundary])
    audit = mesh_quality(graded)
    assert audit["holes"] == 1 and audit["min_area"] > 0. and audit["min_angle_degrees"] > 4.
    assert np.count_nonzero(np.linalg.norm(graded.nodes-case.center,axis=1)<=.09) > np.count_nonzero(
        np.linalg.norm(base.nodes-case.center,axis=1)<=.09)
    with pytest.raises(ValueError,match="refinement budget"):
        graded_cylinder_flow_mesh(case,4,**dict(GRADE,ring_offsets=[.03,.02,.01]))


def test_graded_transfer_preserves_native_polynomials_at_probes_and_midpoints(meshes):
    case,_,graded = meshes
    coarse = taylor_hood_space(graded)
    fine = taylor_hood_space(cylinder_flow_mesh(case,8))
    pu,pp = velocity_pressure_interpolators(coarse,fine)

    def p1(x,y):
        return 2*x-3*y+.2

    def p2(x,y):
        return np.column_stack((x*x,-2*x*y))
    np.testing.assert_allclose(pu @ p2(*coarse.points.T),p2(*fine.points.T),atol=2e-14,rtol=0.)
    np.testing.assert_allclose(pp @ p1(*coarse.mesh.nodes.T),p1(*fine.mesh.nodes.T),atol=2e-14,rtol=0.)


def test_native_graded_history_resumes_with_expected_pressure_and_velocity(meshes,tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("dolfinx")
    from physgraph.experiments.flow_graded_coarse import _archive_history, _load_history
    from physgraph.experiments.flow_model_screen import _solver
    case,base,graded = meshes
    direct = _solver(graded,case,.02)
    direct.step(refresh_preconditioner=True)
    first,_ = direct.fields()
    direct.step(refresh_preconditioner=True)
    latest,pressure = direct.fields()
    history = tmp_path/"history.npz"
    _archive_history(direct,latest,first,pressure,.04,history)
    with pytest.raises(ValueError,match="history mesh or timestep"):
        _load_history(_solver(base,case,.02),history)
    with pytest.raises(ValueError,match="history mesh or timestep"):
        _load_history(_solver(graded,case,.01),history)
    resumed = _solver(graded,case,.02)
    _load_history(resumed,history)
    for solver in (resumed,direct):
        solver.step(refresh_preconditioner=True)
    for actual,expected in zip(resumed.fields(),direct.fields(),strict=True):
        np.testing.assert_array_equal(actual,expected)
    assert np.max(np.abs(direct.velocity_bc.x.array)) > 0.
