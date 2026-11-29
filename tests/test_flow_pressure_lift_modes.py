import numpy as np

from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.evaluation.stokes import stokes_boundary_integrals
from physgraph.fem.stokes import StokesResult, taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_pressure_force_orientation_and_transverse_mode():
    case = CylinderFlowCase()
    space = taylor_hood_space(cylinder_flow_mesh(case,2))
    audit = CylinderLift(space,case)
    p = space.mesh.nodes[:,1]-case.center[1]
    u = np.zeros_like(space.points)
    area = 0.
    for facet in audit.facets:
        if facet.tag=="cylinder":
            a,b = space.mesh.nodes[list(facet.vertices)]-case.center
            assert (a+b) @ facet.normal < 0.
            area -= (a[0]*b[1]-a[1]*b[0])/2.
    assert area > 0.
    row,_ = audit.row(0.,u,p)
    np.testing.assert_allclose(audit.surface_pressure_force(p),[0.,-area],atol=1e-14)
    np.testing.assert_allclose(audit.surface_pressure_force(p+20.),[0.,-area],atol=1e-14)
    assert abs(row["pressure_difference"])<1e-14
    assert row["transverse_mode"]>0.049


def test_prepared_lift_matches_independent_native_traction():
    case = CylinderFlowCase()
    space = taylor_hood_space(cylinder_flow_mesh(case,2))
    audit = CylinderLift(space,case)
    rng = np.random.default_rng(54)
    u,p = rng.normal(size=space.points.shape),rng.normal(size=len(space.mesh.nodes))
    row,_ = audit.row(.1,u,p)
    native = StokesResult(space,u,p,dict(body_force=[0.,0.]),case.viscosity,"laplacian")
    force = -np.asarray(stokes_boundary_integrals(native)["by_tag"]["cylinder"]["force_on_fluid"])
    np.testing.assert_allclose([row["drag"],row["lift"]],force/case.force_scale,atol=1e-12,rtol=0.)
    np.testing.assert_allclose([row["pressure_drag"],row["pressure_lift"]],
        audit.surface_pressure_force(p)/case.force_scale,atol=1e-12,rtol=0.)
