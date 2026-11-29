from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.fem.coupled_oseen import OutletPressureRestriction, PreparedCoupledOseen
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_restrict_pressure_orthogonally_without_modifying_source():
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case,2)
    pressure = mesh.nodes[:,0]+mesh.nodes[:,1]
    old = pressure.copy()
    space = taylor_hood_space(mesh)
    project = OutletPressureRestriction(space)
    predicted = project.project(pressure)
    assert np.max(abs(predicted[np.setdiff1d(np.arange(len(pressure)),project.free)])) == 0.
    assert np.linalg.norm(project.lifting@(predicted-pressure)) < 1e-14
    np.testing.assert_array_equal(pressure,old)


def test_natural_outlet_sets_nonzero_physical_pressure():
    pytest.importorskip("dolfinx")
    case_dfg = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case_dfg,2)
    visc = case_dfg.viscosity

    def exact(points,time):
        return points*[1.,-1.]

    def force(ufl,domain,time):
        return ufl.SpatialCoordinate(domain)

    case = SimpleNamespace(viscosity=visc,boundary_velocity={tag:exact for tag in case_dfg.boundary_velocity})
    solver = PreparedCoupledOseen(mesh,case,.005,forcing=force)
    initial = exact(solver.space.points,0.)
    with pytest.raises(ValueError,match="natural-traction"):
        solver.load_timed_history(0.,initial,0.,initial,None,pressure_datum="zero_outlet")
    solver.load_timed_history(0.,initial,0.,initial,None,pressure_datum="natural")
    for step in (1,2):
        row=solver.step()
        assert row["time"]==row["pressure_time"]==step*.005
        u,p=solver.fields()
        np.testing.assert_allclose(u,initial,atol=2e-11,rtol=0)
        np.testing.assert_allclose(p,visc,atol=2e-10,rtol=0)
    audit=CylinderLift(solver.space,case_dfg)
    assert audit.outlet_residual(u,p)["conormal_l2"]<1e-10
    assert audit.outlet_residual(u,p-visc)["conormal_l2"]>visc*.5
