import numpy as np
import pytest

from physgraph.fem.coupled_oseen import PreparedCoupledOseen
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_pressure_coupling_residual_and_lagged_factor_agreement():
    pytest.importorskip("dolfinx")
    case=CylinderFlowCase()
    mesh=cylinder_flow_mesh(case,2)
    lagged=PreparedCoupledOseen(mesh,case,.01)
    fresh=PreparedCoupledOseen(mesh,case,.01)
    for _ in range(4):
        for solver,refresh in ((lagged,False),(fresh,True)):
            row=solver.step(refresh_preconditioner=refresh)
            assert row["residual"]<=1.1e-14+2e-10*row["rhs_norm"]
            assert row["weak_divergence"]<1e-10
        for a,b in zip(lagged.fields(),fresh.fields(),strict=True):
            np.testing.assert_allclose(a,b,atol=1e-8,rtol=0.)
    assert np.max(abs(lagged.layout.velocity_bc.x.array))>0.


def test_zero_pressure_space_keeps_exact_outlet_values():
    pytest.importorskip("dolfinx")
    case=CylinderFlowCase()
    mesh=cylinder_flow_mesh(case,2)
    solver=PreparedCoupledOseen(mesh,case,.005,pressure_space="zero_outlet")
    solver.step()
    assert np.array_equal(solver.layout.pressure.x.array[solver.layout.outlet_dofs],
                          np.zeros(len(solver.layout.outlet_dofs)))


def test_lagged_newton_keeps_the_nonlinear_solution():
    pytest.importorskip("dolfinx")
    from physgraph.fem.prepared_bdf2 import PreparedBDF2

    case=CylinderFlowCase()
    mesh=cylinder_flow_mesh(case,2)
    plain=PreparedBDF2(mesh,case,.01)
    lagged=PreparedBDF2(mesh,case,.01,lagged_factor_steps=8)
    for _ in range(4):
        a,b=plain.step(),lagged.step()
        assert a["time"]==b["time"]
        assert b["newton_residual"]<1e-10
        for u,v in zip(plain.fields(),lagged.fields(),strict=True):
            np.testing.assert_allclose(u,v,atol=1e-8,rtol=0.)
