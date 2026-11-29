"""Native FE diagnostics, explicit pressure semantics, and repair regressions."""
from dataclasses import replace

import numpy as np
import pytest

from physgraph.datasets.flow_pignn import FlowState
from physgraph.evaluation.flow_failure_audit import FrameAudit
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.models.coarse_momentum import BoundedMomentumFlux, MomentumFluxGraph
from physgraph.physics.cylinder_flow import CylinderFlowCase
from test_flow_pignn_contract import sample


def test_gauge_and_initial_availability_are_distinct():
    case = CylinderFlowCase()
    space = sample().space
    audit = FrameAudit(space, case)
    u = np.zeros_like(space.points)
    initial = audit.frame(0.,u,None,u,None)
    assert initial["pressure_profile"] is None and initial["pressure_difference"] is None
    assert initial["weak_divergence"] == 0.
    p = .1*space.mesh.nodes[:,0] - .2*space.mesh.nodes[:,1]
    actual, shifted = (audit.pressure_profile(value) for value in (p, p+5.))
    assert actual["difference"] == pytest.approx(shifted["difference"], abs=1e-14)
    assert actual["gradient_l2"] == pytest.approx(shifted["gradient_l2"], abs=1e-12)
    assert shifted["mean"]-actual["mean"] == pytest.approx(5.)


def test_exact_native_basis_transfer_and_independent_flux_divergence():
    case = CylinderFlowCase()
    coarse, fine = (taylor_hood_space(cylinder_flow_mesh(case, n)) for n in (2,4))
    pu, pp = velocity_pressure_interpolators(coarse,fine)
    velocity = lambda points: np.column_stack((points[:,0]**2, -2*points[:,0]*points[:,1]))
    for a,b in ((np.ones(len(coarse.mesh.nodes)),np.ones(len(fine.mesh.nodes))),
                (coarse.mesh.nodes[:,0]+coarse.mesh.nodes[:,1],fine.mesh.nodes[:,0]+fine.mesh.nodes[:,1])):
        np.testing.assert_allclose(pp@a,b,atol=1e-13,rtol=0)
    for space, u in ((coarse,velocity(coarse.points)),(fine,pu@velocity(coarse.points))):
        monitor = FrameAudit(space,case).monitor
        np.testing.assert_allclose(u,velocity(space.points),atol=2e-13,rtol=0)
        values = monitor.check(u,np.zeros(len(space.mesh.nodes)),.02)
        assert abs(values["net_flux"]) < 1e-12 and values["weak_divergence"] < 1e-11


def test_diagonal_repair_preserves_nonzero_boundary_and_reduces_divergence():
    case = CylinderFlowCase()
    mesh = sample()
    audit = FrameAudit(mesh.space,case)
    u = np.random.default_rng(9).normal(size=(mesh.nu,2))
    u[mesh.fixed] = mesh.trace(.15)[mesh.fixed]
    p = np.zeros(mesh.np)
    before = audit.monitor.check(u,p,.15)
    updated = DiagonalMassVelocityProjection(audit.monitor.ops,np.flatnonzero(mesh.fixed)).project(u)
    after = audit.monitor.check(updated,p,.15)
    assert abs(before["net_flux"]) > .01 and before["weak_divergence"] > .1
    assert after["weak_divergence"] < 1e-11 and abs(after["net_flux"]) < 1e-12
    assert after["boundary_error"] == 0.
    np.testing.assert_array_equal(updated[mesh.fixed],u[mesh.fixed])


def test_strict_graph_refuses_cross_scheme_pressure_but_allows_unsolved_start():
    pytest.importorskip("torch")
    from physgraph.models.flow_pignn import FlowGraphBatch
    mesh = sample()
    graph = FlowGraphBatch(mesh)
    startup = FlowState(0.,mesh.trace(0.),None,"natural_traction")
    assert graph.tensors(startup)[1] is None
    wake = FlowState(.02,mesh.trace(.02),np.ones(mesh.np),"natural_traction")
    with pytest.raises(ValueError,match="pressure convention"):
        graph.tensors(wake)
    assert graph.tensors(wake,diagnostic_cross_datum=True)[1] is not None
    with pytest.raises(ValueError,match="initial pressure"):
        graph.tensors(replace(startup,pressure=np.zeros(mesh.np)))


def test_timed_native_history_and_zero_closure_identity():
    pytest.importorskip("dolfinx")
    from physgraph.fem.split_flow import SplitFlow
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case,2)
    solver = SplitFlow(mesh,dt=.02,viscosity=case.viscosity,boundary_velocity=case.boundary_velocity,
                       oseen=True,direct=True,lagged_factor=True,scalar_momentum=True)
    u0,p0 = solver.fields()
    with pytest.raises(ValueError,match="unavailable"):
        solver.load_timed_history(0.,u0,0.,u0,p0,pressure_datum="zero_outlet")
    solver.load_timed_history(0.,u0,0.,u0,None,pressure_datum="zero_outlet")
    solver.step()
    older = solver.fields()[0]
    solver.step()
    u,p = solver.fields()
    with pytest.raises(ValueError,match="interval"):
        solver.load_timed_history(.04,u,.035,older,p,pressure_datum="zero_outlet")
    with pytest.raises(ValueError,match="convention"):
        solver.load_timed_history(.04,u,.02,older,p,pressure_datum="natural_traction")
    recorded = []
    closure = BoundedMomentumFlux(MomentumFluxGraph(solver.space),np.zeros(3),case.peak_speed,.35)
    for model in (None,closure):
        solver.load_timed_history(.04,u,.02,older,p,pressure_datum="zero_outlet")
        recorded.append([])
        for i in range(2):
            solver.step(closure=model,refresh_preconditioner=i==0)
            recorded[-1].extend(solver.fields())
    for native,candidate in zip(*recorded,strict=True):
        np.testing.assert_array_equal(native,candidate)


def test_fe_field_losses_match_scipy_and_directional_gradients():
    torch = pytest.importorskip("torch")
    from physgraph.fem.flow_transfer import field_mass
    from physgraph.models.flow_pignn import FlowGraphBatch
    from physgraph.training.flow_pignn import FlowLoss

    mesh = sample()
    loss = FlowLoss(FlowGraphBatch(mesh), True)
    rng = np.random.default_rng(10)
    u, p = rng.normal(size=(mesh.nu,2)), rng.normal(size=mesh.np)
    du, dp = rng.normal(size=u.shape), rng.normal(size=p.shape)
    tu, tp = torch.tensor(u,requires_grad=True), torch.tensor(p,requires_grad=True)
    value = loss(tu,tp,torch.zeros_like(tu),torch.zeros_like(tp))
    value[:2].sum().backward()
    mass_u, mass_p = (field_mass(mesh.space,d) for d in (2,1))

    def scipy_fields(velocity, pressure):
        return np.array([np.sum(velocity*(mass_u @ velocity))/mesh.speed**2,
                         pressure @ (mass_p @ pressure)/mesh.speed**4])/mesh.quality["area"]

    np.testing.assert_allclose(value[:2].detach().numpy(), scipy_fields(u,p),rtol=1e-13)
    eps = 1e-6
    expected = (scipy_fields(u+eps*du,p+eps*dp)-scipy_fields(u-eps*du,p-eps*dp))/(2*eps)
    np.testing.assert_allclose([np.sum(tu.grad.numpy()*du),tp.grad.numpy() @ dp],expected,
                               rtol=1e-6,atol=1e-9)


def test_pressure_sensor_uses_p1_gauge_invariant_edges():
    space = sample().space
    graph = MomentumFluxGraph(space)
    u = np.column_stack((space.points[:,0],space.points[:,1]**2))
    p = space.mesh.nodes[:,0]**2
    a,b = (graph.basis(u,1.,pressure=value) for value in (p,p+2.))
    np.testing.assert_allclose(a,b,atol=1e-13,rtol=0)
    np.testing.assert_allclose(a.sum(axis=1),0.,atol=1e-13)
    with pytest.raises(ValueError,match="P1"):
        graph.basis(u,1.,pressure=np.zeros(len(space.points)))
