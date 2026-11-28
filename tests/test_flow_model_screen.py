"""Native field contracts and accuracy-first model-screen ranking."""

import numpy as np
import pytest

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.stokes import stokes_boundary_integrals
from physgraph.fem.stokes import StokesResult, taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_prepared_observables_match_native_boundary_integration():
    case = CylinderFlowCase()
    space = taylor_hood_space(cylinder_flow_mesh(case, 2))
    rng = np.random.default_rng(7)
    u = rng.normal(size=space.points.shape)
    p = rng.normal(size=len(space.mesh.nodes))
    frame = StokesResult(space, u, p, dict(body_force=[0.,0.]), case.viscosity, 'laplacian')
    native = stokes_boundary_integrals(frame)
    observed = ScreenChecks(space,case).check(u,p,.1)
    force = -np.asarray(native['by_tag']['cylinder']['force_on_fluid'])/case.force_scale
    np.testing.assert_allclose([observed['drag'],observed['lift']],force,rtol=0.,atol=1e-13)
    assert observed['net_flux'] == pytest.approx(native['net_flux'],abs=1e-13)


@pytest.mark.parametrize('scheme',['direct','laplace_rk2','reconstruct'])
def test_screen_models_enforce_essential_trace_and_native_pressure_basis(scheme):
    torch = pytest.importorskip('torch')
    from physgraph.models.flow_model_screen import FlowGraph, ScreenGraphNetwork

    case = CylinderFlowCase()
    space = taylor_hood_space(cylinder_flow_mesh(case,2))
    graph = FlowGraph(space,case)
    state = graph.join(np.zeros_like(space.points),np.ones(graph.np))
    predicted = ScreenGraphNetwork(8,scheme)(graph,state,.02,.02).detach()
    assert predicted.shape == (len(space.points),3)
    probe = ScreenChecks(space,case).check(predicted[:,:2].numpy(),predicted[:graph.np,2].numpy(),.02)
    assert probe['boundary_error'] == 0.
    torch.testing.assert_close(predicted[:,2], graph.lift_pressure(predicted[:graph.np,2]))


def test_rank_selects_usable_modes_and_checks_both_windows():
    pytest.importorskip('torch')
    from physgraph.experiments.flow_model_screen import _summarize

    modes = {'fine_oseen':(True,[4.,5.]), 'meshgraph':(False,[.01,.01]),
             'physics_graph':(True,[1.,3.]), 'coarse_graph':(True,[1.,2.])}
    attempts = [dict(mode=mode,status='completed',window=i,online_seconds=value,
                     accuracy_passed=ok,fields={'pressure':0.},observables={'lift':0.})
                for mode,(ok,samples) in modes.items() for i,value in enumerate(samples)]
    result = _summarize(attempts, dict(repeats=1,horizons=(0,1),minimum_speedup=2.))
    assert result['fastest_accurate'] == 'coarse_graph'
    assert result['fastest_accurate_classical'] == 'fine_oseen'
    assert result['advanced'] == ['coarse_graph']
    assert not result['ranking']['meshgraph']['accuracy_passed']


def test_open_projection_preserves_exact_nonzero_trace_and_eliminates_divergence():
    from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection

    case = CylinderFlowCase()
    space = taylor_hood_space(cylinder_flow_mesh(case,2))
    monitor = ScreenChecks(space,case)
    u = np.random.default_rng(3).normal(size=space.points.shape)
    for tag, indices in monitor.fixed.items():
        u[indices] = case.boundary_velocity[tag](space.points[indices],.3)
    fixed = np.concatenate(list(monitor.fixed.values()))
    projection = PrescribedTraceVelocityProjection(monitor.ops,fixed)
    corrected = projection.project(u)
    np.testing.assert_array_equal(corrected[fixed],u[fixed])
    score = monitor.check(corrected,np.zeros(len(space.mesh.nodes)),.3)
    assert score['boundary_error'] == 0.
    assert abs(score['net_flux']) < 1e-12
    assert score['weak_divergence'] < 1e-11
