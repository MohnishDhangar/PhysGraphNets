"""Native transfer, paired timing gate, and conservative coarse closure."""
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.core.types import Mesh2D
from physgraph.fem.flow_transfer import field_interpolator, velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.structured import unit_square_mesh
from physgraph.models.coarse_momentum import BoundedMomentumFlux, MomentumFluxGraph
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.training.coarse_momentum import fit_rollout_weights


def test_shared_reconstruction_agrees_with_separate_native_matrices():
    case = CylinderFlowCase()
    coarse, fine = (taylor_hood_space(cylinder_flow_mesh(case, level)) for level in (2, 4))
    for fast, points, degree in zip(velocity_pressure_interpolators(coarse, fine),
                                   (fine.points, fine.mesh.nodes), (2, 1), strict=True):
        separate = field_interpolator(coarse, points, degree)
        assert (fast != separate).nnz == 0


def test_headroom_refuses_invalid_and_duplicate_measurements():
    pytest.importorskip("torch")
    from physgraph.experiments.flow_coarse_headroom import MODES, closure_headroom

    rows = [dict(window=w, repeat=r, mode=mode, status="completed", accuracy_passed=i == 0,
                 online_seconds=value)
            for w in (0, 1) for r in (0, 1)
            for i, (mode, value) in enumerate(zip(MODES, (2., .96, .8), strict=True))]
    assert closure_headroom(rows, 2, 2., .04)["advance_to_bounded_fit"]
    assert not closure_headroom(rows, 2, 2., .22)["advance_to_bounded_fit"]
    assert not closure_headroom([*rows, rows[0]], 2, 2., .04)["advance_to_bounded_fit"]
    rows[0]["accuracy_passed"] = False
    assert not closure_headroom(rows, 2, 2., .04)["advance_to_bounded_fit"]


def test_flux_basis_is_conservative_and_equivariant_to_dof_relabeling():
    mesh = unit_square_mesh(3)
    space = taylor_hood_space(mesh)
    graph = MomentumFluxGraph(space)
    rng = np.random.default_rng(22)
    state = rng.normal(size=space.points.shape)
    basis = graph.basis(state, 1.5)
    np.testing.assert_allclose(basis.sum(axis=1), 0., atol=1e-14)
    np.testing.assert_array_equal(graph.basis(np.ones_like(state), 1.5), 0.)
    order = rng.permutation(len(mesh.nodes))
    inverse = np.argsort(order)
    other = taylor_hood_space(Mesh2D(mesh.nodes[order]+[2., 3.], inverse[mesh.triangles], mesh.boundary[order]))
    index = {tuple(p): i for i, p in enumerate(space.points.round(12))}
    permutation = [index[tuple(p)] for p in (other.points-[2., 3.]).round(12)]
    actual = MomentumFluxGraph(other).basis(state[permutation], 1.5)
    np.testing.assert_allclose(actual, basis[:, permutation], atol=4e-15, rtol=0.)


def test_bounded_load_uses_own_extrapolated_state_and_fit_keeps_best_trial():
    space = taylor_hood_space(unit_square_mesh(2))
    graph = MomentumFluxGraph(space)
    older = np.zeros_like(space.points)
    previous = np.column_stack((space.points[:, 0], space.points[:, 1]**2))
    variable = lambda a: SimpleNamespace(x=SimpleNamespace(array=a.ravel()))
    solver = SimpleNamespace(previous=variable(previous), older=variable(older), step_number=1,
        velocity_to_canonical=np.arange(len(previous)), advection_rhs=SimpleNamespace(array=np.ones(3)))
    weight = np.array([.5, 0., 0.])
    closure = BoundedMomentumFlux(graph, weight, 1., .2)
    actual = closure(solver)
    assert closure.capped_steps == 1
    base = graph.basis(2*previous-older, 1.)[0]
    np.testing.assert_allclose(actual, base*(.2*np.sqrt(3)))
    np.testing.assert_allclose(actual.sum(axis=0), 0., atol=1e-14)

    fit = fit_rollout_weights(lambda w: (np.sum((w-[.11, .18, -.23])**2), {}), bound=.5, evaluations=32)
    assert fit["training_loss"] < fit["zero_training_loss"]*.03
    assert len(fit["trials"]) <= 32 and fit["training_loss"] == min(t["loss"] for t in fit["trials"])
