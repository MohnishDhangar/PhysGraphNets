import numpy as np

from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import NoSlipVelocityProjection
from physgraph.mesh.structured import tagged_unit_square_mesh


def test_projection_removes_divergence_and_is_idempotent():
    ops = FlowOperators(taylor_hood_space(tagged_unit_square_mesh(4)), .71, 4)
    given = np.random.default_rng(1).normal(size=(ops.nv, 2))
    assert np.linalg.norm(ops.divergence@given.T.ravel()) > .1
    method = NoSlipVelocityProjection(ops)
    fixed = method.project(given)
    assert np.max(np.abs(fixed[ops.space.boundary])) == 0.
    assert np.linalg.norm(ops.divergence@fixed.T.ravel()) < 1e-12
    np.testing.assert_allclose(method.project(fixed), fixed, rtol=0., atol=1e-12)
    removed = (given-fixed).T.ravel()
    assert abs(float(removed@(ops.mass@fixed.T.ravel()))) < 1e-12
