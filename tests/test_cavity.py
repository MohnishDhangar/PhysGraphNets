import numpy as np
import pytest

from physgraph.evaluation.cavity import cavity_observables, field_rate, quadratic_centerline_peak
from physgraph.fem.boussinesq import solve_boussinesq
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.cavity import SideHeatedCavity
from physgraph.verification.boussinesq import boussinesq_reference, reference_errors
from physgraph.verification.fenicsx import FEniCSxUnavailable


def test_cavity_conduction_control():
    mesh = tagged_unit_square_mesh(4)
    result = solve_boussinesq(mesh, SideHeatedCavity(0.).problem(), dt=.05, steps=2, quadrature_order=4)
    np.testing.assert_allclose(result.thermal.temperature[-1], 1-mesh.nodes[:, 0], atol=1e-13)
    np.testing.assert_allclose(result.flow.velocity, 0., atol=1e-13)
    values = cavity_observables(result)
    for name in ('nu_domain', 'nu_midplane', 'nu_hot_gradient', 'nu_cold_gradient',
                 'nu_hot_reaction', 'nu_cold_reaction'):
        assert values[name] == pytest.approx(1., abs=1e-12)
    assert max(field_rate(result).values()) < 1e-12


def test_centerline_max_uses_quadratic_interior():
    x = np.linspace(0., 1., 13)
    points = np.column_stack((x, np.full_like(x, .5)))[::-1]
    values = 2.-(points[:, 0]-.178)**2
    maximum, position = quadratic_centerline_peak(points, values, 1)
    assert maximum == pytest.approx(2., abs=1e-12)
    assert position == pytest.approx(.178, abs=1e-12)


def test_active_cavity_independent_reference():
    mesh, case = tagged_unit_square_mesh(4), SideHeatedCavity()
    result = solve_boussinesq(mesh, case.problem(), dt=.05, steps=2, quadrature_order=4)
    assert cavity_observables(result)['v_max'] > 1.
    assert max(d['max_boundary_error'] for d in result.flow.diagnostics) == 0.
    assert max(d['prescribed_error'] for d in result.thermal.diagnostics) == 0.
    try:
        external = boussinesq_reference(mesh, case, .05, 2)
    except FEniCSxUnavailable as exc:
        pytest.skip(str(exc))
    assert max(reference_errors(result, external).values()) < 1e-8


@pytest.mark.parametrize('args', [(-1., .7), (1000., 0.), (True, .7), (np.nan, .7)])
def test_cavity_material_validation(args):
    with pytest.raises(ValueError):
        SideHeatedCavity(*args)
