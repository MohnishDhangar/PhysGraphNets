from dataclasses import replace

import numpy as np
import pytest

from physgraph.fem.boussinesq import _CoupledOperators, solve_boussinesq
from physgraph.fem.navier_stokes import solve_navier_stokes
from physgraph.fem.thermal import FlowVelocity, solve_thermal
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.boussinesq import BoussinesqProblem, ManufacturedBoussinesq
from physgraph.physics.thermal import ThermalProblem
from physgraph.verification.boussinesq import boussinesq_reference, reference_errors
from physgraph.verification.fenicsx import FEniCSxUnavailable


def _zero_scalar(points, *args):
    return np.zeros(len(points))


def _zero_vector(points, *args):
    return np.zeros_like(points)


def test_coupled_jacobian_against_centered_difference():
    mesh = tagged_unit_square_mesh(3)
    problem = ManufacturedBoussinesq().problem()
    operators = _CoupledOperators(mesh, problem, .025, 5)
    nt = len(mesh.nodes)
    rng = np.random.default_rng(2)
    state = rng.normal(size=operators.split+nt)
    direction = rng.normal(size=len(state))
    rhs, thermal_rhs = np.zeros(operators.split), np.zeros(nt)
    _, jacobian = operators.residual(state, rhs, thermal_rhs, jacobian=True)

    def centered(d):
        plus = operators.residual(state+1e-6*d, rhs, thermal_rhs)
        minus = operators.residual(state-1e-6*d, rhs, thermal_rhs)
        return (plus-minus)/2e-6

    nv = operators.flow.nv
    np.testing.assert_allclose(jacobian@direction, centered(direction), rtol=2e-7, atol=2e-8)
    assert np.linalg.norm(jacobian[:2*nv, operators.split:]@direction[-nt:]) > .01
    assert np.linalg.norm(jacobian[operators.split:, :2*nv]@direction[:2*nv]) > .01


def test_zero_buoyancy_recovers_existing_solvers():
    mesh = tagged_unit_square_mesh(4)
    case = ManufacturedBoussinesq(buoyancy=0)
    problem = case.problem()
    kwargs = dict(dt=.01, steps=3, quadrature_order=7)
    coupled = solve_boussinesq(mesh, problem, **kwargs)
    flow = solve_navier_stokes(mesh, problem.forcing, problem.boundary_velocity,
                             problem.initial_velocity, viscosity=problem.viscosity, scheme='be', **kwargs)
    heat = solve_thermal(mesh, problem.thermal, velocity=FlowVelocity(flow), **kwargs)
    np.testing.assert_allclose(coupled.flow.velocity, flow.velocity, rtol=0., atol=1e-10)
    np.testing.assert_allclose(coupled.flow.pressure, flow.pressure, rtol=0., atol=1e-10)
    np.testing.assert_allclose(coupled.thermal.temperature, heat.temperature, rtol=0., atol=1e-10)


def test_hydrostatic_sign_and_reference_temperature_shift():
    mesh = tagged_unit_square_mesh(3)
    problem = BoussinesqProblem(
        ThermalProblem(.15, 1.5, lambda x: np.full(len(x), 3.), _zero_scalar, {}, {}),
        _zero_vector, _zero_vector, _zero_vector, .1, .6, 2.)
    result = solve_boussinesq(mesh, problem, dt=.01, steps=2)
    shifted = replace(problem, reference_temperature=12.,
        thermal=replace(problem.thermal, initial=lambda x: np.full(len(x), 13.)))
    other = solve_boussinesq(mesh, shifted, dt=.01, steps=2)
    np.testing.assert_allclose(result.flow.velocity, 0., atol=1e-12)
    expected_pressure = np.tile(.6*(mesh.nodes[:, 1]-.5), (2, 1))
    np.testing.assert_allclose(result.flow.pressure, expected_pressure, rtol=0., atol=1e-12)
    np.testing.assert_allclose(other.flow.pressure, result.flow.pressure, rtol=0., atol=1e-12)
    np.testing.assert_allclose(other.thermal.temperature-result.thermal.temperature, 10., atol=1e-12)


def test_heat_input_changes_velocity_when_buoyancy_is_active():
    mesh = tagged_unit_square_mesh(4)
    data = ManufacturedBoussinesq().problem()
    hot = replace(data, thermal=replace(data.thermal,
        source=lambda x, t: data.thermal.source(x, t)+3*x[:, 0]))
    original = solve_boussinesq(mesh, data, dt=.02, steps=3)
    heated = solve_boussinesq(mesh, hot, dt=.02, steps=3)
    assert np.max(np.abs(heated.flow.velocity-original.flow.velocity)) > 1e-4
    assert np.max(np.abs(heated.thermal.temperature-original.thermal.temperature)) > .01


def test_boussinesq_matches_independent_evolution():
    mesh = tagged_unit_square_mesh(4)
    case = ManufacturedBoussinesq()
    trajectory = solve_boussinesq(mesh, case.problem(), dt=.01, steps=3)
    try:
        external = boussinesq_reference(mesh, case, .01, 3)
    except FEniCSxUnavailable as exc:
        pytest.skip(str(exc))
    assert max(reference_errors(trajectory, external).values()) < 1e-9
    for flow, heat in zip(trajectory.flow.diagnostics, trajectory.thermal.diagnostics):
        assert flow['buoyancy_load_norm'] > 0.
        assert flow['weak_divergence_residual'] < 1e-10
        assert flow['max_boundary_error'] == heat['prescribed_error'] == 0.
        assert abs(heat['heat_balance_defect']) < 1e-9


def test_invalid_coupling_contracts():
    mesh = tagged_unit_square_mesh(3)
    problem = ManufacturedBoussinesq().problem()
    with pytest.raises(ValueError, match='nonnegative'):
        replace(problem, buoyancy=-1.)
    expanding = lambda points, *args: points
    with pytest.raises(ValueError, match='incompatible integrated flux'):
        solve_boussinesq(mesh, replace(problem, boundary_velocity=expanding,
                                     initial_velocity=expanding), dt=.01, steps=1)
    with pytest.raises(RuntimeError, match='step 1'):
        solve_boussinesq(mesh, problem, dt=.02, steps=1, max_iterations=1)
