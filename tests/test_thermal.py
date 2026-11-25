from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.evaluation.thermal import compare_levels
from physgraph.fem.error import field_errors
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.thermal import FlowVelocity, solve_thermal
from physgraph.fem.thermal_transfer import p1_transfer
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.thermal_cases import (channel_thermal, channel_velocity, heated_channel_mesh,
                                             manufactured_thermal, thermal_reference)
from physgraph.verification.fenicsx import FEniCSxUnavailable
from physgraph.verification.thermal import verify_thermal


@pytest.mark.parametrize('case', ['mixed', 'diffusion', 'advection'])
def test_thermal_manufactured(case):
    mesh = tagged_unit_square_mesh(8)
    problem, velocity = manufactured_thermal(case)
    result = solve_thermal(mesh, problem, dt=.01, steps=5, velocity=velocity)
    errors = field_errors(mesh, result.temperature[-1], thermal_reference(case, .05))
    assert errors['absolute_l2'] < (1e-11 if case == 'mixed' else .025)
    assert result.factorizations == 1
    assert max(d['prescribed_error'] for d in result.diagnostics) == 0
    assert max(abs(d['heat_balance_defect']) for d in result.diagnostics) < 1e-10
    if case == 'mixed':
        last = result.diagnostics[-1]
        assert last['outward_conductive_prescribed']['right'] == pytest.approx(-.15)
        assert last['outward_conductive_prescribed']['top'] == pytest.approx(-.30)
        assert last['outward_dirichlet_reaction']['left'] == pytest.approx(.15)


def test_insulated_constant():
    mesh = tagged_unit_square_mesh(3)
    problem, _ = manufactured_thermal('temporal')
    problem = replace(problem, source=lambda x, t: np.zeros(len(x)))
    result = solve_thermal(mesh, problem, dt=.02, steps=4)
    np.testing.assert_allclose(result.temperature, 2., atol=1e-13)
    np.testing.assert_allclose([d['heat'] for d in result.diagnostics], 3., atol=1e-13)


def test_backward_euler_first_order():
    mesh = tagged_unit_square_mesh(3)
    problem, _ = manufactured_thermal('temporal')
    results = [solve_thermal(mesh, problem, dt=.4/n, steps=n) for n in (4, 8, 16)]
    errors = [np.max(np.abs(r.temperature[-1]-(1+np.exp(.4)))) for r in results]
    assert min(a/b for a, b in zip(errors, errors[1:])) > 1.9


def test_thermal_invalid_inputs():
    mesh = tagged_unit_square_mesh(3)
    problem, _ = manufactured_thermal('diffusion')
    for material in (-1., np.nan, True, 1j):
        with pytest.raises(ValueError, match='conductivity'):
            replace(problem, conductivity=material)
    for dt in (-1., True, np.inf):
        with pytest.raises(ValueError, match='timestep'):
            solve_thermal(mesh, problem, dt=dt, steps=1)
    with pytest.raises(ValueError, match='unknown tags'):
        solve_thermal(mesh, replace(problem, outward_flux={'bogus': lambda *args: None}), dt=.01, steps=1)
    with pytest.raises(ValueError, match='source'):
        solve_thermal(mesh, replace(problem, source=lambda x, t: np.nan*np.ones(len(x))), dt=.01, steps=1)
    with pytest.raises(ValueError, match='velocity'):
        solve_thermal(mesh, problem, dt=.01, steps=1, velocity=lambda x, t: np.ones(len(x)))
    reversed_mesh = replace(mesh, triangles=mesh.triangles[:, ::-1])
    with pytest.raises(ValueError, match='clockwise'):
        solve_thermal(reversed_mesh, problem, dt=.01, steps=1)


def test_p2_velocity_time_interpolation_and_factorization():
    mesh = tagged_unit_square_mesh(3)
    space = taylor_hood_space(mesh)
    velocity = np.column_stack((space.points[:, 1]**2, np.zeros(len(space.points))))
    history = FlowVelocity(SimpleNamespace(space=space, times=np.array([0., .02]),
                                          velocity=np.array([velocity, 3*velocity])))
    np.testing.assert_allclose(history.coefficients(.01), 2*velocity)
    with pytest.raises(ValueError, match='outside'):
        history.coefficients(.025)
    problem, _ = manufactured_thermal('diffusion')
    native = solve_thermal(mesh, problem, dt=.01, steps=2, velocity=history)
    exact = solve_thermal(mesh, problem, dt=.01, steps=2,
        velocity=lambda x, t: np.column_stack(((1+100*t)*x[:, 1]**2, np.zeros(len(x)))))
    np.testing.assert_allclose(native.temperature, exact.temperature, atol=1e-13)
    assert native.factorizations == 2


def test_nested_transfer_patch():
    coarse, fine = tagged_unit_square_mesh(3), tagged_unit_square_mesh(6)
    ac, af = (2.+mesh.nodes@[.5, 2.] for mesh in (coarse, fine))
    np.testing.assert_allclose(p1_transfer(coarse, fine, ac), af, atol=1e-13)
    np.testing.assert_allclose(p1_transfer(coarse, fine, np.ones(len(ac))), 1., atol=1e-13)
    discrepancy = compare_levels(coarse, fine, ac, af)
    assert discrepancy['direct']['h1'] < 1e-12
    assert discrepancy['transferred']['l2'] < 1e-12


@pytest.mark.parametrize(('case', 'supg'), [('mixed', False), ('diffusion', False),
    ('advection', False), ('temporal', False), ('channel', False), ('channel', True)])
def test_independent_thermal(case, supg):
    if case == 'channel':
        mesh = heated_channel_mesh(3)
        problem, velocity = channel_thermal(), channel_velocity
    else:
        mesh = tagged_unit_square_mesh(3)
        problem, velocity = manufactured_thermal(case)
    result = solve_thermal(mesh, problem, dt=.02, steps=2, velocity=velocity, quadrature_order=7, supg=supg)
    try:
        fields, fluxes = verify_thermal(mesh, case, dt=.02, steps=2, supg=supg)
    except FEniCSxUnavailable as exc:
        pytest.skip(str(exc))
    np.testing.assert_allclose(result.temperature, fields, atol=1e-10, rtol=0.)
    for ours, reference in zip(result.diagnostics, fluxes):
        assert sum(ours['outward_dirichlet_reaction'].values()) == pytest.approx(
            reference['total_dirichlet_reaction'], abs=1e-10)
        for name in ('outward_conductive_gradient', 'outward_advective'):
            assert ours[name] == pytest.approx(reference[name], abs=1e-10)


def test_thermal_archive_parity_and_corruption(tmp_path):
    from physgraph.io.thermal_archive import (read_thermal_archive, thermal_archive_probe,
                                               write_thermal_archive)

    mesh = tagged_unit_square_mesh(3)
    space = taylor_hood_space(mesh)
    vel = np.column_stack((space.points[:, 1]**2, np.zeros(len(space.points))))
    flow = SimpleNamespace(space=space, times=np.array([0., .01]),
                           velocity=np.array([vel, vel]), pressure=mesh.nodes[None, :, 0])
    problem, _ = manufactured_thermal('mixed')
    result = solve_thermal(mesh, problem, dt=.01, steps=1)
    path = tmp_path/'thermal'
    write_thermal_archive(path, mesh, result, flow, {'case': 'patch'})
    meta, arrays = read_thermal_archive(path)
    point = np.array([[.3, .4]])
    assert list(arrays['pressure_time']) == [.01]
    np.testing.assert_allclose(thermal_archive_probe(meta, arrays, 'temperature', 1, point), [3.11])
    np.testing.assert_allclose(thermal_archive_probe(meta, arrays, 'velocity', 1, point), [[.16, 0.]])
    (path/'pressure.bin').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum mismatch'):
        read_thermal_archive(path)


def test_study_reports_spatial_h1_gate_with_standard_error_keys():
    from physgraph.experiments.thermal import _assess
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    gates = json.loads((root/'configs/experiments/thermal_channel_study.json').read_text())['criteria']
    rows = {}
    for n in (8, 16, 32):
        row = dict(id=str(n), case='diffusion', n=n, dt=.00125, minimum_area=1.,
                   max_prescribed_error=0., max_absolute_heat_balance=0., reference_max_nodal_error=0.,
                   reference_max_flux_error=0., reference_max_reaction_error=0.,
                   analytic=dict(absolute_l2=1./n**2, absolute_h1_seminorm=1./n))
        rows[row['id']] = (row, None, None)
    assert _assess(rows, {}, gates)['diffusion_order'] == {'l2': True, 'h1': True}
