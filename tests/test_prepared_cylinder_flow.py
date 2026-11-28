"""Physical, external-assembly and archive checks for prepared CPU flow."""
from importlib.util import find_spec

import numpy as np
import pytest

from physgraph.evaluation.split_flow import SplitCylinderDiagnostics
from physgraph.evaluation.stokes import stokes_boundary_integrals
from physgraph.experiments.cylinder_split import run_split_cylinder
from physgraph.fem.navier_stokes import solve_navier_stokes
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.split_flow import SplitFlow
from physgraph.fem.stokes import StokesResult
from physgraph.io.flow_archive import _load
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase

pytestmark = pytest.mark.skipif(find_spec('dolfinx') is None, reason='optional FEniCSx/PETSc CPU environment')


@pytest.mark.parametrize('oseen,direct', [(False, False), (False, True), (True, False), (True, True)])
def test_manufactured_divergence_free_shear_and_pressure_datum(oseen, direct):
    mesh = tagged_unit_square_mesh(3)
    viscosity = .1

    def velocity(points, time):
        y = points[:, 1]
        return np.column_stack((time*(1+y-y*y), np.zeros(len(y))))

    def force(ufl, domain, time):
        y = ufl.SpatialCoordinate(domain)[1]
        return ufl.as_vector((1+y-y*y+2*viscosity*time-1, 0.))

    solver = SplitFlow(mesh, dt=.015, viscosity=viscosity, forcing=force, oseen=oseen, direct=direct,
                       boundary_velocity={tag: velocity for tag in ('left', 'bottom', 'top')})
    initial_u = np.zeros_like(solver.space.points)
    exact_p = 1-mesh.nodes[:, 0]
    solver.load_history(0, initial_u, initial_u, exact_p)
    for step in range(1, 5):
        row = solver.step()
        u, p = solver.fields()
        assert row['time'] == row['pressure_time'] == step*.015
        np.testing.assert_allclose(u, velocity(solver.space.points, row['time']), rtol=0., atol=1e-8)
        np.testing.assert_allclose(p, exact_p, rtol=0., atol=5e-8)
        assert row['boundary_error'] == row['outlet_pressure'] == 0.
        assert row['weak_divergence'] < 1e-8
        assert all(row[key]['reason'] > 0 for key in ('momentum', 'pressure', 'correction'))


def test_oseen_surface_force_and_flux_against_native_triangle_integration():
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case, 2)
    solver = SplitFlow(mesh, dt=.01, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                       oseen=True)
    diagnostic = SplitCylinderDiagnostics(solver, case)
    row = solver.step(diagnostics=lambda: diagnostic.measure(*solver.fields()))
    u, p = solver.fields()
    frame = StokesResult(solver.space, u, p, dict(body_force=[0., 0.]), case.viscosity, 'laplacian')
    facets = stokes_boundary_integrals(frame)
    np.testing.assert_allclose([row['drag'], row['lift']],
                               -np.array(facets['by_tag']['cylinder']['force_on_fluid'])/case.force_scale,
                               atol=1e-12, rtol=0.)
    assert row['drag'] > 0
    assert row['inlet_flux'] < 0 < row['outlet_flux']
    assert row['net_flux'] == pytest.approx(facets['net_flux'], abs=1e-12)


def test_prepared_monolithic_bdf2_agrees_with_scipy_and_independent_snes():
    from physgraph.verification.navier_stokes import compare_navier_stokes

    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case, 2)
    kwargs = dict(viscosity=case.viscosity, dt=.015, dirichlet_tags=case.dirichlet_tags,
                  tractions=case.tractions, viscous_form='laplacian', quadrature_order=4)
    reference = solve_navier_stokes(mesh, case.zero, case.boundary_velocity, case.zero, steps=3, **kwargs)
    assert compare_navier_stokes(reference, case)['passed']
    solver = PreparedBDF2(mesh, case, .015)
    diagnostic = SplitCylinderDiagnostics(solver.layout, case, monolithic=True)
    for i in range(1, 4):
        row = solver.step(diagnostics=lambda: diagnostic.measure(*solver.fields()))
        u, p = solver.fields()
        np.testing.assert_allclose(u, reference.velocity[i], rtol=0., atol=1e-9)
        np.testing.assert_allclose(p, reference.pressure[i-1], rtol=0., atol=1e-9)
        target = reference.frame(i)
        np.testing.assert_allclose([row['drag'], row['lift']],
                                   -target.velocity_reactions[diagnostic.obstacle].sum(axis=0)/case.force_scale,
                                   rtol=0., atol=1e-9)
        assert row['weak_divergence'] < 1e-8
        assert row['preconditioner_switch'] == (i <= 2)


@pytest.mark.parametrize('monolithic', [False, True])
def test_prepared_resume_exact_history_rejects_incompatible_and_corrupt_prefix(tmp_path, monolithic):
    opts = dict(level=2, dt=.02, chunk_steps=1, oseen=not monolithic, monolithic=monolithic)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    run_split_cylinder(output=full, final_time=.08, **opts)
    run_split_cylinder(output=resumed, final_time=.02, **opts)
    run_split_cylinder(output=resumed, final_time=.08, resume=True, **opts)
    for i, archive in enumerate(sorted(resumed.glob('chunk_*.npz')), 1):
        a, b = _load(archive), _load(full/archive.name)
        for field in ('velocity', 'pressure', 'velocity_times', 'pressure_times'):
            np.testing.assert_array_equal(a[field], b[field])
        if i == 1:
            assert a['velocity_times'][0] == 0.
            assert a['pressure_times'][0] == .02
    for mismatch in (dict(dt=.01), dict(level=3), dict(oseen=False, monolithic=False)):
        with pytest.raises(ValueError, match='incompatible'):
            run_split_cylinder(output=resumed, final_time=.08, resume=True, **(opts | mismatch))
    first = sorted(resumed.glob('chunk_*.npz'))[0]
    with np.load(first, allow_pickle=False) as archive:
        changed = dict(archive)
    changed['pressure'][0, 1] += .1
    np.savez(first, **changed)
    with pytest.raises(ValueError, match='checksum'):
        run_split_cylinder(output=resumed, final_time=.08, resume=True, **opts)


def test_fem_load_transfer_and_seeded_graph_conservation():
    torch = pytest.importorskip('torch')
    from physgraph.experiments.flow_closure import BoundedClosure, manufactured_transfer_check
    from physgraph.models.flow_closure import MomentumGraph
    from physgraph.training.flow_closure import fit_momentum_closure
    from physgraph.fem.stokes import taylor_hood_space

    assert manufactured_transfer_check()['passed']
    graph = MomentumGraph(taylor_hood_space(tagged_unit_square_mesh(2)))
    features = graph.features(graph.points.numpy(), 1., .001, .1)
    target = torch.zeros_like(graph.points)
    args = dict(seed=7, epochs=2, learning_rate=.0002)
    first, losses = fit_momentum_closure([(graph, features, target)], **args)
    second, repeated = fit_momentum_closure([(graph, features, target)], **args)
    assert losses == repeated
    with torch.no_grad():
        answer = first(graph, features)
        torch.testing.assert_close(answer, second(graph, features), rtol=0., atol=0.)
        torch.testing.assert_close(answer.sum(dim=0), torch.zeros(2, dtype=torch.float64), rtol=0., atol=1e-12)

    from types import SimpleNamespace

    closure = BoundedClosure(graph, first, CylinderFlowCase(), .5, horizon_time=.1)
    with pytest.raises(ValueError, match='outside'):
        closure(SimpleNamespace(time=SimpleNamespace(value=.11)))


def test_scalar_oseen_reuses_one_operator_and_passes_discrete_vector_parity():
    case = CylinderFlowCase()
    mesh = cylinder_flow_mesh(case, 3)
    options = dict(dt=.01, viscosity=case.viscosity, boundary_velocity=case.boundary_velocity,
                   oseen=True, direct=True, lagged_factor=True)
    vector = SplitFlow(mesh, **options)
    scalar = SplitFlow(mesh, scalar_momentum=True, **options)
    for step in range(1, 5):
        vector.step()
        row = scalar.step()
        for a, b in zip(vector.fields(), scalar.fields()):
            np.testing.assert_allclose(a, b, rtol=0., atol=1e-8)
        assert len(row['momentum']['components']) == 2
        assert row['momentum']['preconditioner_switch'] == (step <= 2)


def test_scalar_factor_restart_preserves_fields_when_last_chunk_is_short(tmp_path):
    options = dict(level=2, dt=.02, chunk_steps=3, oseen=True, direct=True,
                   lagged_factor=True, scalar_momentum=True)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    run_split_cylinder(output=full, final_time=.12, **options)
    run_split_cylinder(output=resumed, final_time=.02, **options)
    run_split_cylinder(output=resumed, final_time=.12, resume=True, **options)

    def solved(path, field):
        chunks = [_load(file) for file in sorted(path.glob('chunk_*.npz'))]
        offset = 1 if field.startswith('velocity') else 0
        return np.concatenate([chunk[field][offset:] for chunk in chunks])

    for name in ('velocity', 'pressure'):
        np.testing.assert_allclose(solved(full, name), solved(resumed, name), atol=1e-8, rtol=0.)
        np.testing.assert_array_equal(solved(full, name+'_times'), solved(resumed, name+'_times'))
