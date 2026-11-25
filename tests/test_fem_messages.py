import numpy as np
import pytest
torch = pytest.importorskip('torch')
from physgraph.models.fem_messages import local_fem_correction
from physgraph.losses.weak_form import prepare_weak_form
from physgraph.datasets.pignn import build_instance
from physgraph.fem.elliptic import solve


@pytest.mark.parametrize('family', ['square', 'annulus', 'cylinder'])
def test_correction_energy_gradients_and_exact_boundary(family):
    _, mesh, case = build_instance({'family': family}, 3)
    operator = prepare_weak_form(mesh, case.problem)
    x = torch.linspace(-.5, .5, len(mesh.nodes), dtype=torch.float64, requires_grad=True)
    old = operator.loss(x).item()
    for steps in (1, 4, 8):
        y = local_fem_correction(x, operator, steps)
        assert operator.loss(y).item() < old
        assert torch.equal(y[operator.prescribed], operator.values[operator.prescribed])
    fem = torch.tensor(solve(mesh, case.problem).values)
    torch.testing.assert_close(local_fem_correction(fem, operator), fem, atol=1e-13, rtol=1e-13)
    if family == 'square':
        assert torch.autograd.gradcheck(lambda z: local_fem_correction(z, operator, 2), (x,))


def test_two_level_energy_gradcheck_and_permutation():
    from physgraph.models.fem_messages import two_level_correction
    from physgraph.core.types import Mesh2D
    _, mesh, case = build_instance({'family': 'square'}, 4)
    operator = prepare_weak_form(mesh, case.problem)
    nodes = torch.tensor(mesh.nodes)
    x = torch.linspace(-1, 1, len(nodes), dtype=torch.float64, requires_grad=True)
    result = two_level_correction(x, operator, nodes)
    assert operator.loss(result).item() <= operator.loss(x).item()
    assert torch.autograd.gradcheck(lambda z: two_level_correction(z, operator, nodes), (x,))
    permutation = np.random.default_rng(2).permutation(len(nodes))
    inverse = np.argsort(permutation)
    renamed = Mesh2D(mesh.nodes[permutation], inverse[mesh.triangles], mesh.boundary[permutation])
    other = prepare_weak_form(renamed, case.problem)
    changed = two_level_correction(x[permutation], other, nodes[permutation])
    torch.testing.assert_close(changed, result[permutation], atol=2e-13, rtol=2e-13)


def test_residual_controlled_pcg_and_growing_galerkin_hierarchy():
    from physgraph.models.fem_messages import (conjugate_gradient_correction,
        multilevel_pcg_correction, prepare_multilevel_hierarchy)
    _, mesh, case = build_instance({'family': 'cylinder'}, 4)
    operator = prepare_weak_form(mesh, case.problem)
    nodes = torch.tensor(mesh.nodes)
    zero = torch.zeros_like(operator.values)
    plain, plain_stats = conjugate_gradient_correction(zero, operator, rtol=1e-9)
    accelerated, multi_stats = multilevel_pcg_correction(zero, operator, nodes, rtol=1e-9)
    assert plain_stats['converged'] and multi_stats['converged']
    assert multi_stats['iterations'] < plain_stats['iterations']
    assert multi_stats['relative_rhs_residual'] <= 1e-9
    assert multi_stats['hierarchy_sizes'][0] == len(operator.free)
    assert all(a > b for a, b in zip(multi_stats['hierarchy_sizes'], multi_stats['hierarchy_sizes'][1:]))
    torch.testing.assert_close(accelerated, plain, atol=2e-8, rtol=2e-8)
    assert torch.equal(accelerated[operator.prescribed], operator.values[operator.prescribed])


def test_growing_galerkin_v_cycle_stops_on_residual():
    from physgraph.models.fem_messages import multilevel_fem_correction
    _, mesh, case = build_instance({'family': 'cylinder'}, 4)
    operator = prepare_weak_form(mesh, case.problem)
    field, stats = multilevel_fem_correction(torch.zeros_like(operator.values), operator,
                                              torch.tensor(mesh.nodes), rtol=1e-6,
                                              max_cycles=80)
    assert stats['converged']
    assert stats['relative_rhs_residual'] <= 1e-6
    assert stats['hierarchy_sizes'][0] == len(operator.free)
    assert len(stats['hierarchy_sizes']) >= 3
    assert torch.equal(field[operator.prescribed], operator.values[operator.prescribed])


@pytest.mark.parametrize('spec', [
    {'family': 'square', 'physics': {'boundary_mode': 'right_neumann'}},
    {'family': 'annulus', 'physics': {'boundary_mode': 'inner_neumann'}},
])
def test_residual_solvers_preserve_mixed_boundary_solution(spec):
    from physgraph.models.fem_messages import multilevel_pcg_correction
    _, mesh, case = build_instance(spec, 3)
    operator = prepare_weak_form(mesh, case.problem)
    zero = torch.zeros_like(operator.values)
    field, stats = multilevel_pcg_correction(zero, operator, torch.tensor(mesh.nodes), rtol=1e-9)
    assert stats['converged']
    assert stats['relative_rhs_residual'] <= 1e-9
    assert torch.equal(field[operator.prescribed], operator.values[operator.prescribed])
    torch.testing.assert_close(field, torch.tensor(solve(mesh, case.problem).values), atol=2e-8, rtol=2e-8)


def test_multilevel_pcg_is_node_permutation_equivariant():
    from physgraph.models.fem_messages import multilevel_pcg_correction
    from physgraph.core.types import Mesh2D
    _, mesh, case = build_instance({'family': 'cylinder'}, 3)
    operator = prepare_weak_form(mesh, case.problem)
    nodes = torch.tensor(mesh.nodes)
    zero = torch.zeros_like(operator.values)
    field, _ = multilevel_pcg_correction(zero, operator, nodes, rtol=1e-9)
    permutation = np.random.default_rng(7).permutation(len(nodes))
    inverse = np.argsort(permutation)
    renamed = Mesh2D(mesh.nodes[permutation], inverse[mesh.triangles], mesh.boundary[permutation],
                     inverse[mesh.boundary_edges], mesh.boundary_edge_tags)
    other_operator = prepare_weak_form(renamed, case.problem)
    changed, _ = multilevel_pcg_correction(torch.zeros_like(other_operator.values), other_operator,
                                            nodes[permutation], rtol=1e-9)
    torch.testing.assert_close(changed, field[permutation], atol=2e-8, rtol=2e-8)


def test_solver_residual_scaling_is_stable_below_absolute_tolerance():
    from dataclasses import replace
    from physgraph.models.fem_messages import (conjugate_gradient_correction,
        multilevel_fem_correction, multilevel_pcg_correction)
    _, mesh, case = build_instance({'family': 'square'}, 3)
    operator = prepare_weak_form(mesh, case.problem)
    factor = 1e-18
    tiny = replace(operator, loads=operator.loads*factor,
                   boundary_load=operator.boundary_load*factor,
                   values=operator.values*factor)
    zero = torch.zeros_like(tiny.values)
    nodes = torch.tensor(mesh.nodes)
    solvers = (
        conjugate_gradient_correction(zero, tiny, rtol=1e-9, atol=1e-12),
        multilevel_fem_correction(zero, tiny, nodes, rtol=1e-9, atol=1e-12),
        multilevel_pcg_correction(zero, tiny, nodes, rtol=1e-9, atol=1e-12),
    )
    for field, stats in solvers:
        assert stats['converged']
        assert stats['rhs_norm'] < 1e-12
        assert stats['relative_rhs_residual'] <= 1e-9
        assert torch.equal(field[tiny.prescribed], tiny.values[tiny.prescribed])
