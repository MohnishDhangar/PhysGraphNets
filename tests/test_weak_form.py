import numpy as np
import pytest

torch = pytest.importorskip('torch')
from physgraph.losses.weak_form import prepare_weak_form, element_residual
from physgraph.mesh.structured import unit_square_mesh
from physgraph.physics.diffusion import get_elliptic_case
from physgraph.fem.assembly import assemble
from physgraph.fem.elliptic import solve


@pytest.mark.parametrize('case', ['affine_diffusion', 'variable_sine', 'mixed_polynomial'])
@pytest.mark.parametrize('n', [3, 6])
def test_independent_residual_and_fem_recovery(case, n):
    mesh = unit_square_mesh(n)
    problem = get_elliptic_case(case).problem
    weak = prepare_weak_form(mesh, problem)
    reference = assemble(mesh, problem)
    values = torch.linspace(-1, 2, len(mesh.nodes), dtype=torch.float64)
    expected = reference.stiffness @ weak.constrain(values).numpy()-reference.load
    np.testing.assert_allclose(weak.residual(values).numpy(), expected[weak.free], atol=2e-14)
    fem = solve(mesh, problem)
    u = torch.tensor(fem.values)
    assert weak.loss(u).item() < 1e-27
    assert weak.loss(u, 'mass').item() < 1e-26
    if case == 'affine_diffusion':
        np.testing.assert_allclose(fem.values, get_elliptic_case(case).reference.exact(mesh.nodes), atol=2e-14)


def test_gradcheck_and_independent_finite_difference():
    generator = torch.Generator().manual_seed(9)
    args = [torch.randn(shape, dtype=torch.float64, generator=generator, requires_grad=True)
            for shape in ((2, 3), (2, 3, 3), (2, 3))]
    assert torch.autograd.gradcheck(element_residual, tuple(args))
    weak = prepare_weak_form(unit_square_mesh(3), get_elliptic_case('mixed_polynomial').problem)
    u = torch.randn(len(weak.values), dtype=torch.float64, generator=generator, requires_grad=True)
    assert torch.autograd.gradcheck(weak.residual, (u,))
    for norm in ('energy', 'mass', 'potential'):
        assert torch.autograd.gradcheck(lambda x: weak.loss(x, norm), (u,))
        gradient, = torch.autograd.grad(weak.loss(u, norm), u)
        for i in range(len(u)):
            shift = torch.zeros_like(u); shift[i] = 1e-5
            fd = (weak.loss(u.detach()+shift, norm)-weak.loss(u.detach()-shift, norm))/2e-5
            assert gradient[i].item() == pytest.approx(fd.item(), abs=2e-8, rel=2e-6)
        assert torch.equal(gradient[weak.prescribed], torch.zeros_like(gradient[weak.prescribed]))
    assert torch.equal(weak.constrain(u)[weak.prescribed], weak.values[weak.prescribed])


def test_signed_potential_gradient_and_fem_energy_gap():
    mesh = unit_square_mesh(3)
    problem = get_elliptic_case('mixed_polynomial').problem
    weak = prepare_weak_form(mesh, problem)
    fem = solve(mesh, problem)
    assert torch.any(weak.boundary_load != 0)
    assert torch.all(weak.values[weak.prescribed] > 0)

    prediction = torch.linspace(-1., 2., len(mesh.nodes), dtype=torch.float64, requires_grad=True)
    field = weak.constrain(prediction).detach().numpy()
    residual = fem.assembly.stiffness @ field - fem.assembly.load
    gradient, = torch.autograd.grad(weak.potential(prediction), prediction)
    np.testing.assert_allclose(gradient[weak.free], residual[weak.free], atol=2e-14)
    assert torch.count_nonzero(gradient[weak.prescribed]) == 0
    np.testing.assert_array_equal(field[weak.prescribed], fem.values[weak.prescribed])

    fem_values = torch.tensor(fem.values)
    expected_potential = .5*field @ (fem.assembly.stiffness @ field) - fem.assembly.load @ field
    assert weak.potential(prediction).item() == pytest.approx(expected_potential, abs=1e-13)
    gap = weak.loss(prediction, 'potential') - weak.loss(fem_values, 'potential')
    torch.testing.assert_close(gap, weak.loss(prediction, 'energy').detach(), rtol=1e-12, atol=1e-14)
    potential_gradient, = torch.autograd.grad(weak.loss(prediction, 'potential'), prediction)
    energy_gradient, = torch.autograd.grad(weak.loss(prediction, 'energy'), prediction)
    torch.testing.assert_close(potential_gradient, energy_gradient, rtol=1e-12, atol=1e-14)


def test_potential_on_mesh_above_dense_limit(monkeypatch):
    def forbid_cholesky(*args, **kwargs):
        pytest.fail('potential requested a dense Cholesky factor')

    monkeypatch.setattr(torch.linalg, 'cholesky', forbid_cholesky)
    problem = get_elliptic_case('mixed_polynomial').problem
    weak = prepare_weak_form(unit_square_mesh(34), problem, energy_limit=0)
    assert len(weak.free) > 1024 and weak.cholesky is None
    prediction = torch.zeros_like(weak.values, requires_grad=True)
    loss = weak.loss(prediction, 'potential')
    gradient, = torch.autograd.grad(loss, prediction)
    assert torch.isfinite(loss) and torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient[weak.free], 2*weak.residual(prediction)/weak.scale)


def test_energy_norm_identity_scaling_and_mesh_refinement():
    norms = []
    for n in (4, 8, 16):
        mesh = unit_square_mesh(n)
        case = get_elliptic_case('variable_sine')
        weak = prepare_weak_form(mesh, case.problem)
        fem = solve(mesh, case.problem)
        e = np.sin(np.pi*mesh.nodes[:, 0])*np.sin(np.pi*mesh.nodes[:, 1])
        e[weak.prescribed] = 0
        u = torch.tensor(fem.values+e)
        energy = e @ (fem.assembly.stiffness @ e)
        assert weak.loss(u).item()*weak.scale == pytest.approx(energy, rel=1e-12)
        norms.append(weak.loss(u).item())
    assert max(norms)/min(norms) < 1.2
    from dataclasses import replace
    problem = case.problem
    scaled = replace(problem, diffusion=lambda p: 17*problem.diffusion(p),
                     reaction=lambda p: 17*problem.reaction(p), forcing=lambda p: 17*problem.forcing(p))
    other = prepare_weak_form(mesh, scaled)
    assert other.loss(u).item() == pytest.approx(weak.loss(u).item(), rel=1e-12)


def test_permutation_and_graph_isolation():
    from physgraph.core.types import Mesh2D
    mesh = unit_square_mesh(3)
    problem = get_elliptic_case('mixed_polynomial').problem
    weak = prepare_weak_form(mesh, problem)
    perm = np.random.default_rng(4).permutation(len(mesh.nodes))
    inverse = np.argsort(perm)
    renamed = Mesh2D(mesh.nodes[perm], inverse[mesh.triangles], mesh.boundary[perm])
    other = prepare_weak_form(renamed, problem)
    u = torch.arange(len(mesh.nodes), dtype=torch.float64)/len(mesh.nodes)
    np.testing.assert_allclose(other.residual(u[perm], free_only=False), weak.residual(u, free_only=False)[perm], atol=1e-14)
    assert other.loss(u[perm]).item() == pytest.approx(weak.loss(u).item())
    v = u.clone().requires_grad_()
    first = weak.loss(v)
    second = other.loss(u[perm])
    grad, = torch.autograd.grad((first+second)/2, v)
    independent = u.clone().requires_grad_()
    expected, = torch.autograd.grad(weak.loss(independent)/2, independent)
    torch.testing.assert_close(grad, expected)


def test_orientation_and_bounded_energy_factorization():
    from physgraph.core.types import Mesh2D
    mesh = unit_square_mesh(3)
    problem = get_elliptic_case('variable_sine').problem
    bad = Mesh2D(mesh.nodes, mesh.triangles[:, ::-1], mesh.boundary)
    with pytest.raises(ValueError, match='CCW'):
        prepare_weak_form(bad, problem)
    weak = prepare_weak_form(mesh, problem, energy_limit=0)
    with pytest.raises(ValueError, match='not prepared'):
        weak.loss(torch.zeros_like(weak.values))
    assert torch.isfinite(weak.loss(torch.zeros_like(weak.values), 'mass'))


def test_label_free_nodal_optimization_recovers_fem():
    mesh = unit_square_mesh(3)
    problem = get_elliptic_case('mixed_polynomial').problem
    weak = prepare_weak_form(mesh, problem)
    values = torch.zeros_like(weak.values, requires_grad=True)
    optimizer = torch.optim.LBFGS([values], max_iter=100, tolerance_grad=1e-13,
                                tolerance_change=1e-16, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = weak.loss(values)
        loss.backward()
        return loss
    optimizer.step(closure)
    # Independent solution is first computed after residual optimization.
    fem = solve(mesh, problem)
    np.testing.assert_allclose(weak.constrain(values).detach(), fem.values, atol=2e-7)
    assert weak.loss(values).item() < 1e-16


def test_nonaffine_boundary_and_coefficient_admissibility():
    from dataclasses import replace
    case = get_elliptic_case('mixed_polynomial')
    mesh = unit_square_mesh(4)
    weak = prepare_weak_form(mesh, case.problem)
    u = torch.zeros_like(weak.values, requires_grad=True)
    np.testing.assert_array_equal(weak.constrain(u).detach()[weak.prescribed],
                                  case.reference.exact(mesh.nodes[weak.prescribed]))
    for field, value in (('diffusion', 0.), ('reaction', -1.)):
        problem = replace(case.problem, **{field: lambda p: np.full(len(p), value)})
        with pytest.raises(ValueError, match='positive diffusion'):
            prepare_weak_form(mesh, problem)


@pytest.mark.parametrize('mode', ['inner_neumann', 'outer_neumann'])
def test_hole_boundary_normals_and_flux_against_independent_fem(mode):
    from physgraph.mesh.annulus import annulus_mesh
    from physgraph.physics.annulus import radial_log_case
    mesh = annulus_mesh(2, 12)
    problem = radial_log_case(boundary_mode=mode).problem
    weak = prepare_weak_form(mesh, problem)
    a = assemble(mesh, problem)
    values = torch.linspace(1, 3, len(mesh.nodes), dtype=torch.float64)
    residual = a.stiffness @ weak.constrain(values).numpy()-a.load
    np.testing.assert_allclose(weak.residual(values), residual[weak.free], atol=2e-14)
