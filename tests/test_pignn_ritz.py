"""Consistency tests for boundary-conforming energy projection."""
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.datasets.pignn import build_instance
from physgraph.fem.elliptic import solve
from physgraph.graph.ritz_basis import prepare_ritz_graph
from physgraph.models.ritz import RitzOperator, energy_increment


@pytest.mark.parametrize('boundary_mode',['dirichlet','right_neumann'])
def test_projected_energy_and_fe_minimizer(boundary_mode):
    _,mesh,case = build_instance(dict(boundary_mode=boundary_mode,reaction=.3),3)
    with cpu_runtime(1):
        graph = prepare_ritz_graph(mesh,case.problem,degree=6,sine_modes=3)
        assert graph.operator.cholesky is None
        assert torch.count_nonzero(graph.basis[graph.operator.prescribed]) == 0
        torch.testing.assert_close(graph.stiffness,graph.stiffness.T)
        vector = torch.linspace(-.1,.1,len(graph.load),dtype=torch.float64).requires_grad_()
        field = graph.offset+graph.basis @ vector
        expected = 2*(graph.operator.potential(field)-graph.operator.potential(graph.offset))/graph.operator.scale
        scale = torch.tensor([graph.operator.scale],dtype=torch.float64)
        actual = energy_increment(vector[None],graph.stiffness[None],graph.load[None],scale).sum()
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,vector)[0],torch.autograd.grad(expected,vector)[0])
        optimum = torch.linalg.lstsq(graph.stiffness,graph.load,rcond=1e-10,driver='gelsd').solution
        np.testing.assert_allclose(graph.offset.numpy()+graph.basis.numpy() @ optimum.numpy(),
                                   solve(mesh,case.problem).values,atol=1e-8)


def test_learned_forward_preserves_constant_shift_without_a_solve(monkeypatch):
    _,mesh,case = build_instance(dict(boundary_mode='right_neumann',reaction=.3),5)
    problem = case.problem
    shift = .8
    shifted = replace(problem,forcing=lambda p:problem.forcing(p)+shift*problem.reaction(p),
                      boundary=replace(problem.boundary,dirichlet=lambda p:problem.boundary.dirichlet(p)+shift))
    with cpu_runtime(1):
        original,moved = (prepare_ritz_graph(mesh,p,degree=4,sine_modes=2) for p in (problem,shifted))
        model = RitzOperator(len(original.load),12)
        def unexpected(*_args, **_kwargs):
            raise AssertionError('solve entered learned forward pass')
        for name in ('solve','cholesky','lstsq','eigh'):
            monkeypatch.setattr(torch.linalg,name,unexpected)
        a,b = [graph.offset+graph.basis @ model(graph.stiffness[None],graph.load[None])[0] for graph in (original,moved)]
        torch.testing.assert_close(b-a,torch.full_like(a,shift),atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(a[original.operator.prescribed], original.operator.values[original.operator.prescribed],
                                   atol=0,rtol=0)
