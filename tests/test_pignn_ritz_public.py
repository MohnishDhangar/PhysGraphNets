"""Scalar public inference and fixed-operator reuse regressions."""
from dataclasses import replace
import hashlib

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from physgraph.core.torch_runtime import cpu_runtime
from physgraph.core.types import Mesh2D
from physgraph.datasets.pignn import build_instance
from physgraph.fem.elliptic import prepare_elliptic_forcing, solve
from physgraph.inference.ritz import RitzPredictor
from physgraph.mesh.nonuniform import graded_square_mesh
from physgraph.models.ritz import RitzOperator


def _fixture(tmp_path, group, *, dtype=torch.float64):
    basis = dict(degree=3,sine_modes=2)
    rank = 13
    model = RitzOperator(rank,8)
    raw = dict(model=model.state_dict(),transforms={group:torch.eye(rank,dtype=dtype)},
               config=dict(basis=basis,width=8))
    path = tmp_path/'ritz.pt'
    torch.save(raw,path)
    return path,hashlib.sha256(path.read_bytes()).hexdigest()


def _rename(mesh):
    order = np.random.default_rng(918).permutation(len(mesh.nodes))
    inverse = np.argsort(order)
    edges = None if mesh.boundary_edges is None else inverse[mesh.boundary_edges]
    return Mesh2D(mesh.nodes[order],inverse[mesh.triangles],mesh.boundary[order],edges,mesh.boundary_edge_tags),inverse


@pytest.mark.parametrize('group,spec',[
    (('graded_square','right_neumann'),dict(family='square',geometry={'grading':1.42},
                                          physics={'boundary_mode':'right_neumann','reaction':.31})),
    (('annulus','inner_neumann'),dict(family='annulus',geometry={'inner_radius':.42},
                                     physics={'boundary_mode':'inner_neumann'})),
])
def test_public_inference_constraints_shift_reuse_and_relabeling(tmp_path,monkeypatch,group,spec):
    from physgraph.fem import elliptic
    def unexpected(*args,**kwargs):
        raise AssertionError('numerical solve entered raw inference')

    monkeypatch.setattr(elliptic,'solve',unexpected)
    for routine in ('solve','cholesky','lstsq','eigh'):
        monkeypatch.setattr(torch.linalg,routine,unexpected)
    with cpu_runtime(1):
        predictor = RitzPredictor.load(*_fixture(tmp_path,group))
        _,mesh,case = build_instance(spec,7)
        problem = case.problem
        kwargs = dict(family=group[0],boundary_mode=group[1])
        values = predictor.predict(mesh,problem,**kwargs)
        assert values.dtype == np.float64 and np.isfinite(values).all()
        prepared = predictor.prepare(mesh,problem,**kwargs)
        mask = prepared.query.operator.prescribed.numpy()
        np.testing.assert_array_equal(values[mask],problem.boundary.dirichlet(mesh.nodes[mask]))
        assert np.max(np.abs(values[mask])) > .1
        renumbered,index = _rename(mesh)
        np.testing.assert_allclose(predictor.predict(renumbered,problem,**kwargs)[index],values,atol=1e-10,rtol=1e-10)

        shift = .51
        moved = replace(problem,forcing=lambda p:problem.forcing(p)+shift*problem.reaction(p),
                        boundary=replace(problem.boundary,dirichlet=lambda p:problem.boundary.dirichlet(p)+shift))
        np.testing.assert_allclose(predictor.predict(mesh,moved,**kwargs),values+shift,atol=1e-10,rtol=1e-10)
        cache = predictor.prepare_forcing(mesh,problem,**kwargs)
        forcing = lambda p:problem.forcing(p)+.2*np.sin(p[:,0])
        cold = predictor.predict(mesh,replace(problem,forcing=forcing),**kwargs)
        np.testing.assert_allclose(predictor.predict_forcing(cache,forcing),cold,atol=1e-10,rtol=1e-10)
        # Outward conormal contributes to the prepared weak load with positive sign.
        flux = prepared.query.operator.boundary_load.numpy()
        assert np.any(flux != 0)
        off = replace(problem,boundary=replace(problem.boundary,neumann=lambda p,_:np.zeros(len(p))))
        without = predictor.prepare(mesh,off,**kwargs).query.operator
        np.testing.assert_allclose(
            prepared.query.operator.residual(torch.zeros(len(mesh.nodes),dtype=torch.float64),free_only=False).numpy()
            -without.residual(torch.zeros(len(mesh.nodes),dtype=torch.float64),free_only=False).numpy(),-flux,atol=1e-14)


def test_public_checkpoint_and_observation_rejections(tmp_path):
    path,digest = _fixture(tmp_path,('square','right_neumann'))
    with pytest.raises(ValueError,match='SHA-256'):
        RitzPredictor.load(path,'0'*64)
    predictor = RitzPredictor.load(path,digest)
    _,mesh,case = build_instance({'boundary_mode':'right_neumann'},3)
    with pytest.raises(ValueError,match='at n=5'):
        predictor.predict(mesh,case.problem,family='square',boundary_mode='right_neumann',
                          observation_mesh=graded_square_mesh(4,grading=1.))
    with pytest.raises(ValueError,match='no transform'):
        predictor.predict(mesh,case.problem,family='square',boundary_mode='dirichlet')
    clockwise = Mesh2D(mesh.nodes,mesh.triangles[:,::-1],mesh.boundary)
    with pytest.raises(ValueError,match='positive CCW'):
        predictor.predict(clockwise,case.problem,family='square',boundary_mode='right_neumann')
    wrong = _fixture(tmp_path,('square','right_neumann'),dtype=torch.float32)
    with pytest.raises(ValueError,match='CPU float64 transform'):
        RitzPredictor.load(*wrong)


def test_prepared_sparse_solver_agrees_with_independent_cold_solver():
    _,mesh,case = build_instance({'boundary_mode':'right_neumann','reaction':.7},7)
    problem = case.problem
    cache = prepare_elliptic_forcing(mesh,problem)
    forcing = lambda x:problem.forcing(x)+np.cos(x[:,1])
    cold = solve(mesh,replace(problem,forcing=forcing))
    np.testing.assert_allclose(cache.predict(forcing),cold.values,rtol=1e-12,atol=1e-12)
