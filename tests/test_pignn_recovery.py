from dataclasses import replace
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from physgraph.datasets.pignn import build_instance
from physgraph.training.pignn import prepare_sample, train
from physgraph.evaluation.pignn import evaluate_prediction
from physgraph.fem.elliptic import solve


def test_zero_reference_metrics_are_finite():
    identity, mesh, case = build_instance({'family': 'square', 'physics': {
        'offset': 0., 'slope_x': 0., 'slope_y': 0., 'amplitude_1': 0., 'amplitude_2': 0.}}, 3)
    sample = prepare_sample(identity, mesh, case.problem)
    metrics, _ = evaluate_prediction(sample, case, np.zeros(len(mesh.nodes)))
    assert metrics['relative_fem_l2'] == 0
    assert metrics['relative_fem_h1'] == 0


def test_nodal_features_cannot_identify_sub_element_forcing():
    _, mesh, case = build_instance({'family': 'square', 'physics': {
        'offset': 0., 'slope_x': 0., 'slope_y': 0., 'amplitude_1': 0., 'amplitude_2': 0.,
        'reaction': 0., 'diffusion_x': 0., 'diffusion_y': 0.}}, 3)
    zero = case.problem
    alias = replace(zero, forcing=lambda p: np.sin(3*np.pi*p[:, 0])**2*np.sin(3*np.pi*p[:, 1])**2)
    first = prepare_sample('zero', mesh, zero)
    second = prepare_sample('alias', mesh, alias)
    torch.testing.assert_close(first.nodes, second.nodes, atol=1e-24, rtol=0)
    assert np.max(np.abs(solve(mesh, alias).values-solve(mesh, zero).values)) > .005


def test_quadrature_operator_features_resolve_nodal_forcing_alias():
    _, mesh, case = build_instance({'family': 'square', 'physics': {
        'offset': 0., 'slope_x': 0., 'slope_y': 0., 'amplitude_1': 0., 'amplitude_2': 0.,
        'reaction': 0., 'diffusion_x': 0., 'diffusion_y': 0.}}, 3)
    alias = replace(case.problem, forcing=lambda p: np.sin(3*np.pi*p[:, 0])**2*np.sin(3*np.pi*p[:, 1])**2)
    first = prepare_sample('zero', mesh, case.problem, operator_features=True)
    second = prepare_sample('alias', mesh, alias, operator_features=True)
    np.testing.assert_allclose(first.nodes[:, :9].numpy(), second.nodes[:, :9].numpy(), atol=1e-14, rtol=0)
    assert np.max(np.abs(first.nodes[:, -2].numpy()-second.nodes[:, -2].numpy())) > 1e-3


def test_geometry_normalization_preserves_scale_features_and_edge_ratios():
    _, coarse_mesh, case = build_instance({'family': 'cylinder'}, 3)
    _, fine_mesh, fine_case = build_instance({'family': 'cylinder'}, 5)
    coarse = prepare_sample('same', coarse_mesh, case.problem, geometry_features=True)
    fine = prepare_sample('same', fine_mesh, fine_case.problem, geometry_features=True)
    assert coarse.nodes.shape[1] == 11 and coarse.edges.shape[1] == 9
    # Coordinates/edge lengths are dimensionless; explicit log(h) remains available.
    assert np.max(np.abs(coarse.edges[:, 2].numpy())) < 3.
    assert coarse.nodes[:, -1].mean() > fine.nodes[:, -1].mean()
    assert coarse.nodes[:, 0].min() >= -.5 and coarse.nodes[:, 0].max() <= .5


def test_hybrid_corrected_resume_diagnostics(tmp_path):
    samples = []
    for offset in (1., 1.1):
        identity, mesh, case = build_instance({'offset': offset}, 3)
        samples.append(prepare_sample(identity, mesh, case.problem, target=solve(mesh, case.problem).values))
    args = dict(training=samples[:1], validation=samples[1:], mode='hybrid', balancing='gradient',
                correction_steps=4, coarse_size=2, width=4, depth=1, max_gradient_norm=1.)
    full = train(**args, epochs=3, output=tmp_path/'full')
    train(**args, epochs=1, output=tmp_path/'part')
    resumed = train(**args, epochs=3, output=tmp_path/'resumed', resume=tmp_path/'part/checkpoint.pt')
    assert full['metrics']['history'] == resumed['metrics']['history']
    for row in full['metrics']['history']:
        assert -1.000001 <= row['gradient_cosine'] <= 1.000001
        assert 0 < row['clipping_factor'] <= 1
