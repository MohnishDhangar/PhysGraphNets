import pytest

pytest.importorskip('torch')

from physgraph.datasets.pignn import build_instance
from physgraph.datasets.pignn_development import create_pool, specifications
from physgraph.experiments.pignn_nodal import tripwire


def test_development_split_is_reproducible_and_mesh_independent():
    config = {'train': {'seed': 11, 'per_family': 1}, 'dev': {'seed': 12, 'per_family': 1}}
    pool, digest = create_pool(config, set())
    assert create_pool(config, set()) == (pool, digest)
    for split in pool.values():
        for row in split:
            assert build_instance(row['specification'], 7)[0] == row['identity']
    with pytest.raises(ValueError, match='duplicate or excluded'):
        create_pool(config, {pool['train'][0]['identity']})


@pytest.mark.parametrize('family,spec', list(specifications(4, 2))[5:])
def test_heterogeneous_mixed_affine_tripwire(family, spec):
    spec['physics'] = dict(boundary_mode=spec['physics']['boundary_mode'], heterogeneous_p1=dict(
        offset=1.2, slopes=[.4, -.27], quadratic=[0., 0.], wave=0., frequency=[1., 1.],
        diffusion=[1.3, 0., 0.], reaction=0.))
    assert tripwire(spec)['passed']


def test_diagnostic_resume_preserves_adam_and_selected_predictions(tmp_path):
    import torch
    from physgraph.core.torch_runtime import cpu_runtime
    from physgraph.experiments.pignn_fit_diagnostic import fit, prepare

    with cpu_runtime(1):
        pools, _ = create_pool({'train': {'seed': 20, 'per_family': 1},
                                'dev': {'seed': 21, 'per_family': 1}}, set())
        training, development = ([prepare(pools[key][0], 3)] for key in ('train','dev'))
        setting = {'seed': 7, 'epochs': 3, 'score_every': 1, 'initial_balance': True}
        fit(training,development,setting,tmp_path/'full')
        fit(training,development,setting | {'seconds':0},tmp_path/'part')
        fit(training,development,setting,tmp_path/'resume',resume=tmp_path/'part/checkpoint.pt')
        actual = torch.load(tmp_path/'resume/checkpoint.pt',weights_only=True)
        expected = torch.load(tmp_path/'full/checkpoint.pt',weights_only=True)
        for name in ('model','last_model'):
            for key in expected[name]:
                torch.testing.assert_close(actual[name][key],expected[name][key],rtol=0,atol=0)


def test_fixed_case_weights_preserve_the_case_minimum():
    import numpy as np
    import torch
    from physgraph.experiments.pignn_fit_diagnostic import fixed_case_weights, prepare

    examples, _ = create_pool({'train': {'seed': 22, 'per_family': 1}}, set())
    example = prepare(examples['train'][0],3)
    operator = example.sample.operator
    targets = torch.tensor(example.fem.values,requires_grad=True)
    weights = fixed_case_weights([1e-9, 1., 10000.])
    assert np.all(weights > 0) and np.mean(weights) == pytest.approx(1.)
    for weight in weights:
        loss = weight*operator.loss(targets,'potential')
        gradient, = torch.autograd.grad(loss,targets)
        assert gradient.abs().max().item() < 1e-12
