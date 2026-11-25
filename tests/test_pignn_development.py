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
