import numpy as np
import pytest
torch = pytest.importorskip('torch')
from physgraph.mesh.structured import unit_square_mesh
from physgraph.physics.parametric_square import square_case
from physgraph.training.pignn import prepare_sample, train


def samples(labels=False, energy_limit=1024):
    from physgraph.fem.elliptic import solve
    mesh = unit_square_mesh(3)
    result = []
    for i in range(3):
        problem = square_case(offset=1+i*.1, boundary_mode='right_neumann').problem
        target = solve(mesh, problem).values if labels else None
        result.append(prepare_sample(str(i), mesh, problem, target=target, energy_limit=energy_limit))
    return result


@pytest.mark.parametrize('mode,norm', [('physics', 'energy'), ('physics', 'potential'),
                                      ('supervised', 'energy'), ('hybrid', 'energy')])
def test_modes_train_and_resume(tmp_path, mode, norm):
    s = samples(labels=mode != 'physics', energy_limit=0 if norm == 'potential' else 1024)
    args = dict(training=s[:2], validation=s[2:], width=6, depth=1, seed=4, mode=mode, norm=norm)
    if norm == 'potential':
        args['validation_norm'] = 'mass'
    full = train(**args, output=tmp_path/'full', epochs=3)
    train(**args, output=tmp_path/'part', epochs=1)
    resumed = train(**args, output=tmp_path/'resumed', epochs=3, resume=tmp_path/'part/checkpoint.pt')
    assert full['metrics']['history'] == resumed['metrics']['history']
    a = torch.load(tmp_path/'full/checkpoint.pt', weights_only=True)
    b = torch.load(tmp_path/'resumed/checkpoint.pt', weights_only=True)
    for key in a['model']:
        assert torch.equal(a['model'][key], b['model'][key])
    assert full['metrics']['history'][-1]['training_loss'] < full['metrics']['history'][0]['training_loss']
    field = np.load(tmp_path/'full/validation_0.npz')
    mask = field['dirichlet_mask']
    np.testing.assert_array_equal(field['prediction'][mask], field['dirichlet_values'][mask])


@pytest.mark.parametrize('norm', ['energy', 'potential'])
def test_physics_never_reads_labels_or_reference_solver(tmp_path, monkeypatch, norm):
    import physgraph.fem.elliptic
    import physgraph.fem.assembly
    def forbidden(*args, **kwargs):
        raise AssertionError('reference FEM must not be called by physics training')
    monkeypatch.setattr(physgraph.fem.elliptic, 'solve', forbidden)
    monkeypatch.setattr(physgraph.fem.assembly, 'assemble', forbidden)
    s = samples(False, energy_limit=0 if norm == 'potential' else 1024)
    class LabelForbidden:
        def __init__(self, sample):
            self.sample = sample
        def __getattr__(self, name):
            if name == 'target':
                raise AssertionError('physics mode accessed a label')
            return getattr(self.sample, name)
    s = [LabelForbidden(x) for x in s]
    report = train(training=s[:2], validation=s[2:], output=tmp_path/'physics', epochs=2,
                   width=4, depth=1, norm=norm, validation_norm='mass' if norm == 'potential' else None)
    assert not report['metrics']['test_evaluated']


def test_supervised_rejects_missing_labels_and_split_leakage(tmp_path):
    s = samples()
    with pytest.raises(ValueError, match='target'):
        train(training=s[:2], validation=s[2:], output=tmp_path/'bad', epochs=1, mode='hybrid')
    with pytest.raises(ValueError, match='disjoint'):
        train(training=s[:2], validation=s[1:], output=tmp_path/'leak', epochs=1)
