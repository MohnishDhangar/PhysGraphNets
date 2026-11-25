import json
import pytest
pytest.importorskip('torch')


def test_experiment_snapshot_and_failure_manifest(tmp_path):
    from physgraph.experiments.pignn import run
    config = {'resolution': 2, 'train_instances': [{'offset': 1.}],
              'validation_instances': [{'offset': 1.1}],
              'training': {'mode': 'physics', 'norm': 'mass', 'epochs': 2, 'width': 4, 'depth': 1}}
    report = run(config, tmp_path/'ok')
    assert len(report['config']['source_archive_sha256']) == 64
    assert report['source_sha256'] == report['config']['launch_source_sha256']
    assert (tmp_path/'ok/source.zip').is_file()
    with pytest.raises(ValueError, match='empty'):
        run(config, tmp_path/'ok')
    config['training']['mode'] = 'invalid'
    with pytest.raises(ValueError):
        run(config, tmp_path/'failed')
    failure = json.loads((tmp_path/'failed/failure_manifest.json').read_text())
    assert failure['metrics']['status'] == 'FAILED'


def test_multiresolution_physical_split_and_geometry_operator_features(tmp_path, monkeypatch):
    import torch
    import hashlib
    from physgraph.experiments.pignn import run

    def forbid_cholesky(*args, **kwargs):
        pytest.fail('potential experiment requested a dense factorization')

    monkeypatch.setattr(torch.linalg, 'cholesky', forbid_cholesky)
    config = {'train_resolutions': [2, 3], 'validation_resolutions': [2, 3],
              'train_instances': [{'family': 'square', 'physics': {'offset': 1.}}],
              'validation_instances': [{'family': 'square', 'physics': {'offset': 1.2}}],
              'features': {'geometry_normalization': True, 'quadrature_operator': True},
              'validation_categories': ['new_offset'],
              'training': {'mode': 'physics', 'norm': 'potential', 'validation_norm': 'mass', 'epochs': 2,
                           'width': 4, 'depth': 1, 'architecture': 'general_global'}}
    report = run(config, tmp_path/'multi')
    rows = report['metrics']['validation']
    assert {row['resolution'] for row in rows} == {2, 3}
    assert all(row['family'] == 'square' for row in rows)
    assert all(row['category'] == 'new_offset' and row['free_dofs'] > 0 for row in rows)
    checkpoint = tmp_path/'multi/training/checkpoint.pt'
    assert report['config']['checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint, weights_only=True)
    assert state['config']['norm'] == 'potential' and state['config']['validation_norm'] == 'mass'
    assert state['config']['geometry_features'] and state['config']['operator_features']
    assert state['config']['node_feature_count'] == 13
    assert state['config']['edge_feature_count'] == 9
    assert len(state['config']['training_inputs']) == 2
