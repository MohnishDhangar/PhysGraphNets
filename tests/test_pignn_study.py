import pytest
pytest.importorskip('torch')


def test_validation_study_preserves_failed_seeds_and_declared_limits(tmp_path, monkeypatch):
    from physgraph.datasets.pignn import build_instance
    from physgraph.experiments import pignn_study
    import json
    identity = build_instance({}, 3)[0]
    called = []
    def fake_run(config, output):
        seed = config['training']['seed']; called.append(seed)
        if seed == 2:
            raise RuntimeError('deliberate failed seed')
        output.mkdir(parents=True)
        (output/'manifest.json').write_text('{}')
        return {'metrics': {'validation': [{'identity': identity, 'resolution': 3, 'error': seed/100}]}, 'elapsed_seconds': .1}
    monkeypatch.setattr(pignn_study, 'run', fake_run)
    config = {'experiment': {'resolution': 3, 'validation_instances': [{}], 'training': {}}, 'variants': {'global': {}},
              'seeds': [0, 1, 2, 3, 4], 'validation_criteria': {'error': {'max': .1}}}
    report = pignn_study.run_study(config, tmp_path/'study')
    assert called == [0, 1, 2, 3, 4]
    assert report['metrics']['status'] == 'FAILED'
    assert not report['metrics']['test_evaluated']
    assert json.loads((tmp_path/'study/config.json').read_text()) == config
    assert (tmp_path/'study/global/seed_2/failure_manifest.json').is_file()
    summary = report['metrics']['summaries']['global']
    assert not summary['all_seeds_passed']
    assert not summary['all_seeds_pass_each_resolution']
    assert not summary['per_seed_resolution']['2']['3']['passed']


@pytest.mark.parametrize('bad_row', [None, {}, {'error': float('nan')}])
def test_validation_study_rejects_missing_or_invalid_resolution_cell(tmp_path, monkeypatch, bad_row):
    from physgraph.datasets.pignn import build_instance
    from physgraph.experiments import pignn_study

    identity = build_instance({}, 3)[0]

    def fake_run(config, output):
        output.mkdir(parents=True)
        (output/'manifest.json').write_text('{}')
        values = [{'identity': identity, 'resolution': 3, 'error': .01}]
        if config['training']['seed'] != 2:
            values.append({'identity': identity, 'resolution': 5, 'error': .02})
        elif bad_row is not None:
            values.append({'identity': identity, 'resolution': 5, **bad_row})
        return {'metrics': {'validation': values}, 'elapsed_seconds': .1}

    monkeypatch.setattr(pignn_study, 'run', fake_run)
    config = {'experiment': {'mesh_resolutions': [3, 5], 'validation_instances': [{}], 'training': {}},
              'variants': {'global': {}}, 'seeds': [0, 1, 2, 3, 4],
              'validation_criteria': {'error': {'max': .1}}}
    result = pignn_study.run_study(config, tmp_path/'study')['metrics']
    summary = result['summaries']['global']
    assert result['status'] == 'FAILED'
    assert not summary['all_seeds_pass_each_resolution']
    assert not summary['per_seed_resolution']['2']['5']['passed']
    assert summary['per_seed_resolution']['3']['5']['passed']
