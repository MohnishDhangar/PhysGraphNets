import hashlib
import json
import pytest
pytest.importorskip('torch')
from physgraph.experiments.pignn_holdout import assess_rows, evaluate_holdout


def test_gate_cannot_hide_a_worst_instance():
    rows = [{'error': 0., 'case': 'easy', 'seed': 0}, {'error': .12, 'case': 'hard', 'seed': 4}]
    result = assess_rows(rows, {'error': {'mean': .1, 'max': .1}})
    assert not result['passed']
    assert result['metrics']['error']['worst_case'] == 'hard'


@pytest.mark.parametrize('criteria', [{}, {'error': {}}])
def test_gate_rejects_empty_criteria(criteria):
    with pytest.raises(ValueError, match='criteria'):
        assess_rows([{'error': .01}], criteria)


@pytest.mark.parametrize('rows', [[{}], [{'error': float('inf')}], []])
def test_gate_rejects_missing_or_nonfinite_metrics(rows):
    with pytest.raises(ValueError, match='missing/nonfinite'):
        assess_rows(rows, {'error': {'max': .1}})


def test_locked_checksum_and_development_identity_overlap(tmp_path):
    study = tmp_path/'study'; study.mkdir()
    development = dict(seeds=[0, 1, 2, 3, 4], variants={'model': {}},
                       experiment={'resolution': 3, 'train_instances': [{'offset': 1.}], 'validation_instances': [{'offset': 1.1}]})
    (study/'config.json').write_text(json.dumps(development))
    protocol = tmp_path/'protocol.json'
    protocol.write_text(json.dumps({'seeds': [0, 1, 2, 3, 4], 'resolutions': [3, 5],
                                    'criteria': {'relative_fem_l2': {'max': .1}},
                                    'cases': [{'name': 'same_square', 'category': 'boundary_shift',
                                               'instance': {'offset': 1.}}]}))
    with pytest.raises(ValueError, match='checksum'):
        evaluate_holdout(study, 'model', protocol, 'wrong', tmp_path/'bad')
    sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='overlap'):
        evaluate_holdout(study, 'model', protocol, sha, tmp_path/'leak')
    assert not (tmp_path/'leak').exists()


def test_holdout_rejects_identity_from_another_variants_resolved_split(tmp_path):
    study = tmp_path/'study'
    study.mkdir()
    seeds = list(range(5))
    config = {'seeds': seeds, 'experiment': {'resolution': 2, 'training': {},
              'train_instances': [{'offset': 1.}], 'validation_instances': [{'offset': 1.1}]},
              'variants': {'chosen': {'norm': 'mass'}, 'other': {'experiment': {
                  'train_instances': [{'offset': 1.2}]}}}}
    (study/'config.json').write_text(json.dumps(config))
    protocol = tmp_path/'protocol.json'
    graded = {'family': 'square', 'geometry': {'grading': 1.3},
              'physics': {'offset': 1.2, 'boundary_mode': 'dirichlet'}}
    protocol.write_text(json.dumps({'seeds': seeds, 'resolutions': [3],
                                    'criteria': {'relative_fem_l2': {'max': .1}},
                                    'cases': [{'name': 'overlap', 'category': 'mesh_shift', 'instance': graded}]}))
    sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='overlap'):
        evaluate_holdout(study, 'chosen', protocol, sha, tmp_path/'result')
    assert not (tmp_path/'result').exists()


@pytest.mark.parametrize('criteria,duplicate_names', [({}, False), ({'relative_fem_l2': {'max': .1}}, True)])
def test_holdout_rejects_invalid_gate_before_creating_artifacts(tmp_path, criteria, duplicate_names):
    study = tmp_path/'study'
    study.mkdir()
    seeds = list(range(5))
    config = {'seeds': seeds, 'experiment': {'resolution': 2, 'training': {},
              'train_instances': [{'offset': 1.}], 'validation_instances': [{'offset': 1.1}]},
              'variants': {'chosen': {}}}
    (study/'config.json').write_text(json.dumps(config))
    cases = [{'name': 'case', 'category': 'parameter_shift', 'instance': {'offset': offset}}
             for offset in ([1.3, 1.4] if duplicate_names else [1.3])]
    protocol = tmp_path/'protocol.json'
    protocol.write_text(json.dumps({'seeds': seeds, 'resolutions': [3], 'criteria': criteria, 'cases': cases}))
    sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='case names' if duplicate_names else 'criteria'):
        evaluate_holdout(study, 'chosen', protocol, sha, tmp_path/'result')
    assert not (tmp_path/'result').exists()


def test_fresh_transfer_protocol_is_checksummed_and_physically_disjoint():
    from pathlib import Path
    from physgraph.datasets.pignn import build_instance
    root = Path(__file__).resolve().parents[1]
    protocol_path = root/'configs/experiments/pignn_transfer_locked_20261117.json'
    protocol = json.loads(protocol_path.read_text())
    expected = (root/'configs/experiments/pignn_transfer_locked_20261117.sha256').read_text().split()[0]
    assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == expected
    assert protocol['criteria'] == {
        'relative_fem_l2': {'mean': .05, 'max': .1},
        'relative_fem_h1': {'mean': .2, 'max': .4},
        'max_dirichlet_error': {'max': 1e-12}}
    development = json.loads((root/'configs/experiments/pignn_mesh_transfer_qualification_20261117.json').read_text())
    experiment = development['experiment']
    known = {build_instance(spec, experiment['train_resolutions'][0])[0]
             for split in ('train_instances', 'validation_instances')
             for spec in experiment[split]}
    heldout = {build_instance(case['instance'], protocol['resolutions'][0])[0]
               for case in protocol['cases']}
    assert len(heldout) == len(protocol['cases'])
    assert not known & heldout
    assert {case['category'] for case in protocol['cases']} >= {
        'unseen_parameter', 'mesh_quality_and_parameter', 'geometry_parameter_shift',
        'boundary_shift', 'heldout_geometry_family'}


def test_locked_evaluation_records_matched_solver_initializations(tmp_path):
    from physgraph.datasets.pignn import build_instance
    from physgraph.training.pignn import prepare_sample, train
    study = tmp_path/'study'
    study.mkdir()
    dev = {'seeds': [0, 1, 2, 3, 4], 'variants': {'model': {'norm': 'mass'}, 'other': {
        'experiment': {'train_instances': [{'offset': 1.3}]}}},
           'experiment': {'resolution': 2, 'train_instances': [{'offset': 1.}],
                          'validation_instances': [{'offset': 1.1}]}}
    (study/'config.json').write_text(json.dumps(dev))
    _, train_mesh, train_case = build_instance({'offset': 1.}, 2)
    _, val_mesh, val_case = build_instance({'offset': 1.1}, 2)
    training = [prepare_sample('train', train_mesh, train_case.problem)]
    validation = [prepare_sample('validation', val_mesh, val_case.problem)]
    for seed in dev['seeds']:
        train(training=training, validation=validation, output=study/'model'/f'seed_{seed}'/'training',
              mode='physics', norm='mass', architecture='general_global', width=4, depth=1,
              epochs=1, seed=seed)
    protocol_data = {'seeds': dev['seeds'], 'resolutions': [2],
        'criteria': {'relative_fem_l2': {'mean': .05, 'max': .1},
                     'relative_fem_h1': {'mean': .2, 'max': .4},
                     'max_dirichlet_error': {'max': 1e-12}},
        'solver_comparison': {'rtol': 1e-6, 'atol': 1e-12, 'multigrid_rtol': 1e-5,
            'max_vcycles': 20, 'fixed_jacobi_steps': 2, 'coarse_size': 8, 'coarse_fraction': .5},
        'cases': [{'name': 'test_square', 'category': 'unseen_parameter',
                   'instance': {'offset': .9}}]}
    protocol = tmp_path/'protocol.json'
    protocol.write_text(json.dumps(protocol_data))
    sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    result = evaluate_holdout(study, 'model', protocol, sha, tmp_path/'result')
    row = result['metrics']['rows'][0]
    assert set(row['solver_comparison']) >= {'cg_zero', 'cg_neural', 'multigrid_zero',
                                              'multilevel_pcg_zero', 'multilevel_pcg_neural'}
    assert row['raw_neural_prediction']['max_dirichlet_error'] == 0
    assert row['solver_comparison']['cg_zero']['converged']
    assert row['solver_comparison']['multilevel_pcg_neural']['converged']
