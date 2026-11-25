"""Gate and completeness regressions for the approved Ritz adapter."""
import pytest

pytest.importorskip('torch')

from physgraph.experiments.pignn_ritz_holdout import _check_dev, qualification_cells


CRITERIA = {'relative_fem_l2':{'mean':.05,'max':.10},
            'relative_fem_h1':{'mean':.20,'max':.40},
            'max_dirichlet_error':{'max':1e-12}}


def _rows():
    return [dict(case=case,seed=seed,resolution=n,identity=case,family='square',
                 mesh_family='square',category=case,boundary_mode='dirichlet',
                 relative_fem_l2=.01,relative_fem_h1=.05,max_dirichlet_error=0.)
            for seed in (0,1) for n in (3,5) for case in ('a','b')]


def _gate(rows):
    return qualification_cells(rows,[0,1],[3,5],['a','b'],CRITERIA)


def test_ritz_qualification_requires_every_row_and_category():
    rows = _rows()
    assert _gate(rows)['passed']
    with pytest.raises(ValueError,match='complete grid'):
        _gate(rows[:-1])
    with pytest.raises(ValueError,match='complete grid'):
        _gate(rows[:-1]+[rows[0]])
    for row in rows:
        if row['case'] == 'b':
            row['relative_fem_l2'] = .08
    outcome = _gate(rows)
    assert outcome['overall']['passed']
    assert not outcome['per_category']['b']['passed']
    assert not outcome['passed']


def test_ritz_dev_gate_rechecks_every_seed_and_metric():
    rows = _rows()
    assert len(_check_dev(rows,[0,1],[3,5],['a','b'],CRITERIA)) == 4
    with pytest.raises(ValueError,match='incomplete'):
        _check_dev(rows[:-2],[0,1],[3,5],['a','b'],CRITERIA)
    rows[3]['relative_fem_h1'] = float('nan')
    with pytest.raises(ValueError,match='missing/nonfinite'):
        _check_dev(rows,[0,1],[3,5],['a','b'],CRITERIA)
    with pytest.raises(ValueError,match='missing/nonfinite'):
        _gate(rows)
