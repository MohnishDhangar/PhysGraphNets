from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.experiments.cavity_learning import _kind_passes, _summarize
from physgraph.fem.pressure_patch import PressurePatch
from physgraph.mesh.structured import tagged_unit_square_mesh


def _comparison():
    cases = {'case': (dict(split='development', coarse=4, fine=8, rayleigh=700, prandtl=.7),
                      SimpleNamespace(times=np.array([0., .025, .05])))}
    frames = [dict(identity='case', coarse=4, fine=8, time=time, velocity_l2=1., pressure_l2=1.,
        temperature_l2=0., weak_divergence=0., absolute_hot_wall_nusselt_error=0.,
        max_wall_velocity=0., max_wall_temperature_error=0., pressure_mean=-1e-15) for time in (.025, .05)]
    record = dict(kind='patch', seed=0, rows=[dict(row, pressure_l2=.9, velocity_l2=.9) for row in frames])
    criteria = dict(kinds=['patch'], seeds=[0], max_divergence=.001, max_boundary=1e-12, min_improvement=.05)
    return cases, frames, record, criteria


@pytest.mark.parametrize(('change', 'reason'), [
    ({'time': .025}, 'duplicate'), ({'time': 0.}, 'unexpected solved time'),
    ({'fine': 16}, 'mesh pair'), ({'pressure_l2': float('nan')}, 'nonfinite metric pressure_l2'),
    ({'pressure_l2': None}, 'missing or nonfinite metric pressure_l2'),
])
def test_development_rejects_wrong_frames_at_correct_count(change, reason):
    cases, control, record, criteria = _comparison()
    record['rows'][1].update(change)
    cells = _summarize([record], control, cases, **criteria)
    assert not _kind_passes(cells, 'patch')
    assert reason in cells[0]['issues'][0]


def test_development_requires_every_seed_and_matches_zero_by_absolute_error():
    cases, control, record, criteria = _comparison()
    cells = _summarize([record], control, cases, **criteria)
    assert _kind_passes(cells, 'patch')
    assert cells[0]['error_ratios']['temperature_l2'] is None
    cells = _summarize([record], control, cases, **dict(criteria, seeds=[0, 1]))
    assert not _kind_passes(cells, 'patch')
    assert cells[1]['issues'] == ['missing or duplicate variant/seed run']
    record['rows'][0]['temperature_l2'] = 1e-18
    cells = _summarize([record], control, cases, **criteria)
    assert not cells[0]['checks']['accuracy']


def test_pressure_patch_is_affine_exact_and_has_quadratic_edge_sign():
    mesh = tagged_unit_square_mesh(4)
    patch = PressurePatch(mesh, np.array([[.375, .5], [.25, .5]]))
    x, y = mesh.nodes.T
    np.testing.assert_allclose(patch.sample(2*x-3*y+4), 0., atol=2e-14)
    enrichment = patch.sample(x*x)[:, 0]*patch.spacing**2
    np.testing.assert_allclose(enrichment, [-.25*(.25**2), 0.], atol=1e-14)
