import numpy as np

from physgraph.experiments.flow_m3_reference import frozen_settings
from physgraph.experiments.stage3a import ScoreAccumulator
from physgraph.experiments.stage3a_projection import compare, probe
from physgraph.experiments.stage1_dfg import geometry
from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen


def test_stream_reproduces_frozen_aggregation():
    grid = geometry(dict(level=2, dt=.005, start=0, last=2))
    _, config = frozen_settings()
    check = ScreenChecks(grid.space,grid.case)
    accumulator = ScoreAccumulator(grid,config)
    rng = np.random.default_rng(615)
    pred, ref, rows, targets = [], [], [], []
    for time in (.005,.01):
        u = rng.normal(size=(len(grid.space.points),2))
        p = rng.normal(size=len(grid.mesh.nodes))
        ur, pr = u+.001,p-.002
        a,b = check.check(u,p,time),check.check(ur,pr,time)
        accumulator.add(u,p,ur,pr,a,b)
        pred.append((u,p)); ref.append((ur,pr))
        rows.append(a); targets.append(b)
    def fields(items):
        return dict(zip(('velocity','pressure'),map(np.stack,zip(*items)),strict=True))
    original = score_screen(grid.space,grid.case,fields(pred),fields(ref),rows,targets,config)
    actual = accumulator.summary()
    for key in ('fields','observables','maxima'):
        np.testing.assert_allclose(list(original[key].values()),list(actual[key].values()),rtol=1e-12)
    assert actual['checks'] == original['checks']


def test_iterative_projection_matches_original_for_nonzero_trace(tmp_path):
    for method in ('direct','iterative'):
        out = tmp_path/method
        out.mkdir()
        probe(2,method,out)
    assert compare(tmp_path/'direct',tmp_path/'iterative')['passed']


def test_shared_disk_guard_rejects_overlapping_paths(tmp_path):
    import pytest

    from physgraph.profiling.stage1_workers import _validate_output_dirs

    monitor = tmp_path/'monitor'
    request = tmp_path/'request'
    monitor.mkdir()
    request.mkdir()
    _validate_output_dirs(monitor,(request,))
    with pytest.raises(ValueError,match='disjoint'):
        _validate_output_dirs(monitor,(request,request))
    with pytest.raises(ValueError,match='disjoint'):
        _validate_output_dirs(monitor,(tmp_path,))


def test_integrated_cli_creates_nested_worker_output(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import runpy
    import sys

    from physgraph.experiments import stage1_dfg

    spec = tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(level=8,dt=.005,start=0,last=1,arm='N1',wall_s=10)))
    request = tmp_path/'worker-0'/'request'

    def integrate(_spec, output, *, deferred):
        assert output == request and request.is_dir()
        assert not deferred
        return True

    monkeypatch.setattr(stage1_dfg,'integrate',integrate)
    script = Path(__file__).resolve().parents[1]/'scripts/run_stage1_dfg.py'
    cli = runpy.run_path(str(script))
    monkeypatch.setattr(sys,'argv',[str(script),'integrated',str(spec),str(request)])
    assert cli['main']() == 0
