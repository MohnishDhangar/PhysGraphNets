import json

import numpy as np
import pytest

from physgraph.experiments.stage1_dfg import compare, integrate, postprocess
from physgraph.profiling.flow_linear import file_sha256
from physgraph.profiling.stage1_workers import MIB, refuse, run


def test_admission_uses_host_and_cgroup_headroom():
    sample = {'host': {'MemAvailable': 1500*MIB}, 'cgroups': {'version': 2, 'groups': {
        '/example': {'memory.max': 1700*MIB, 'memory.current': 450*MIB}}}}
    assert refuse(sample, 4096*MIB, 300*MIB, 128*MIB, 1024*MIB) == 'insufficient_memory_headroom'
    assert refuse(sample, 1040*MIB, 200*MIB, 128*MIB, 1024*MIB) == 'insufficient_disk_headroom'
    assert refuse(sample, 4096*MIB, 200*MIB, 128*MIB, 1024*MIB) is None


def test_refused_worker_retains_receipt(tmp_path):
    import os
    output = tmp_path/'unadmitted'
    spec = dict(workers=[dict(cpus=[min(os.sched_getaffinity(0))], argv=['false'])],
                limits=dict(rss_mib=2**30, disk_mib=1, wall_s=1))
    assert not run(spec, output)
    receipt = json.loads((output/'receipt.json').read_text())
    assert receipt['status'] == 'refused'
    assert receipt['exits'] == []
    assert (output/'launch.json').exists()


def test_staged_projection_and_restart(tmp_path):
    pytest.importorskip('dolfinx')
    spec = dict(arm='N1', dt=.005, last=4, level=2, start=0, wall_s=25)
    inline, staged, restarted = (tmp_path/name for name in ('integrated', 'staged', 'restarted'))
    for path in (inline, staged, restarted):
        path.mkdir()
    assert integrate(spec, inline, deferred=False)
    assert integrate(spec, staged, deferred=True)
    assert postprocess(spec, staged)
    assert all(value for key, value in compare(inline, staged).items() if key.endswith('_match'))
    checkpoint = staged/'fields_history.npz'
    continuation = spec | dict(last=5, start=4, history=str(checkpoint), history_kind='native',
                               history_sha256=file_sha256(checkpoint))
    assert integrate(continuation, restarted, deferred=True)
    with np.load(restarted/'fields_history.npz', allow_pickle=False) as state, np.load(
            checkpoint, allow_pickle=False) as previous:
        assert state['step'] == 5
        np.testing.assert_array_equal(state['older'], previous['velocity'])
    manifest = json.loads((restarted/'integration.json').read_text())
    assert manifest['summary']['rows'][0]['time'] == .025


def test_offline_stage_refuses_corrupt_native_fields(tmp_path):
    pytest.importorskip('dolfinx')
    spec = dict(arm='N1', dt=.005, last=1, level=2, start=0, wall_s=25)
    assert integrate(spec, tmp_path, deferred=True)
    with (tmp_path/'native/velocity.raw').open('ab') as stream:
        stream.write(b'invalid')
    with pytest.raises(ValueError, match='native spool digest'):
        postprocess(spec, tmp_path)


def test_airfoil_constant_pressure_gives_zero_resultant_and_moment():
    from physgraph.evaluation.airfoil_flow import airfoil_loads
    from physgraph.fem.stokes import taylor_hood_space
    from physgraph.mesh.airfoil import airfoil_mesh

    space = taylor_hood_space(airfoil_mesh(4,32,rotation_degrees=-8.))
    zero_u = np.zeros((len(space.points),2))
    pressure = np.full(len(space.mesh.nodes),3.)
    loads = airfoil_loads(space, zero_u, pressure, chord=1., density=2., viscosity=.001,
                          freestream=1., quarter_chord=(-.25,0.))
    assert max(abs(loads[key]) for key in ('drag','lift','moment')) < 1e-14
    assert all(abs(row['cp']-6.) < 1e-14 for row in loads['pressure'])
