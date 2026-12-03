import numpy as np
import pytest

from physgraph.datasets.native_series import frames, publish
from physgraph.io.flow_checkpoint import mesh_fingerprint
from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_parallel_safe_mesh_identity_and_lazy_native_frames(tmp_path):
    mesh = cylinder_flow_mesh(CylinderFlowCase(), 2)
    space = taylor_hood_space(mesh)
    contract = dict(mesh_sha256=mesh_fingerprint(space), origin='from_rest', dt_s=.005,
                    saved_every=1, last_step=3, case_id='dfg/v1', trajectory_variant='unit-test')
    velocity = np.zeros((len(space.points),2))
    pressure = np.ones(len(mesh.nodes))
    rows = [(step, velocity+step, pressure+step, dict(net_flux=0.)) for step in range(1,4)]
    first = publish(tmp_path, space, iter(rows), contract, chunk_frames=1)
    publish(tmp_path, space, iter(rows), contract | dict(trajectory_variant='second'), chunk_frames=2)
    assert len(list(tmp_path.glob('meshes/*/mesh.npz'))) == 1
    early = next(iter(sorted(first.glob('*.npz'))))
    early.write_bytes(b'failed chunk')
    step, time, u, p = next(frames(first, 3, 4))
    assert step == 3 and time == .015
    np.testing.assert_array_equal(u, velocity+3)
    np.testing.assert_array_equal(p, pressure+3)
    with pytest.raises(ValueError, match='chunk digest'):
        list(frames(first, 0, 4))
    with pytest.raises(FileExistsError):
        publish(tmp_path, space, iter(rows), contract)
