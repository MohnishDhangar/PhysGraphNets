"""A separate derived file must never satisfy the native product contract."""
from pathlib import Path
import numpy as np
import pytest

from physgraph.foundation import export
from physgraph.foundation.records import DT, STRIDE, STEPS, digest, identity, publish


def fixture(root, *, dtype='f8', dt=DT):
    """Small serialization-only fixture. Full admission is tested on archived states."""
    root.mkdir()
    step = np.arange(STRIDE,STEPS+1,STRIDE)
    np.savez(root/export.GRAPH,vertices=np.zeros((3,2)),velocity_points=np.zeros((6,2)),
             dt=dt,output_dt=DT*STRIDE)
    np.savez(root/export.CLOCK,step=step,time_s=step*DT)
    np.save(root/export.REFERENCE,np.ones((len(step),15),dtype=dtype))
    np.save(root/export.DERIVED,np.ones((len(step),15),dtype='f4'))
    cfg = dict(dt=DT,output_dt=DT*STRIDE)
    info = dict(kind='native-primary',restart=False,precision='float64',
                contract=dict(configuration=cfg),effective_dt=DT,output_interval=DT*STRIDE,
                job='F32',mesh_sha256=export.MESHES['F32'],frames=len(step),
                files={name:digest(root/name) for name in (export.GRAPH,export.CLOCK,export.REFERENCE)})
    publish(root/'reference.json',info)
    return identity(info)


def test_derived_file_is_isolated_from_fp64(tmp_path):
    root = tmp_path/'native'
    key = fixture(root)
    (root/export.DERIVED).write_bytes(b'damaged')
    graph,x = export.verify(root,expected_id=key)
    assert x.dtype==np.float64 and x.shape==(200,15)
    assert graph['dt']==DT and not x.flags.writeable
    with pytest.raises(ValueError,match='identity'):
        export.verify(root,expected_id='different')
    (root/export.REFERENCE).write_bytes(b'damaged')
    with pytest.raises(ValueError,match='digest'):
        export.verify(root,expected_id=key)


def test_wrong_dtype_and_graph_clock_are_rejected(tmp_path):
    for i,kwargs in enumerate([dict(dtype='f4'),dict(dt=.02)]):
        root = tmp_path/str(i)
        key = fixture(root,**kwargs)
        with pytest.raises(ValueError):
            export.verify(root,expected_id=key)
