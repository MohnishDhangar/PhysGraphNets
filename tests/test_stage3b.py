from pathlib import Path

import numpy as np
import pytest

from physgraph.experiments.stage1_dfg import geometry
from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.experiments.stage3b.scoring import Overlay, aligned, clock_ns
from physgraph.experiments.stage3b.seals import complete, seal_checkpoint, verify, verify_checkpoint


def test_frozen_dt_extensions():
    for dt in (.005,.0025,.00125):
        grid=geometry(dict(level=2,dt=dt,last=round(8/dt)))
        assert clock_ns(dt)*grid.final==8e9
        assert signed_areas(grid.mesh).min()>0
        assert grid.case.inlet(np.array([[0.,.2]]),.005)[0,0]>0


def test_overlay_integrates_quadratic_nonmatching_fields():
    a,b=[geometry(dict(level=1,dt=.005,last=2,refinements=n)) for n in (0,1)]
    overlay=Overlay(a.space,b.space)
    assert overlay.same_domain
    def poly(points):
        return points[:,0]**2+points[:,1]
    z,area_energy=overlay.energy(0,poly(a.space.points),poly(b.space.points))
    assert z<1e-25 and area_energy>0
    z,norm=overlay.energy(1,np.zeros(len(a.mesh.nodes)),np.ones(len(b.mesh.nodes)))
    np.testing.assert_allclose([z,norm],[signed_areas(a.mesh).sum()]*2,rtol=1e-11)


def test_integer_time_alignment():
    left=[(clock_ns(.005)*i,) for i in (1,2,3)]
    right=[(clock_ns(.00125)*i,) for i in range(5,13)]
    assert [a[0] for a,_ in aligned(iter(left),iter(right))]==[10000000,15000000]


def test_completion_rejects_torn_output_and_history_mismatch(tmp_path):
    p=tmp_path/'history.npz'
    p.write_bytes(b'history')
    seal_checkpoint(p,2,{'case':'fixed'},None)
    with pytest.raises(ValueError,match='contract'):
        verify_checkpoint(p,2,{'case':'different'})
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)
    raw=tmp_path/'state.raw'
    raw.write_bytes(b'12')
    complete(tmp_path,{'case':'fixed'},None,1,2,p,{'state.raw':1},{})
    verify(tmp_path)
    raw.write_bytes(b'x')
    with pytest.raises(ValueError,match='corrupt'):
        verify(tmp_path)
