"""Budget, native frame storage, and no-reference cold execution regressions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.experiments import flow_m3_cold as cold
from physgraph.experiments.flow_cold_frames import NativeFrameSpool, reference_frames
from physgraph.experiments.flow_m3_cold_study import PROFILE_ORDER, effective_ceiling, forecast, ledger, verify


def test_native_spool_parity_and_partial_output(tmp_path):
    spool = NativeFrameSpool(tmp_path/"spool",(3,2),(2,))
    u = np.arange(6,dtype=float).reshape(2,3).T
    p = np.array([1.,2.])
    spool.append(u,p)
    spool.append(u+1,p-1)
    frames = list(spool.frames([10,11]))
    assert [i for i,_,_ in frames] == [10,11]
    np.testing.assert_array_equal(frames[0][1],u)
    np.testing.assert_array_equal(frames[1][2],p-1)
    with pytest.raises(ValueError,match="incomplete"):
        list(spool.frames([10,11,12]))
    with pytest.raises(ValueError,match="invalid candidate"):
        spool.append(u.astype(np.float32),p)


def test_reference_stream_uses_solved_pressure_timestamps(tmp_path):
    path = tmp_path/"reference.npz"
    np.savez_compressed(path,velocity=np.arange(40,dtype=float).reshape(10,2,2),
                        pressure=np.arange(18,dtype=float).reshape(9,2))
    for i,u,p in reference_frames(path,[1,4,9]):
        assert u.flat[0] == i*4
        assert p[0] == (i-1)*2
    with pytest.raises(ValueError,match="solved"):
        list(reference_frames(path,[0,1]))
    with pytest.raises(ValueError,match="increasing"):
        list(reference_frames(path,[4,1]))


def test_rest_worker_rejects_archive_and_has_a_timing_boundary(tmp_path,monkeypatch):
    job = dict(start=0,last=24,kind="profile",level=16,mesh_sha256="verified",arm="N1",cap_s=45)
    events = []
    with pytest.raises(ValueError,match="archive"):
        cold.integrate(job | {"archive":"frozen.npz"},tmp_path,None)
    with pytest.raises(ValueError,match="history"):
        cold.integrate(job | {"start":1},tmp_path,None)
    monkeypatch.setattr(cold,"frozen_settings",lambda: ({},{}))
    monkeypatch.setattr(cold,"geometry",lambda *_: SimpleNamespace(mesh=None,final=1232))
    monkeypatch.setattr(cold,"mesh_fingerprint",lambda _: "verified")
    monkeypatch.setattr(cold,"schedule",lambda *_: ([],[]))
    monkeypatch.setattr(cold,"spool_for",lambda *_: object())

    def request(grid,arm,start,last,dense,locked,screen,path,**kwargs):
        assert not hasattr(grid,"u")
        assert (start,last,dense,locked) == (0,24,list(range(1,25)),[])
        assert events == [("measured",kwargs["setup_start"])]
        assert kwargs["frame_spool"] is not None
        return {"completed":True}

    monkeypatch.setattr(cold,"_request",request)
    assert cold.integrate(job,tmp_path,lambda *args:events.append(args)) == {"completed":True}


def test_resource_gate_accounts_for_both_arms_and_failed_work():
    stages = dict(advance_s=12.,native_fields_s=.1,projection_s=1.,physical_output_checks_s=.1,setup_s=3.)
    records = [dict(start=i,arm=arm,status="completed",stages=stages,peak_process_rss_bytes=100)
               for i,arm in PROFILE_ORDER]
    stress = dict(emitted_frames=441,locked_frames=16,spool_write_s=.5,serialization_s=1.,peak_rss_bytes=20)
    charges = ledger(120,[dict(charged_s=15,cap_s=45),dict(cap_s=45)],1800)
    assert charges["remaining_s"] == 1620
    args = (records,records[:2],stress,[312,400,250,270],1.15)
    result = forecast(*args,charges["remaining_s"],1000)
    assert result["time_passed"] and result["memory_passed"]
    assert sum(a["timeout_s"] for a in result["arms"].values()) == result["required_pair_timeout_s"]
    assert not forecast(*args,result["required_pair_timeout_s"]-1,1000)["passed"]
    assert not forecast(*args,charges["remaining_s"],100)["passed"]
    with pytest.raises(ValueError,match="matched"):
        forecast(records[:-1],records[:2],stress,[312,400,250,270],1.15,1800,1000)


def test_limits_fail_safely_and_hashes_give_both_identities(tmp_path):
    sample = dict(host_available_bytes=1000,cgroups={"/": {"memory.max": 900,"memory.current":400}})
    assert effective_ceiling(sample,100) == 400
    sample["cgroups"]["/"]["memory.current"] = None
    with pytest.raises(ValueError,match="usage telemetry"):
        effective_ceiling(sample,100)
    path = Path(tmp_path)/"sealed.json"
    path.write_text("{}")
    with pytest.raises(ValueError,match="expected frozen, observed"):
        verify(path,"frozen")
