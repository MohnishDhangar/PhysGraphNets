import json
from types import SimpleNamespace

import pytest

from physgraph.experiments import flow_m4_memory_forensics as audit


def sample(available, rss=0, hwm=0, version=2, groups=None):
    return dict(host={"MemAvailable": available}, process={"VmRSS":rss,"VmHWM":hwm},
                cgroups={"version":version,"groups":groups or {}})


def test_high_water_breach_persists_after_rss_falls():
    observed = sample(700, rss=300, hwm=501)
    assert audit.stop_reason(observed,500,512,1,2) == "worker_rss_cap"
    assert audit.stop_reason(sample(700,500,500),500,512,1,2) is None


@pytest.mark.parametrize("version,values", [(1, {"memory.limit_in_bytes":1000,"memory.usage_in_bytes":600}),
                                             (2, {"memory.max":1000,"memory.current":600})])
def test_tightest_cgroup_headroom_is_distinct_from_rss_cap(version,values):
    observed = sample(1000,rss=100,hwm=100,version=version,groups={"/group":values})
    assert audit.effective_available(observed) == 400
    assert audit.stop_reason(observed,500,512,1,2) == "physical_or_cgroup_reserve"


def test_v2_unlimited_and_timeout():
    observed = sample(600,rss=200,hwm=300,groups={"/group":{"memory.max":"max","memory.current":1000}})
    assert audit.effective_available(observed) == 600
    assert audit.stop_reason(observed,500,512,2,2) == "timeout"


def test_missing_usage_with_finite_limit_fails_closed():
    with pytest.raises(ValueError,match="lacks usage"):
        audit.effective_available(sample(600,groups={"/group":{"memory.max":590,"memory.current":None}}))


def test_level32_requires_new_allocation_before_admission(tmp_path):
    output = tmp_path/"unapproved"
    with pytest.raises(ValueError,match="separate written allocation"):
        audit.launch("level32",output)
    assert not output.exists()


def test_failed_attempt_retains_last_observation_and_exit(tmp_path,monkeypatch):
    cfg,_ = audit.protocol()
    cfg["cpu_lock"] = str(tmp_path/"lock")
    monkeypatch.setattr(audit,"protocol",lambda:(cfg,"verified"))
    monkeypatch.setattr(audit,"disk_usage",lambda _:SimpleNamespace(free=20*audit.MIB*1024))
    spec = cfg["profiles"]["level16"]
    ceiling = spec["rss_cap_bytes"]
    observations = iter([sample(2*ceiling),sample(2*ceiling),sample(ceiling,rss=ceiling,hwm=ceiling+1)])
    monkeypatch.setattr(audit,"snapshot",lambda _:next(observations))
    signals = []

    class Child:
        pid = 100
        def poll(self):
            return -9 if signals else None
        def wait(self):
            return -9

    monkeypatch.setattr(audit.subprocess,"Popen",lambda *args,**kwargs:Child())
    monkeypatch.setattr(audit.os,"killpg",lambda pid,sig:signals.append((pid,sig)))
    out = tmp_path/"failed"
    assert audit.launch("level16",out)==1
    receipt = json.loads((out/"receipt.json").read_text())
    assert len(signals)==1
    assert receipt["status"]=="retained_failure" and receipt["process_returncode"]==-9
    assert receipt["controller_stop_reason"]=="worker_rss_cap"
    assert receipt["peak_sampled_rss_bytes"]==ceiling+1
    assert receipt["last_observation"]["process"]["VmRSS"]==ceiling
    assert receipt["artifacts_sha256"]["memory.jsonl"]==audit.checksum(out/"memory.jsonl")


def test_phase_marker_survives_following_exception(tmp_path):
    stages = audit.Phases(tmp_path)
    stages.request_event("advance_complete",3)

    def fail():
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError):
        stages.around(fail,"ksp_setup")()
    final = audit.read(tmp_path/"phase.json")
    assert final["accepted"]==3 and final["position"]=="before"
    events = [json.loads(line) for line in (tmp_path/"phases.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in events]==["advance_complete","ksp_setup"]


def test_projection_observer_preserves_original_matrix_and_factor_output(tmp_path):
    import numpy as np
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import splu

    matrix = csc_matrix([[3.,1.],[1.,2.]])
    rhs = np.array([1.,3.])
    expected = splu(matrix).solve(rhs)
    stages = audit.Phases(tmp_path)
    incoming = []

    def factor(value):
        incoming.append(value)
        return splu(value)

    before = [array.tobytes() for array in (matrix.data,matrix.indices,matrix.indptr)]
    observed = audit.observed_projection_factor(factor,stages)(matrix)
    assert incoming[0] is matrix
    assert before == [array.tobytes() for array in (matrix.data,matrix.indices,matrix.indptr)]
    np.testing.assert_array_equal(observed.solve(rhs),expected)
    first,last = [json.loads(row) for row in (tmp_path/"phases.jsonl").read_text().splitlines()]
    assert first["input_csc"]==dict(shape=[2,2],nnz=4,format="csc",scalar_dtype="float64",
                                    index_dtype=matrix.indices.dtype.name,indptr_dtype=matrix.indptr.dtype.name,
                                    payload_bytes=sum(len(array) for array in before))
    assert last["factor_reported_nnz"]==observed.nnz
