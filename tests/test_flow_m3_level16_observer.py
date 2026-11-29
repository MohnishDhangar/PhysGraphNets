"""External continuation controls exercised without real memory exhaustion."""
import importlib.util
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1]/"scripts/observe_flow_m3_level16.py"
    spec = importlib.util.spec_from_file_location("m3_observer",path)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    return observer


m3 = module()


def test_budget_reserves_historical_and_interrupted_charges():
    prior = {"attempts":[{"key":"old","status":"memory_cap","charged_s":1.995}]}
    attempts = [{"key":"failed","status":"timeout","cap_s":150,"charged_s":149.8},
                {"key":"interrupted","status":"running","cap_s":200}]
    budget = m3.ledger(prior,attempts)
    assert budget["consumed_s"] == pytest.approx(351.795)
    assert budget["remaining_s"] == pytest.approx(1448.205)
    assert budget["preflight_charge_s"] == 0


def test_guard_checks_worker_order_time_and_finite_cgroup():
    entry = dict(kind="profile",arm="N1",start=0,last=24,cap_s=150)
    identity=("profile","N1",0,24)
    budget = {"remaining_s":150}
    m3.guard_worker(entry,800,budget,identity,None,800,{})
    with pytest.raises(m3.BudgetRefusal,match="aggregate"):
        m3.guard_worker(entry,800,{"remaining_s":149.999},identity,None,800,{})
    with pytest.raises(m3.BudgetRefusal,match="schedule"):
        m3.guard_worker(entry,800,budget,("profile","Nstar",0,24),None,800,{})
    with pytest.raises(m3.BudgetRefusal,match="cgroup"):
        m3.guard_worker(entry,800,budget,identity,None,500,
                        {"worker":{"memory.max":m3.RESERVE+1000,"memory.current":500}})


def test_cold_requires_current_admitted_headroom():
    identity=("cold","N1",0,1232)
    entry=dict(kind="cold",arm="N1",start=0,last=1232,cap_s=700)
    admitted={"admitted":True,"forecast":{"arms":{"N1":{"timeout_s":700,"conservative_rss_bytes":900}}}}
    with pytest.raises(m3.BudgetRefusal,match="current memory"):
        m3.guard_worker(entry,950,{"remaining_s":1000},identity,admitted,890,{})
    m3.guard_worker(entry,950,{"remaining_s":1000},identity,admitted,920,{})


def test_linux_fields_and_missing_cgroup_metrics(tmp_path):
    status=tmp_path/"status"
    status.write_text("VmRSS:\t123 kB\nVmHWM:\t234 kB\n")
    assert m3.kib_fields(status,("VmRSS","VmHWM","VmSwap"))=={"VmRSS":125952,"VmHWM":239616}
    assert m3.kib_fields(tmp_path/"absent",("VmRSS",))=={}
    (tmp_path/"memory.max").write_text("640\n")
    (tmp_path/"memory.current").write_text("500\n")
    (tmp_path/"memory.events").write_text("oom 0\noom_kill 0\n")
    data=m3.cgroup_sample({"worker":tmp_path})
    assert data["worker"]["memory.peak"] is None
    assert m3.memory_headroom({"MemAvailable":1000},data)==140
    with pytest.raises(m3.BudgetRefusal,match="MemAvailable"):
        m3.memory_headroom({},data)


@pytest.mark.parametrize("status,rc,events,error,expected",[
    ("memory_cap",-9,0,None,"application_rss_cutoff"),
    ("infrastructure_interruption",-9,1,None,"cgroup_oom_correlated_shared_scope"),
    ("infrastructure_interruption",-9,0,None,"unresolved_sigkill"),
    ("infrastructure_interruption",1,0,{"error_type":"MemoryError"},"reported_allocation_failure"),
    ("numerical_rejection",0,0,{"reason":"line search failed"},"numerical_rejection"),
])
def test_failure_classification(status,rc,events,error,expected):
    assert m3.classify({"status":status,"process_rc":rc},error,events)==expected


def test_profile_schedule_does_not_continue_after_stop():
    assert m3.next_profile([])==(0,"N1")
    one = dict(kind="profile",status="completed",start=0,arm="N1")
    assert m3.next_profile([one])==(0,"Nstar")
    with pytest.raises(m3.BudgetRefusal):
        m3.next_profile([one | {"status":"memory_cap"}])
    assert sum(m3.PHASE_STEPS)==1232


def test_replay_carries_prior_stops_and_rejects_duplicates(tmp_path):
    old=tmp_path/"old.json"
    old.write_text('{"attempts":[{"key":"p","started_utc":"t1","status":"memory_cap","charged_s":1.995}]}')
    carried=tmp_path/"carried.json"
    m3.publish(carried,dict(level=16,source_sha256=m3.SOURCE,level8_manifest_sha256=m3.GATE,
                           protocol_sha256=m3.PROTOCOL,reference={"archive_sha256":m3.ARCHIVE},
                           attempts=[dict(key="p",started_utc="t2",kind="profile",
                                          status="memory_cap",charged_s=2.447)]))
    binding=[m3.digest(carried),str(carried)]
    context=dict(old=str(old),study=str(tmp_path/"fresh"),prior=[binding])
    budget=m3.ledger(m3.previous_attempts(context),[])
    assert budget["consumed_s"]==pytest.approx(4.442)
    with pytest.raises(ValueError,match="duplicate"):
        m3.previous_attempts(context | {"prior":[binding,binding]})
    with pytest.raises(ValueError,match="expected"):
        m3.previous_attempts(context | {"prior":[["bad",str(carried)]]})


def test_binding_rejects_worktree_or_preflight_identity_disagreement(tmp_path,monkeypatch):
    root=tmp_path/"sealed"
    root.mkdir()
    gate=tmp_path/"gate.json"
    m3.publish(gate,{"gate":{"passed":True}})
    old=tmp_path/"old.json"
    commands=[]
    def git(argv,**kwargs):
        commands.append(argv)
        return m3.REVISION if argv[1]=="rev-parse" else ""
    monkeypatch.setattr(m3.subprocess,"check_output",git)
    observed=[]
    monkeypatch.setattr(m3,"verify",lambda path,digest:observed.append((path.name,digest)))
    state=dict(source_sha256=m3.SOURCE,level8_manifest_sha256=m3.GATE,
               protocol_sha256=m3.PROTOCOL,reference={"archive_sha256":m3.ARCHIVE})
    assert m3.validate_binding(root,gate,old,state).name=="flow_n1_m3_level16.json"
    assert ("gate.json",m3.GATE) in observed and ("flow_model_screen.json",m3.SCREEN) in observed
    with pytest.raises(ValueError,match="binding"):
        m3.validate_binding(root,gate,old,state | {"source_sha256":"changed"})
    with pytest.raises(ValueError,match="binding"):
        m3.validate_binding(root,gate,old,state | {"level8_manifest_sha256":"changed"})
    monkeypatch.setattr(m3.subprocess,"check_output",lambda *a,**k:"other")
    with pytest.raises(ValueError,match="worktree"):
        m3.validate_binding(root,gate,old,state)


def test_phase_observation_keeps_offline_scoring_separate(tmp_path):
    import os

    pid=os.getpid()
    assert m3.observed_phase(tmp_path,pid)=="process_bootstrap_and_reference_loading"
    marker=tmp_path/"timing.json"
    m3.publish(marker,{"phase":"measured"})
    assert m3.observed_phase(tmp_path,pid)=="measured_solver_and_interleaved_outputs"
    with (tmp_path/"fields.npz").open("w"):
        assert m3.observed_phase(tmp_path,pid)=="measured_artifact_serialization_fd_observed"
    m3.publish(marker,{"phase":"offline"})
    assert m3.observed_phase(tmp_path,pid)=="offline_scoring_and_final_record"


def test_observer_retains_failed_attempt_when_samples_disappear(tmp_path,monkeypatch):
    from types import SimpleNamespace

    invocation,study=tmp_path/"invocation",tmp_path/"study"
    invocation.mkdir()
    study.mkdir()
    old=tmp_path/"old.json"
    m3.publish(old,{"attempts":[dict(key="old",started_utc="t1",status="memory_cap",charged_s=1.995)]})
    m3.publish(invocation/"context.json",{"old":str(old)})
    m3.publish(invocation/"launch.json",{"application_rss_ceiling_bytes":900})
    m3.publish(study/"manifest.json",{"attempts":[]})
    result=dict(dir="p",key="p",status="memory_cap",process_rc=-9,charged_s=2.447,cap_s=150)
    def complete():
        m3.publish(study/"manifest.json",{"attempts":[result]})
        return 1
    process=SimpleNamespace(pid=42,poll=complete,returncode=1)
    monkeypatch.setattr(m3,"cgroups",lambda pid:{})
    monkeypatch.setattr(m3,"worker_pid",lambda pid:(None,None))
    monkeypatch.setattr(m3,"host",lambda:{"MemAvailable":123})
    monkeypatch.setattr(m3,"proc_status",lambda pid:{})
    m3.watch(process,invocation,study)
    outcome=m3.load(invocation/"observation.json")
    assert outcome["classification"]=="application_rss_cutoff"
    assert outcome["worker_high_water_observed_bytes"] is None
    assert outcome["result"]==result
    assert outcome["ledger"]["consumed_s"]==pytest.approx(4.442)
