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
