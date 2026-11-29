"""Regressions for paired timing and immutable M3 evidence gates."""
from pathlib import Path
import json
import os
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.experiments import flow_n1_m3 as m3
from physgraph.experiments.flow_m3_reference import CONFIG, reference_for, rescore, schedule
from physgraph.profiling.flow_linear import file_sha256


def test_locked_pair_order_and_frozen_inputs(tmp_path):
    path = CONFIG / "flow_n1_m3_level8.json"
    cfg, _ = m3._configuration(path,8)
    assert cfg["pair_order"] == [["Nstar","N1"],["N1","Nstar"],["Nstar","N1"]]
    copy = tmp_path/path.name
    copy.write_text(json.dumps(cfg | {"pair_order":[["N1","Nstar"]]*3}))
    copy.with_suffix(".sha256").write_text(f"{file_sha256(copy)} {copy.name}")
    with pytest.raises(ValueError,match="order"):
        m3._configuration(copy,8)
    with pytest.raises(ValueError,match="level-8 archive"):
        reference_for({"level":8,"archive_sha256":"other"},tmp_path/"bad.npz")
    level16, _ = m3._configuration(CONFIG/"flow_n1_m3_level16.json",16)
    wrong = tmp_path/"wrong.npz"
    wrong.write_bytes(b"not the independent archive")
    with pytest.raises(ValueError):
        reference_for(level16,wrong)


def test_stage_advancement_requires_every_fresh_pair_and_stable_timing():
    cfg,_ = m3._configuration(CONFIG/"flow_n1_m3_level8.json",8)
    attempts = [dict(kind="cold",pair=n,arm=a,status="completed",accuracy_passed=True,
                     request_s=90. if a=="N1" else 150.)
                for n,order in enumerate(cfg["pair_order"],1) for a in order]
    state = dict(attempts=attempts)
    assert m3.level8_gate(state,cfg)["passed"]
    assert not m3.level8_gate(state,cfg)["two_x_any"]
    attempts[2]["request_s"] = 145.
    gate = m3.level8_gate(state,cfg)
    assert gate["faster_each_pair"] and gate["timing_unstable"] and not gate["passed"]
    attempts[2].update(request_s=90.,status="accuracy_failure",accuracy_passed=False)
    gate = m3.level8_gate(state,cfg)
    assert gate["complete"] and not gate["accuracy_passed"] and not gate["passed"]
    attempts.pop()
    assert not m3.level8_gate(state,cfg)["complete"]


def test_resource_gate_uses_phases_timeouts_and_memory():
    cfg,_ = m3._configuration(CONFIG/"flow_n1_m3_level16.json",16)
    stage = dict(setup_s=1.,native_fields_s=.15, projection_s=.25,
                 physical_output_checks_s=.1,serialization_s=.1)
    mesh = dict(velocity_dofs=59888,pressure_dofs=7651)
    records = [dict(arm=arm,start=round(t/.005),status="completed",mesh=mesh,
                    peak_process_rss_bytes=400*m3.MIB,stages=stage|{"advance_s":3.+t})
               for arm in ("N1","Nstar") for t in cfg["profile_start_s"]]
    history = {arm:{"estimate_to_actual":1.3} for arm in ("N1","Nstar")}
    assert m3.resource_gate(records,cfg,1700*m3.MIB,1800,history)["passed"]
    assert not m3.resource_gate(records,cfg,1700*m3.MIB,30,history)["passed"]
    assert not m3.resource_gate(records,cfg,700*m3.MIB,1800,history)["passed"]


def test_full_schedule_and_field_timestamp_rejection(tmp_path,monkeypatch):
    r = SimpleNamespace(dt=.005,wake_ids=list(range(800,1233)),space=None,case=None)
    screen = dict(sample_dt=.02,horizons=[[0.,.16],[6.,6.16]])
    emitted, locked = schedule(r,screen)
    assert len(emitted)==441 and len(locked)==16
    assert locked[:8]==list(range(4,33,4)) and locked[8:]==list(range(1204,1233,4))
    path = tmp_path/"bad.npz"
    np.savez(path,times=np.asarray(emitted)*r.dt,field_times=(np.asarray(locked)+1)*r.dt)
    from physgraph.experiments import flow_m3_reference as ref
    monkeypatch.setattr(ref,"ScreenChecks",lambda *args:None)
    with pytest.raises(ValueError,match="time grid"):
        rescore(r,screen,path)


def test_pressure_time_and_nonlinear_contract():
    job = dict(start=0,last=1,arm="N1")
    state = dict(step=1,status="accepted",time=.005,pressure_time=.005,nonlinear_tolerance=None,
                 line_search=[{"status":"accepted"}])
    run = dict(solved_steps=1,per_step=[state])
    m3._validate_steps(run,job,.005)
    state["pressure_time"] = 0.
    with pytest.raises(ValueError,match="timestamp"):
        m3._validate_steps(run,job,.005)
    state["pressure_time"] = .005
    state["line_search"].append({"status":"accepted"})
    with pytest.raises(ValueError,match="exactly one"):
        m3._validate_steps(run,job,.005)


def test_fresh_workers_same_policy_and_failure_retention(tmp_path,monkeypatch):
    # A separate interpreter serializes representative worker evidence.
    fake = tmp_path/"worker.py"
    fake.write_text("""
import json, os, sys
from pathlib import Path
from time import perf_counter
p=Path(sys.argv[-1])
job=json.loads(p.read_text())
folder=p.parent
(folder/'process.json').write_text(json.dumps({
  'pid':os.getpid(),'arm':job['arm'],'seed':job['start'],
  'threads':[os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')]
}))
if job.get('fail'):
    sys.exit(7)
(folder/'timing.json').write_text(json.dumps({
  'phase':'offline','monotonic_s':perf_counter(),'measured_s':.02
}))
(folder/'request.json').write_text(json.dumps({
  'status':'completed','accuracy_passed':True,'request_s':.02,
  'peak_process_rss_bytes':123,'stages':{},'linear':{}
}))
""")
    monkeypatch.setattr(m3,"CLI",fake)
    monkeypatch.setattr(m3,"_system_sample",lambda:{})
    state=dict(attempts=[],cpu_affinity=None,source_sha256="fixed")
    seeds = []
    for i,(arm,fail) in enumerate((("Nstar",True),("Nstar",False),("N1",False))):
        path=tmp_path/f"attempt_{i}"
        identity=dict(key=arm,kind="cold",cap_s=1,attempt=i+1,
                      retry_of="attempt_0" if i==1 else None)
        ok=m3._worker(state,identity,path,dict(arm=arm,start=0,fail=fail),lambda:None)
        assert ok is not fail
        seeds.append(json.loads((path/"process.json").read_text()))
    assert len({a["pid"] for a in seeds})==3
    assert all(a["threads"]==["1","1","1"] and a["seed"]==0 for a in seeds)
    failed,retry,match=state["attempts"]
    assert failed["status"]=="infrastructure_interruption" and failed["process_rc"]==7
    assert retry["retry_of"]==failed["dir"]
    assert match["request_s"]==match["charged_s"]==.02 < match["worker_process_s"]
    assert m3._used(state)==pytest.approx(failed["charged_s"]+.04)


def test_hard_timeout_charged_without_erasing_attempt(tmp_path):
    current = {"kind":"cold","cap_s":.05}
    state = {"attempts":[current]}
    (tmp_path/"timing.json").write_text(json.dumps({"phase":"measured","monotonic_s":perf_counter()-2.}))
    m3._collect_attempt(state,current,tmp_path,-9,2.,"timeout")
    assert current["status"]=="timeout" and m3._used(state)==.05


def test_level16_requires_verified_advancement_manifest(tmp_path,monkeypatch):
    old=tmp_path/"old.json"
    old.write_text(json.dumps({"level":8,"gate":{"passed":False},"source_sha256":"fixture"}))
    monkeypatch.setattr(m3,"environment_manifest",lambda:{"git_dirty":False,"source_sha256":"fixture"})
    with pytest.raises(ValueError,match="advancement"):
        m3.run_controller(level=16,config=CONFIG/"flow_n1_m3_level16.json",archive=tmp_path/"unknown",
                          output=tmp_path/"out",level8=old)


def test_plot_replay_resolves_relative_inputs_and_keeps_interrupted_output(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    root=Path("relative")
    folder=root/"attempt"
    folder.mkdir(parents=True)
    field=folder/"fields.npz"
    field.write_bytes(b"fixture")
    request=folder/"request.json"
    request.write_text(json.dumps(dict(status="completed",archive=field.name,sha256=file_sha256(field))))
    prefix=root/"pair_1_plots"
    prefix.mkdir()
    (prefix/"partial.log").write_text("previous attempt")
    state=dict(attempts=[dict(kind="cold",pair=1,arm="N1",dir=folder.name,
                              result_sha256=file_sha256(request))])
    monkeypatch.setattr(m3,"reference_for",lambda *args:(None,None,{}))

    def figures(out,reference,protocol,runs,name):
        assert Path(runs["N1"]["archive"]).is_absolute()
        (out/name).mkdir()
        file=out/name/"lift.png"
        file.write_bytes(b"figure")
        return [f"{name}/{file.name}"]

    monkeypatch.setattr(m3,"_plot_runs",figures)
    m3._plot(state,root,None,{"pair_order":[["N1","Nstar"]]})
    assert (prefix/"lift.png").read_bytes() == b"figure"
    assert list(root.glob(".pair_1_plots.*/previous_attempt/partial.log"))
    m3._plot(state,root,None,{"pair_order":[["N1","Nstar"]]})


def test_live_worker_memory_limit_retains_measured_peak(tmp_path,monkeypatch):
    fake=tmp_path/"worker.py"
    fake.write_text("import time\ntime.sleep(5)\n")
    monkeypatch.setattr(m3,"CLI",fake)
    monkeypatch.setattr(m3,"_rss",lambda pid:128)
    monkeypatch.setattr(m3,"_system_sample",lambda:{})
    state=dict(attempts=[],cpu_affinity=None,source_sha256="fixed")
    entry=dict(key="profile",kind="profile",cap_s=1,attempt=1)
    assert not m3._worker(state,entry,tmp_path/"attempt",{},lambda:None,ceiling=64)
    assert entry["status"]=="memory_cap"
    assert entry["memory_ceiling_bytes"]==64
    assert entry["peak_sampled_worker_rss_bytes"]==128
