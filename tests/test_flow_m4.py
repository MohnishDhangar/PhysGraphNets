import json
from pathlib import Path
import time

import numpy as np
import pytest

from physgraph.experiments import flow_m4
from physgraph.experiments.flow_m3_reference import frozen_settings
from physgraph.experiments.flow_m4_forecast import forecast
from physgraph.experiments.flow_m4_workload import geometry, geometry_record, load_protocol, output_schedule
from physgraph.experiments.flow_n1_m3 import _exclusive
from physgraph.fem.stokes_boundary import stokes_facets
from physgraph.profiling.flow_linear import file_sha256


@pytest.fixture(scope="module")
def protocol():
    return load_protocol()[0]


def test_workload_grids_preserve_full_native_cadence(protocol):
    _, screen = frozen_settings()
    for key, steps, dt, count in (("M4-B",1232,.005,441),("M4-D1",1232,.005,441),("M4-D2",3200,.0025,3200)):
        spec = protocol["campaigns"][key]
        assert (spec["steps"],spec["dt"]) == (steps,dt)
        # Schedule has no dependency on the numerical size of the mesh.
        from types import SimpleNamespace
        grid = SimpleNamespace(dt=dt,final=steps,wake_ids=list(range(round(4/dt),steps+1)))
        output, locked = output_schedule(grid,spec,screen)
        assert len(output)==count and output[-1]==steps
        assert len(locked)==(0 if key=="M4-D2" else 16)
        if key=="M4-D2":
            assert output==list(range(1,3201))


def test_seeded_remesh_identity_orientation_and_normals(protocol):
    states = {}
    for key in ("M4-B","M4-C-R1","M4-C-R2"):
        grid = geometry(protocol["campaigns"][key],protocol)
        record = geometry_record(grid)
        facets = {tuple(sorted(map(tuple,grid.mesh.nodes[list(f.vertices)]))):(f.tag,*f.normal)
                  for f in stokes_facets(grid.mesh)}
        states[key] = record,facets
        assert record["minimum_signed_area"]>0.
        assert record["mesh_quality"]["holes"]==1
        assert record["mesh_quality"]["min_scaled_quality"]>1e-4
    a,b,c = states.values()
    assert a[1]==b[1]==c[1]
    assert len({x[0]["mesh_sha256"] for x in states.values()})==3
    original = a[0]["velocity_dofs"]+a[0]["pressure_dofs"]
    for data,_ in (b,c):
        assert .9 <= (data["velocity_dofs"]+data["pressure_dofs"])/original <= 1.1


def test_no_cold_reference_state_is_accepted(tmp_path, protocol):
    from physgraph.experiments.flow_m4_workload import integrate

    _, digest = load_protocol()
    job = dict(kind="cold", campaign="M4-B", protocol_sha256=digest, arm="N1",
               start=0, last=1232, archive="/independent/reference")
    with pytest.raises(ValueError,match="reference paths"):
        integrate(job,tmp_path,None,time.perf_counter())
    job.pop("archive")
    job["seed_sha256"]="anything"
    with pytest.raises(ValueError,match="seeded cold"):
        integrate(job,tmp_path,None,time.perf_counter())


def test_forecast_counts_every_step_and_refuses_missing_phases(protocol):
    spec = protocol["campaigns"]["M4-D2"]
    stages = dict(advance_s=24.,native_fields_s=24.,projection_s=0.,physical_output_checks_s=0.,
                  spool_write_s=0.,setup_s=3.,serialization_s=1.,spool_bytes=4000)
    phases = [dict(arm=arm,start=round(t/spec["dt"]),stages=stages,peak_process_rss_bytes=2000)
              for t in protocol["profile_times_s"] for arm in ("N1","Nstar")]
    state = dict(workload=spec,fields=[3200,0],mesh=dict(velocity_dofs=200,pressure_dofs=50))
    predicted = forecast(state,protocol,phases)["N1"]
    assert sum(predicted["phase_steps"])==3200
    assert predicted["conservative_s"] > predicted["central_s"] > 6400
    with pytest.raises(ValueError,match="four verified"):
        forecast(state,protocol,phases[:-1])


def test_run_order_and_ratio_spread_gate(protocol):
    attempts = [dict(stage="run",arm="Nstar",request_s=120.),dict(stage="run",arm="N1",request_s=100.),
                dict(stage="score",accuracy_passed=True),dict(stage="score",accuracy_passed=True)]
    state = dict(campaign="M4-B",attempts=attempts,
                 original_pair=[dict(arm="N1",request_s=100.,accuracy_passed=True),
                                dict(arm="Nstar",request_s=160.,accuracy_passed=True)])
    result = flow_m4.summarize(state,protocol)
    assert [row["order"] for row in result["pairs"]]==[["N1","Nstar"],["Nstar","N1"]]
    assert result["accuracy_passed"] and result["timing_comparability_hold"]
    assert not result["timing_passed"] and result["qualified_classical"] is None


@pytest.mark.parametrize("reason",["timeout","disk_cap"])
def test_watchdog_retains_and_charges_failed_attempt(tmp_path, monkeypatch, reason):
    out = tmp_path/"out"
    out.mkdir()
    folder = out/"attempt"
    folder.mkdir()
    cli = tmp_path/"fake_worker.py"
    body = """
import json
from pathlib import Path
import sys, time
folder = Path(sys.argv[-1]).parent
(folder/'timing.json').write_text(json.dumps(dict(phase='measured',monotonic_s=time.perf_counter())))
"""
    if reason=="disk_cap":
        body += "(folder/'large.dat').write_bytes(b'x'*1000000)\n"
    cli.write_text(body+"time.sleep(10)\n")
    monkeypatch.setattr(flow_m4,"CLI",cli)
    monkeypatch.setattr(flow_m4,"memory_sample",lambda pid: {"worker":{},"host_available_bytes":2**30,"cgroups":{}})
    state = dict(attempts=[],charged_s=0.)
    cfg = dict(memory_reserve_bytes=512*1024**2)
    auth = dict(disk_budget_bytes=80000,disk_reserve_bytes=1024,aggregate_s=1)
    with _exclusive(tmp_path/"test.lock") as lease:
        assert not flow_m4._exec_worker(out,folder,{"arm":"N1"},1,state,lambda:None,cfg,auth,"run",0,lease)
    attempt, = state["attempts"]
    assert attempt["status"]==reason and 0.<attempt["charged_s"]<=1.
    assert attempt["process_rc"]!=0 and "worker.log" in attempt["artifacts_sha256"]
    assert attempt["artifacts_sha256"]["memory.jsonl"]==file_sha256(folder/"memory.jsonl")


def test_profile_recheck_preserves_refusal_and_prevents_repeat_after_worker(tmp_path, monkeypatch):
    from physgraph.experiments.flow_n1_m3 import _atomic

    monkeypatch.setattr(flow_m4,"CLAIMS",tmp_path/"claims")
    auth = {"id":"written-startup"}
    state = dict(allocation_sha256="frozen",attempts=[],launch_blocker={"stage":"profile"})
    old, next_, extra = [tmp_path/name for name in ("old","next","extra")]
    for out in (old,next_,extra):
        out.mkdir()
    flow_m4._claim("profile",old,state,auth)
    _atomic(old/"manifest.json",state)
    flow_m4._claim("profile",next_,state,auth)
    _atomic(next_/"manifest.json",state|{"attempts":[{"status":"memory_cap"}]})
    with pytest.raises(ValueError,match="already claimed"):
        flow_m4._claim("profile",extra,state,auth)
    assert len(list((tmp_path/"claims").glob("*.json")))==2


def test_reference_calibration_keeps_the_full_reference_contract():
    from physgraph.experiments.flow_m4_reference_generation import _spec
    from physgraph.experiments.flow_m4_workload import load_protocol

    config, _ = load_protocol()
    full = _spec(config, "M4-C-R1")
    assert full["steps"] == 1232
    assert _spec(config, "M4-C-R1", "startup") == full | {"steps": 32}
    with pytest.raises(ValueError, match="restricted to the level-16 remeshes"):
        _spec(config, "M4-D1", "startup")
    with pytest.raises(ValueError, match="unknown reference scope"):
        _spec(config, "M4-C-R1", "other")


def test_reference_prefix_checks_native_reactions_at_chunk_boundary(tmp_path):
    from physgraph.experiments.cylinder_stream import run_streamed_cylinder
    from physgraph.experiments.flow_m4_workload import checked_reference

    pytest.importorskip("dolfinx")
    config, _ = load_protocol()
    grid = geometry({"mesh": "original", "level": 2, "dt": .005, "steps": 5}, config)
    report = run_streamed_cylinder(output=tmp_path, level=2, dt=.005, final_time=.02,
                                   chunk_steps=3, external=True)
    assert report["metrics"]["fenicsx"]["steps_compared"] == 4
    # This test independently solves its fixture even in an uncommitted test checkout.
    report["git_dirty"] = False
    (tmp_path/"manifest.json").write_text(json.dumps(report))
    archive = tmp_path/"trajectory"
    with pytest.raises(ValueError, match="complete independently verified"):
        checked_reference(archive, grid)
    prefix = checked_reference(archive, grid, prefix=True)
    assert prefix["completed_steps"] == 4
    force, = prefix["force"]
    assert force["time_s"] == .02
    assert max(force["reaction_error"], force["surface_error"]) <= 1e-10
