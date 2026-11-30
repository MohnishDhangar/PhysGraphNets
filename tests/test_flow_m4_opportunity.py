from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.experiments.flow_m4_opportunity import _safeguards, protocol, select_candidate
from physgraph.experiments.flow_m4_probes import CorrectionHistory, FixedSystems
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


def test_predeclared_caps_cover_the_complete_allocation():
    cfg,_ = protocol()
    cap = cfg["caps_s"]
    assert 4*(cap["fixed"]+cap["deterministic"]+cap["graph"])+cap["safeguards"]+cap["zero"]==600
    assert cfg["memory_reserve_bytes"]==512*1024**2


@pytest.fixture(scope="module")
def small():
    pytest.importorskip("dolfinx")
    case = CylinderFlowCase()
    return SimpleNamespace(case=case, mesh=cylinder_flow_mesh(case,2), dt=.005)


def test_replay_uses_actual_iteration_zero_residual_and_keeps_autonomous_correction(small):
    cfg,_ = protocol()
    history = CorrectionHistory()
    trial = PreparedWakeStep(small.mesh,small.case,small.dt,"N1")
    baseline = PreparedWakeStep(small.mesh,small.case,small.dt,"N1")
    fixed = FixedSystems(cfg|{"replay_offsets":[1,2]},0,history)
    trial.current_system_observer = fixed
    for _ in range(2):
        row = trial.step()
        history.accept(trial,row)
        baseline.step()
    np.testing.assert_array_equal(trial.fields()[0],baseline.fields()[0])
    np.testing.assert_array_equal(trial.fields()[1],baseline.fields()[1])
    measured = fixed.samples[0]["results"]
    assert measured["default"]["iterations"]>measured["oracle"]["iterations"]
    assert measured["oracle"]["ksp_initial_residual"] < measured["default"]["ksp_initial_residual"]
    assert measured["default"]["correction_error_linf"] < cfg["correction_atol"]
    assert select_candidate([{"fixed_samples":fixed.samples}]) in ("previous","extrapolated","preconditioner")


def test_archive_free_safeguards_and_restart(small,tmp_path):
    result = _safeguards(small,tmp_path)
    assert result["cases"]["gauge"]["fallback"]
    assert result["cases"]["ksp_nonconvergence"]["fallback"]
    assert result["cases"]["double_ksp_failure"]["failed"]
    assert result["restart_pressure_time_s"] == .01


def test_split_output_preserves_native_checkpoint_and_replays_projection(small,tmp_path):
    from physgraph.experiments.flow_m3_cold import spool_for
    from physgraph.experiments.flow_m3_reference import frozen_settings
    from physgraph.experiments.flow_nonlinear_wake import _request
    from physgraph.evaluation.flow_wake_lift import CylinderLift
    from physgraph.fem.stokes import taylor_hood_space
    from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection

    grid = SimpleNamespace(case=small.case, mesh=small.mesh, dt=small.dt,
                           space=taylor_hood_space(small.mesh),wake_ids=[1])
    _, screen = frozen_settings()
    files = []
    for split in (False,True):
        folder = tmp_path/str(split)
        folder.mkdir()
        spool = spool_for(grid,folder)
        result = _request(grid,"N1",0,2,[1,2],[1],screen,folder/"fields.npz",max_seconds=60.,
                          frame_spool=spool,defer_profile_output=split)
        assert result["status"]=="completed"
        files.append((folder,result,list(spool.frames([1,2]))))
    a,b = files
    observer = CylinderLift(grid.space,grid.case)
    project = PrescribedTraceVelocityProjection(observer.monitor.ops,np.concatenate(list(observer.monitor.fixed.values())))
    for (i,u,p),(j,raw,stored_p) in zip(a[2],b[2],strict=True):
        assert i==j
        np.testing.assert_array_equal(project.project(raw),u)
        np.testing.assert_array_equal(stored_p,p)
    with np.load(a[0]/a[1]["checkpoint"]) as left, np.load(b[0]/b[1]["checkpoint"]) as right:
        for key in ("velocity","older","pressure","step","dt"):
            np.testing.assert_array_equal(left[key],right[key])


def test_graph_readmission_excludes_completed_and_failed_worker_attempts():
    from physgraph.experiments.flow_m4_opportunity import _pending_graph

    state = dict(
        attempts=[dict(arm="graph",start=0,status="completed"),
                  dict(arm="graph",start=600,status="memory_cap"),
                  dict(arm="fixed",start=1100,status="completed")],
        skipped=[dict(mode="graph",start=start,reason="live resources")
                 for start in (0,600,1100)]
        + [dict(mode="graph",start=800,reason="time envelope or allocation")],
    )
    assert list(_pending_graph(state,[0,600,800,1100])) == [1100]


def test_graph_continuation_keeps_published_artifacts_and_charges(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from physgraph.experiments import flow_m4 as controller
    from physgraph.experiments import flow_m4_opportunity as opportunity
    from physgraph.profiling.flow_linear import file_sha256

    root = tmp_path/"recovered"/"production"
    published = root/"outputs"/"published"
    continued = root/"outputs"/"continuation"
    published.mkdir(parents=True)
    historical = tmp_path/"recovered"/"flow-n1-m4"/"outputs"/"m4-final-verification"
    historical.mkdir(parents=True)
    for path in (historical/"registry.json",published/"registry.json"):
        path.write_text("{}")
    (published/"before-graph-readmission.json").write_text("{}")
    (published/"seeds").mkdir()
    seed = published/"seeds"/"600.npz"
    seed.write_bytes(b"frozen seed")
    result_dir = published/"startup"
    result_dir.mkdir()
    (result_dir/"request.json").write_text('{"status":"completed"}')
    state = dict(status="campaign_finished", allocation_sha256="allocation",
                 split_output_sha256="split", charged_s=50,
                 allocation=dict(id="test",aggregate_s=600),
                 graph_readmission=dict(order=[600]),
                 attempts=[dict(arm="graph",start=0,dir="startup",charged_s=50,
                                artifacts_sha256={"request.json":file_sha256(result_dir/"request.json")})],
                 skipped=[dict(mode="graph",start=600,reason="live resources",cap_s=50)],
                 seed_sha256={"600":file_sha256(seed)})
    manifest = published/"manifest.json"
    manifest.write_text(json.dumps(state))
    sealed = file_sha256(manifest)
    evidence = root/"outputs"/"evidence.json"
    evidence.write_text(json.dumps(dict(files={"outputs/published/manifest.json":{"sha256":sealed}})))
    claims = tmp_path/"claims"
    monkeypatch.setattr(opportunity,"ROOT",root)
    monkeypatch.setattr(opportunity,"CPU_LOCK",tmp_path/"cpu.lock")
    monkeypatch.setattr(opportunity,"CLAIMS",claims)
    monkeypatch.setattr(controller,"CLAIMS",claims)
    monkeypatch.setattr(opportunity,"protocol",lambda: (dict(starts=[0,600],aggregate_s=600),"allocation"))
    monkeypatch.setattr(opportunity,"split_output_protocol",lambda: ({},"split"))
    monkeypatch.setattr(opportunity,"environment_manifest",lambda: dict(git_dirty=False))
    opportunity.prepare_graph_continuation(published,continued,evidence)
    fork = json.loads((continued/"manifest.json").read_text())
    assert fork["attempts"] == state["attempts"]
    assert fork["charged_s"] == 50
    assert fork["wake_continuation"]["pending_starts"] == [600]
    assert file_sha256(continued/"published-manifest.json") == file_sha256(manifest) == sealed
    assert (continued/"startup"/"request.json").read_bytes() == (result_dir/"request.json").read_bytes()
    claim = claims/"test-opportunity-wake-continuation.json"
    assert Path(json.loads(claim.read_text())["output"]) == continued
    with pytest.raises(ValueError,match="already has a canonical wake continuation"):
        opportunity.prepare_graph_continuation(published,root/"outputs"/"duplicate",evidence)
