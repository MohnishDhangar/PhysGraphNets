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
