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
