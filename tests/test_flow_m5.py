from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from physgraph.datasets.mixed_corrections import freeze_splits, read_system, write_system
from physgraph.experiments.flow_m5 import learning_ceiling
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


@pytest.fixture(scope="module")
def cylinder():
    pytest.importorskip("dolfinx")
    case = CylinderFlowCase()
    return cylinder_flow_mesh(case,2),case


def test_current_nonzero_semantics_with_configured_ksp(cylinder):
    mesh,case = cylinder
    baseline = PreparedWakeStep(mesh,case,.005,"N1")
    zero = baseline.step()
    target = PreparedWakeStep(mesh,case,.005,"N1")

    def independent(system):
        ia,ja,a = system.matrix.getValuesCSR()
        x = spsolve(csr_matrix((a,ja,ia),shape=system.matrix.getSize()),system.right_hand_side)
        x[system.fixed] = 0.
        return system.guess(x)
    target.correction_initializer = independent
    guessed = target.step()
    trial, = guessed["linear"]
    guess, = guessed["initializers"]
    assert guess["nonzero"] and 0<=guess["initial_true_residual"]<guess["zero_true_residual"]
    assert trial["iterations"] < zero["linear"][0]["iterations"]
    assert trial["linear_accepted"] and not target.ksp.getInitialGuessNonzero()
    for a,b in zip(baseline.fields(),target.fields(),strict=True):
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=0.)


@pytest.mark.parametrize("invalid",["mesh","layout","timestep","datum","token","trace","nonfinite","residual"])
def test_rejected_guess_retries_once_from_accepted_history(cylinder, invalid):
    mesh,case = cylinder
    base = PreparedWakeStep(mesh,case,.005,"N1")
    solver = PreparedWakeStep(mesh,case,.005,"N1")
    base.step()
    solver.step()

    def fail(system):
        x = np.zeros(system.shape)
        expected = dict(mesh=("mesh_sha256","different"),layout=("layout_sha256","different"),
                        timestep=("dt",1.),datum=("pressure_datum","mean_zero"))
        candidate = system.guess(x)
        if invalid in expected:
            k,v = expected[invalid]
            return replace(candidate,identity=replace(candidate.identity,**{k:v}))
        if invalid=="token":
            return replace(candidate,system_token=object())
        if invalid=="trace":
            x[system.fixed[0]]=1.
        elif invalid=="nonfinite":
            x[0]=float("nan")
        else:
            free = np.setdiff1d(np.arange(len(x)),system.fixed)
            x[free[0]]=1e4
        return candidate
    solver.correction_initializer = fail
    actual = solver.step()
    base.step(refresh_preconditioner=True)
    assert solver.step_number==2 and actual["pressure_time"]==.01
    assert len(actual["linear"])==1 and actual["linear"][0]["retry"]==0
    assert len(actual["learned_attempt"]["linear"])==1 and actual["learned_attempt"]["status"]=="failed"
    assert not solver.ksp.getInitialGuessNonzero()
    for a,b in zip(solver.fields(),base.fields(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_zero_guess_parity_and_failed_fallback_does_not_commit(cylinder, monkeypatch):
    mesh,case = cylinder
    base = PreparedWakeStep(mesh,case,.005,"N1")
    solver = PreparedWakeStep(mesh,case,.005,"N1",
                              correction_initializer=lambda sys:sys.guess(np.zeros(sys.shape)))
    base.step()
    solver.step()
    for a,b in zip(base.fields(),solver.fields(),strict=True):
        np.testing.assert_array_equal(a,b)
    before = tuple(a.copy() for a in solver.fields())
    older = solver.layout.older.x.array.copy()
    count = []

    def fail(*args,**kwargs):
        count.append(1)
        raise RuntimeError("synthetic solver rejection")
    monkeypatch.setattr(solver,"_linear_trial",fail)
    with pytest.raises(RuntimeError,match="synthetic"):
        solver.step()
    assert len(count)==2 and solver.step_number==1
    np.testing.assert_array_equal(older,solver.layout.older.x.array)
    for a,b in zip(before,solver.fields(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_frozen_physical_case_split_and_verified_sparse_targets(cylinder, tmp_path):
    from dataclasses import asdict
    from physgraph.datasets.flow_pignn import identity

    mesh,case = cylinder
    digest = identity(asdict(case))
    with pytest.raises(ValueError,match="multiple splits"):
        freeze_splits(tmp_path/"bad.json",[("a","train",False),("a","validation",False)])
    path = tmp_path/"split.json"
    freeze_splits(path,[("a","train",False),("b","validation",False),(digest,"test",True)])
    solver = PreparedWakeStep(mesh,case,.005,"N1")

    def capture(system):
        ia,ja,a = system.matrix.getValuesCSR()
        x = spsolve(csr_matrix((a,ja,ia),shape=system.matrix.getSize()),system.right_hand_side)
        x[system.fixed] = 0.
        file = tmp_path/"system.npz"
        row = write_system(file,system,case,x,path)
        arrays = read_system(file,row["sha256"],path)
        np.testing.assert_array_equal(arrays["target"],x)
        assert str(arrays["split"])=="test"
        with pytest.raises(ValueError,match="checksum"):
            read_system(file,"0"*64,path)
        return system.guess(x)
    solver.correction_initializer = capture
    row = solver.step()
    assert "learned_attempt" not in row


def test_level16_ksp_arithmetic_reports_overhead():
    old = learning_ceiling(374.104,211.529)
    slow = learning_ceiling(374.104,211.529,35.)
    assert old["removal_fraction_for_2x"]==pytest.approx(.884,abs=.001)
    assert old["optimistic_speedup"]>2>slow["optimistic_speedup"]


def test_promotion_and_training_gates_keep_workload_and_budget_boundaries():
    from physgraph.experiments.flow_m5_gates import d1_gate, d2_gate, opportunity_gate, promotion_verdict

    opportunity = opportunity_gate(100.,55.,20.,8.)
    assert opportunity["bounded_track_a_pilot"] and not opportunity["track_a_as_primary"]
    assert d1_gate({"opportunity":opportunity})["decision"]=="HOLD"
    assert d2_gate({"track_a_primary_misses_2x":True})["decision"]=="REDIRECT"
    frozen = {key+"_sha256":"hash" for key in ("model","normalization","case_splits","fallback","workload",
                                               "timing_protocol","fastest_qualified_baseline")}
    pairs = [dict(baseline_s=10.,candidate_s=4.,physical_gates_passed=True,resources_passed=True,
                  fallbacks=[{"step":7}]),
             dict(baseline_s=10.,candidate_s=5.2,physical_gates_passed=True,resources_passed=True,fallbacks=[])]
    assert promotion_verdict(pairs,frozen)["passed"]
    pairs[0]["physical_gates_passed"] = False
    assert not promotion_verdict(pairs,frozen)["passed"]
