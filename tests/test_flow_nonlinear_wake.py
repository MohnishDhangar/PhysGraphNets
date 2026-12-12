from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.fem.coupled_oseen import PreparedCoupledOseen
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.nonlinear_wake import ARMS, PreparedWakeStep
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.physics.cylinder_flow import CylinderFlowCase


@pytest.fixture
def cylinder():
    pytest.importorskip("dolfinx")
    case = CylinderFlowCase()
    return cylinder_flow_mesh(case,2),case


def test_arm_work_and_legacy_agreement(cylinder):
    mesh,case = cylinder
    dt = .005
    solvers = {name:PreparedWakeStep(mesh,case,dt,name) for name in ARMS}
    historical = PreparedCoupledOseen(mesh,case,dt)
    implicit = PreparedBDF2(mesh,case,dt)
    for step in (1,2,3):
        assert (solvers["N1"].fields()[1] is None)==(step==1)
        historical.step()
        implicit.step()
        for name,solver in solvers.items():
            row = solver.step()
            kinds = [item["kind"] for item in row["linear"]]
            assert solver.step_number==step and row["pressure_time"]==row["time"]==step*dt
            assert row["boundary_error"]==0.
            assert row["weak_divergence"]<1e-8
            if name=="O0":
                assert kinds==["oseen"]
                for u,v in zip(solver.fields(),historical.fields(),strict=True):
                    np.testing.assert_allclose(u,v,atol=1e-12,rtol=0.)
            if name=="P1":
                assert kinds==["oseen","picard"]
            if name=="N1":
                assert kinds==["newton"]
                assert len([x for x in row["line_search"] if x["status"]=="accepted"])==1
                assert row["nonlinear_tolerance"] is None
            if name in ("Nstar","P1_to_Nstar"):
                assert row["nonlinear_residual"]<=row["nonlinear_tolerance"]
                for u,v in zip(solver.fields(),implicit.fields(),strict=True):
                    np.testing.assert_allclose(u,v,atol=5e-10,rtol=0.)
        assert solvers["Nstar"].last_attempt["nonlinear_tolerance"] == pytest.approx(
            solvers["P1_to_Nstar"].last_attempt["nonlinear_tolerance"],abs=1e-19,rel=0.)


def test_mixed_actions_and_complete_jacobian(cylinder):
    mesh,case = cylinder
    dt = .005
    solver = PreparedWakeStep(mesh,case,dt,"Nstar")
    solver.step()
    solver._prepare_step()
    ops = FlowOperators(solver.space,case.viscosity,viscous_form="laplacian")
    rng = np.random.default_rng(417)
    u, p = solver.fields()
    u += rng.normal(0,.1,u.shape)
    p += rng.normal(0,.1,p.shape)
    up = np.r_[u.T.ravel(),p]
    canonical_velocity = solver.velocity.reshape(-1,2)[solver.layout.velocity_to_canonical].T.ravel()
    canonical_pressure = solver.pressure[solver.layout.pressure_to_canonical]
    canonical = np.r_[canonical_velocity,canonical_pressure]
    state = solver.state.x.array
    state[canonical] = up
    trial = rng.normal(0,.1,len(up))
    fixed = np.flatnonzero(np.isin(canonical,solver.fixed_mixed))
    trial[fixed] = 0.
    phase_mass = (1.5/dt)*ops.mass + ops.viscous

    solver.jacobian.zeroEntries()
    solver.assemble_matrix(solver.jacobian,solver.jacobian_form,bcs=solver.bcs)
    solver.jacobian.assemble()
    direction = solver.answer.duplicate()
    output = solver.answer.duplicate()
    direction.array[canonical] = trial
    solver.jacobian.mult(direction,output)
    _,jac = ops.convection(up[:2*ops.nv],jacobian=True)
    independent = (ops.saddle(phase_mass+jac,False)@trial)
    independent[fixed] = 0.
    np.testing.assert_allclose(output.array[canonical],independent,atol=2e-12,rtol=5e-12)

    esp = 1e-5
    measured = []
    for sign in (1,-1):
        state[canonical] = up+sign*esp*trial
        solver._read_residual()
        measured.append(solver.nonlinear_rhs.array[canonical].copy())
    np.testing.assert_allclose((measured[0]-measured[1])/(2*esp),independent,atol=2e-10,rtol=1e-9)

    solver.matrix.zeroEntries()
    solver.assemble_matrix(solver.matrix,solver.form)
    solver.matrix.assemble()
    solver.matrix.mult(direction,output)
    previous = solver.layout.previous.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical]
    older = solver.layout.older.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical]
    w = ops.basis@(2*previous-older)[ops.space.cells]
    v = trial[:2*ops.nv].reshape(2,-1).T
    grad = np.einsum("tqid,tic->tqcd",ops.grad,v[ops.space.cells])
    conv = ops.scatter(ops.weighted_basis_transpose@np.einsum("tqcd,tqd->tqc",grad,w))
    independent = ops.saddle(phase_mass,False)@trial
    independent[:2*ops.nv] += conv
    np.testing.assert_allclose(output.array[canonical],independent,atol=2e-12,rtol=5e-12)


def test_time_dependent_manufactured_natural_pressure(cylinder):
    mesh,dfg = cylinder
    nu = dfg.viscosity
    dt = .01

    def exact(x,t):
        return (1.+t)*x*np.array([1.,-1.])

    def force(ufl,domain,t):
        x,y = ufl.SpatialCoordinate(domain)
        return ufl.as_vector(((1.+(1.+t)**2)*x,(-1.+(1.+t)**2)*y))

    case = SimpleNamespace(viscosity=nu,boundary_velocity={key:exact for key in dfg.boundary_velocity})
    for arm in ("Nstar","P1_to_Nstar"):
        solver = PreparedWakeStep(mesh,case,dt,arm,forcing=force)
        initial = exact(solver.space.points,0.)
        solver.load_timed_history(0.,initial,0.,initial,None,pressure_datum="natural")
        assert solver.fields()[1] is None
        for step in (1,2,3):
            row = solver.step()
            u,p = solver.fields()
            time = step*dt
            assert row["momentum_l2"]<1e-11
            np.testing.assert_allclose(u,exact(solver.space.points,time),atol=1e-11,rtol=0.)
            np.testing.assert_allclose(p,nu*(1.+time),atol=1e-10,rtol=0.)
        assert CylinderLift(solver.space,dfg).outlet_residual(u,p)["conormal_l2"]<1e-10


def test_restart_and_failed_solve_are_transactional(cylinder,monkeypatch):
    mesh,case = cylinder
    dt = .005
    solver = PreparedWakeStep(mesh,case,dt,"N1")
    saved = []
    for _ in range(2):
        solver.step()
        saved.append(solver.fields())
    u,p = saved[-1]
    restart = PreparedWakeStep(mesh,case,dt,"N1")
    with pytest.raises(ValueError,match="trace"):
        restart.load_timed_history(2*dt,u+1.,dt,saved[0][0],p,pressure_datum="natural")
    assert restart.step_number==0
    restart.load_timed_history(2*dt,u,dt,saved[0][0],p,pressure_datum="natural")
    with monkeypatch.context() as patch:
        def fail(*args,**kwargs):
            raise RuntimeError("injected linear failure")

        patch.setattr(restart,"_linear_trial",fail)
        with pytest.raises(RuntimeError,match="injected"):
            restart.step()
        assert restart.step_number==2
        assert [r["retry"] for r in restart.last_attempt["linear"]]==[0,1]
        assert restart.last_attempt["status"]=="failed"
        for actual,expected in zip(restart.fields(),(u,p),strict=True):
            np.testing.assert_array_equal(actual,expected)
    restart.step()
    solver.step()
    for a,b in zip(restart.fields(),solver.fields(),strict=True):
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=0.)


def test_pressure_plots_select_physical_frames_by_grid_index(tmp_path,monkeypatch):
    from physgraph.experiments import flow_nonlinear_wake as run

    dt = .005
    steps = (1138,1220)
    times = np.array([i*dt for i in steps])
    assert times[-1]!=6.1
    rows = [dict(time=float(t)) for t in times]
    profile = np.array([[1.,2.],[3.,4.]])
    np.savez(tmp_path/"trace.npz",times=times,cylinder_pressure=profile)
    reference = SimpleNamespace(dt=dt,rows=dict(zip(steps,rows)),traces=dict(zip(steps,profile)),
                                lift=SimpleNamespace(theta=np.arange(2.)))

    def inspect(output,wake,phase,angular,**kwargs):
        assert angular["times"]==[5.69,6.1]
        np.testing.assert_array_equal(angular["sampled"]["N1"],profile)
        np.testing.assert_array_equal(angular["sampled"]["reference"],profile)
        return ["cylinder_pressure.png"]

    monkeypatch.setattr(run,"save_wake_plots",inspect)
    cfg = dict(dense_from=4.,trace_times=[5.69,6.1])
    runs = {"N1":dict(rows=rows,status="completed",archive="trace.npz",phase={})}
    assert run._plot_runs(tmp_path,reference,cfg,runs,"plots")==["plots/cylinder_pressure.png"]
