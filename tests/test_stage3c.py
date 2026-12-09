import sys
import numpy as np
import pytest
from scipy import sparse

from physgraph.experiments.stage3c.block import Backend, BlockSolve, residual
from physgraph.experiments.stage3c.capability import probe
from physgraph.experiments.stage3c.intake import checked_split
from physgraph.experiments.stage3c.replay import projection_checks
from physgraph.experiments.stage1_dfg import geometry
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection


def test_ordering_includes_pressure_and_both_velocity_components():
    fixed = np.array([1,3])
    indices = np.array([0,2,4,6,8,9])
    assert checked_split(indices,fixed,4,2)==4
    for wrong in (indices[::-1],indices[:-1],indices.astype(float)):
        with pytest.raises(ValueError):
            checked_split(wrong,fixed,4,2)


def test_original_residual_and_signed_schur():
    a = sparse.csr_matrix([[2.,0.,1.],[0.,3.,2.],[1.,2.,0.]])
    solver = BlockSolve(a,2,Backend(False))
    for scale in (1.,1e-14,0.):
        b = scale*np.array([1.,0.,-1.])
        x,_ = solver.solve(b)
        r = residual(a,b,x,2)
        assert r["accepted"]
        np.testing.assert_allclose(x,np.linalg.solve(a.toarray(),b),rtol=1e-10,atol=1e-28)
        if not scale:
            assert r["relative"] is None
    assert not residual(a,np.zeros(3),np.ones(3),2)["accepted"]


def test_unavailable_backend_preserves_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules,"cupy",None)
    assert not probe()["gpu_ready"]
    assert Backend(False).xp is np


def test_projection_rejects_trace_change_and_divergent_input():
    g = geometry(dict(level=2,dt=.005,last=1))
    c = ScreenChecks(g.space,g.case)
    fixed = np.unique(np.concatenate(list(c.fixed.values())))
    u = np.random.default_rng(9).normal(size=(c.ops.nv,2))
    for name, ids in c.fixed.items():
        u[ids] = g.case.boundary_velocity[name](g.space.points[ids],.12)
    ref = PrescribedTraceVelocityProjection(c.ops,fixed).project(u)
    p = np.zeros(c.ops.np)
    def accepted(candidate):
        return projection_checks(c,fixed,u,ref,candidate,p,.12)["passed"]
    assert accepted(ref)
    assert not accepted(u)
    bad = ref.copy()
    bad[fixed[0],0] += .01
    assert not accepted(bad)
