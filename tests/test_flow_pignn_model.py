"""Optional CPU graph behavior and reindexed mesh equivariance."""
from dataclasses import replace
import io

import numpy as np
import pytest

from test_flow_pignn_contract import sample, trajectory


def test_shapes_pressure_trace_zero_dt_and_checkpoint():
    torch = pytest.importorskip("torch")
    from physgraph.models.flow_pignn import FlowGraphBatch, MeshGraphFlowNet

    mesh = sample()
    graph = FlowGraphBatch(mesh, pressure_datum="mean_zero")
    model = MeshGraphFlowNet(8, 2)
    u, p = graph.tensors(trajectory(mesh).frames[0])
    stationary, missing = model(graph, u, p, 0., 0.)
    torch.testing.assert_close(stationary, u, atol=0., rtol=0.)
    assert missing is None
    for t in (.02, .04):
        u, p = model(graph, u, p, t, .02)
        mesh.validate(graph.state(t, u, p))
        np.testing.assert_array_equal(u.detach().numpy()[mesh.fixed], mesh.trace(t)[mesh.fixed])
        assert p.shape == (mesh.np,)
    state = io.BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    restored = MeshGraphFlowNet(8, 2)
    restored.load_state_dict(torch.load(state, weights_only=True))
    for expected, actual in zip(model(graph, u, p, .06, .02), restored(graph, u, p, .06, .02), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    different = sample(3)
    remeshed = FlowGraphBatch(different)
    result = model(remeshed, *remeshed.tensors(trajectory(different).frames[0]), .02, .02)
    assert result[0].shape == (different.nu, 2) and result[1].shape == (different.np,)


def test_relabelled_graph_equivariance_and_translation_invariant_edges():
    torch = pytest.importorskip("torch")
    from physgraph.models.flow_pignn import FlowGraphBatch, MeshGraphFlowNet

    a = sample()
    mesh = a.space.mesh
    order = np.random.default_rng(3).permutation(a.np)
    inverse = np.argsort(order)
    b = sample(mesh=replace(mesh, nodes=mesh.nodes[order], triangles=inverse[mesh.triangles],
                            boundary=mesh.boundary[order], boundary_edges=inverse[mesh.boundary_edges]))
    original = {tuple(x): i for i, x in enumerate(a.space.points)}
    permutation = [original[tuple(x)] for x in b.space.points]
    ga, gb = FlowGraphBatch(a), FlowGraphBatch(b)
    torch.testing.assert_close(ga.edge, FlowGraphBatch(a).edge, rtol=0., atol=0.)
    translated = FlowGraphBatch(sample(mesh=replace(mesh, nodes=mesh.nodes+[1., 2.])))
    torch.testing.assert_close(ga.edge, translated.edge, rtol=0., atol=2e-15)
    model = MeshGraphFlowNet(8, 2)
    u, p = ga.tensors(trajectory(a, .1).frames[1])
    ua, pa = model(ga, u, p, .04, .02)
    ub, pb = model(gb, u[permutation], p[order], .04, .02)
    torch.testing.assert_close(ua[permutation], ub, rtol=0., atol=2e-14)
    torch.testing.assert_close(pa[order], pb, rtol=0., atol=2e-14)
    assert torch.count_nonzero(pb[gb.outlet]) == 0
