import pytest
torch = pytest.importorskip('torch')
from physgraph.models.general_gnn import GeneralGraphNetwork


@pytest.mark.parametrize('outputs', [1, 3])
@pytest.mark.parametrize('global_exchange', [True, False])
def test_equivariance_batch_isolation_and_boundary_gradients(outputs, global_exchange):
    with torch.random.fork_rng():
        torch.manual_seed(3)
        model = GeneralGraphNetwork(6, 2, outputs=outputs, global_exchange=global_exchange)
        nodes = torch.randn(6, 9, dtype=torch.float64, requires_grad=True)
        edges = torch.randn(8, 8, dtype=torch.float64)
        edge = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])
        graph = torch.tensor([0, 0, 0, 1, 1, 1])
        shape = (6,) if outputs == 1 else (6, outputs)
        mask = torch.zeros(shape, dtype=torch.bool); mask[0] = True; mask[3] = True
        values = torch.full(shape, 2., dtype=torch.float64)
        field = model(nodes, edges, edge, mask, values, graph)
        assert torch.equal(field[mask], values[mask])
        changed = nodes.detach().clone(); changed[3:] += 7
        torch.testing.assert_close(model(changed, edges, edge, mask, values, graph)[:3], field[:3])
        perm = torch.tensor([5, 2, 0, 4, 1, 3]); inv = torch.argsort(perm)
        torch.testing.assert_close(model(nodes[perm], edges, inv[edge], mask[perm], values[perm], graph[perm]), field[perm])
        field.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
