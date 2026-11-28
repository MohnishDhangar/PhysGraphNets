"""FE physics gradient parity and deterministic two-step training."""
import numpy as np
import pytest

from physgraph.datasets.flow_pignn import split_manifest
from physgraph.evaluation.flow_pignn import summarize_attempts
from test_flow_pignn_contract import sample, trajectory


def test_lumped_divergence_matches_scipy_and_finite_difference():
    torch = pytest.importorskip("torch")
    from physgraph.fem.flow_operators import FlowOperators
    from physgraph.models.flow_pignn import FlowGraphBatch
    from physgraph.training.flow_pignn import FlowLoss

    mesh = sample()
    loss = FlowLoss(FlowGraphBatch(mesh), True)
    ops = FlowOperators(mesh.space, mesh.viscosity, quadrature_order=4, viscous_form="laplacian")
    u = np.random.default_rng(9).normal(size=(mesh.nu, 2))
    direction = np.random.default_rng(10).normal(size=u.shape)

    def scipy(values):
        div = ops.divergence @ values.T.ravel()
        return np.sum(div**2/ops.pressure_integrals)*(mesh.length/mesh.speed)**2/mesh.quality["area"]

    data = torch.tensor(u, requires_grad=True)
    result = loss.divergence(data)
    result.backward()
    assert result.item() == pytest.approx(scipy(u), rel=1e-13)
    derivative = (scipy(u+1e-6*direction)-scipy(u-1e-6*direction))/2e-6
    assert np.sum(data.grad.numpy()*direction) == pytest.approx(derivative, rel=1e-6)


def test_unrolled_training_is_repeatable_and_normalization_uses_training():
    torch = pytest.importorskip("torch")
    from physgraph.training.flow_pignn import TrainingConfig, train_flow

    train = [trajectory(sample(), .01)]
    validation = [trajectory(sample(name="held"), 50.)]
    split = split_manifest(train, validation)
    config = TrainingConfig(width=8, depth=2, epochs=1, unroll_steps=2, divergence_weight=.1)
    a, b = [train_flow(train, validation, config, split=split) for _ in range(2)]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0., atol=0.)
    assert a["scales"]["pressure"] < .01
    assert np.isfinite(a["best_validation"]) and a["history"][0]["training"][2] > 0.
    with pytest.raises(ValueError, match="pinned split"):
        train_flow(train, [trajectory(sample(name="other"), 3.)], config, split=split)


def test_accuracy_first_and_missing_cells_cannot_advance():
    rows = [dict(mode=mode, window=i, repeat=0, status="completed",
                 accuracy_passed=good, online_seconds=seconds)
            for i in (0, 1) for mode, good, seconds in
            (("cpu", True, 4.), ("inaccurate", False, .01), ("learned", True, 1.))]
    assert summarize_attempts(rows, ["cpu"], ["inaccurate", "learned"], 1, 2, 2.)["advanced"] == ["learned"]
    assert not summarize_attempts(rows[:-1], ["cpu"], ["learned"], 1, 2, 2.)["advanced"]
