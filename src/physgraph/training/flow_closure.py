"""Offline supervised fit of conservative momentum-load defects."""
import numpy as np
import torch

from physgraph.models.flow_closure import MomentumClosure


def fit_momentum_closure(examples, *, seed, epochs, learning_rate):
    torch.manual_seed(seed)
    model = MomentumClosure()
    with torch.no_grad():
        model.feature_scale.copy_(torch.sqrt(torch.stack([
            (forward.square().mean(dim=0)+reverse.square().mean(dim=0))*.5
            for _, (forward, reverse), _ in examples]).mean(dim=0)).clamp(min=1e-5))
        model.load_scale.copy_(torch.sqrt(torch.stack([load.square().mean()
                                                      for _, _, load in examples]).mean()).clamp(min=1e-15))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    random = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        total = 0.
        for i in random.permutation(len(examples)):
            graph, features, target = examples[i]
            optimizer.zero_grad()
            loss = (model(graph, features)-target/model.load_scale).square().mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        losses.append(total/len(examples))
    return model.eval(), losses
