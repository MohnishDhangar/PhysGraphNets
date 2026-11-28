"""Fixed-budget supervised training for the architecture screen."""
import numpy as np
import torch

from physgraph.models.flow_model_screen import ScreenGraphNetwork


def train_screen_model(examples, *, scheme, width, seed, epochs, dt):
    torch.manual_seed(seed)
    model = ScreenGraphNetwork(width, scheme)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        model.scale.copy_(torch.sqrt(torch.stack([
            (((target-state)/graph.speed)**2).mean(dim=0)
            for graph, state, target, _ in examples]).mean(dim=0)).clamp(min=1e-5))
    losses = []
    for _ in range(epochs):
        epoch = 0.
        for i in rng.permutation(len(examples)):
            graph, state, target, time = examples[i]
            optimizer.zero_grad()
            answer = model(graph, state, time, dt)
            error = (answer-target)/(model.scale*graph.speed)
            loss = .5*(error[:, :2].square().mean()+error[:graph.np, 2].square().mean())
            loss.backward()
            optimizer.step()
            epoch += float(loss.detach())
        losses.append(epoch/len(examples))
    return model.eval(), losses
