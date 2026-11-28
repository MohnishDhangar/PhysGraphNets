"""Pressure-only residual heads for the paired cavity study."""
import torch
from torch import nn


class CavityPressureHead(nn.Module):
    def __init__(self, width, depth, center, scale):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        layers = [nn.Linear(len(center), width), nn.Tanh()]
        for _ in range(depth-1):
            layers.extend((nn.Linear(width, width), nn.Tanh()))
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))
        self.double()

    def forward(self, features, integrals):
        correction = self.layers((features-self.center)/self.scale)[:, 0]
        return correction-torch.dot(integrals, correction)/integrals.sum()
