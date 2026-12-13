"""Polynomial stationary Stokes controls. These are separate boundary value problems."""

from dataclasses import dataclass

import numpy as np

from .geometry import check, cross


@dataclass(frozen=True)
class Control:
    degree: int
    viscosity: float = 0.2

    def __post_init__(self):
        check(
            self.degree in (0, 1, 2) and 0 < self.viscosity < np.inf,
            "unsupported Stokes control",
        )

    def velocity(self, xy, time=None):
        x, y = xy.T
        if self.degree == 0:
            return np.column_stack([1 + 0 * x, 0.5 + 0 * y])
        if self.degree == 1:
            return np.column_stack([1 + x + 2 * y, 0.5 + 3 * x - y])
        return np.column_stack([1 + x * x + 2 * y * y, 0.5 - 2 * x * y + x * x])

    def gradient(self, xy):
        x, y = xy.T
        if self.degree == 0:
            return np.zeros((len(x), 2, 2))
        if self.degree == 1:
            return np.tile([[1.0, 2.0], [3.0, -1.0]], (len(x), 1, 1))
        return np.stack([2 * x, 4 * y, 2 * x - 2 * y, -2 * x], axis=1).reshape(-1, 2, 2)

    @property
    def lap(self):
        return np.array([6.0, 2.0]) if self.degree == 2 else np.zeros(2)

    @property
    def grad_p(self):
        return np.array([2.0, -3.0]) if self.degree else np.zeros(2)

    def pressure(self, xy):
        return 1 + xy @ self.grad_p

    def forcing(self, xy):
        return np.broadcast_to(self.grad_p - self.viscosity * self.lap, xy.shape)

    def traction(self, xy, n):
        return (
            self.viscosity * np.einsum("ijk,ik->ij", self.gradient(xy), n)
            - self.pressure(xy)[:, None] * n
        )

    def loads(self, outline, origin):
        """Divergence theorem on the solid. Unit density and unit normalization."""
        p = np.asarray(outline)
        q = p - p[0]
        r = np.roll(q, -1, axis=0)
        weight = cross(q, r)
        area = weight.sum() / 2
        center = p[0] + weight @ (q + r) / (6 * area)
        grad = self.gradient(center[None])[0]
        pressure = -area * self.grad_p
        viscous = self.viscosity * area * self.lap
        moment = cross(center - origin, pressure + viscous) + self.viscosity * area * (
            grad[1, 0] - grad[0, 1]
        )
        return pressure, viscous, float(moment)
