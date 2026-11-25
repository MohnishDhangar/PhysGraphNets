"""Reusable mass-orthogonal projection for no-slip P2 velocities."""
import numpy as np
from scipy.sparse.linalg import splu


class NoSlipVelocityProjection:
    """Keep the free velocity closest in the FEM mass norm at zero weak divergence."""
    def __init__(self, operators):
        self.ops = operators
        n = operators.nv
        free = np.flatnonzero(~operators.space.boundary)
        self.indices = np.r_[free, free+n, np.arange(2*n, 2*n+operators.np+1)]
        saddle = operators.saddle(operators.mass, mean_gauge=True)
        self.factor = splu(saddle[self.indices][:, self.indices].tocsc())

    def project(self, field):
        n = self.ops.nv
        u = np.asarray(field, dtype=float)
        if u.shape != (n, 2) or not np.isfinite(u).all():
            raise ValueError('velocity projection requires finite native P2 coefficients')
        rhs = np.r_[self.ops.mass@u.T.ravel(), np.zeros(self.ops.np+1)]
        state = np.zeros(len(rhs))
        state[self.indices] = self.factor.solve(rhs[self.indices])
        velocity = state[:2*n]
        if not np.isfinite(state).all() or np.linalg.norm(self.ops.divergence@velocity) > 1e-10:
            raise RuntimeError('no-slip velocity projection did not satisfy weak divergence')
        return velocity.reshape(2, n).T
