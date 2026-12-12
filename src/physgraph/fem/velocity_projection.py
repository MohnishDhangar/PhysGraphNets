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


class PrescribedTraceVelocityProjection:
    """Minimum-metric P2 correction on an open boundary with a fixed trace."""

    def __init__(self, operators, prescribed, *, metric=None):
        self.ops = operators
        n = operators.nv
        free = np.setdiff1d(np.arange(n), prescribed)
        if not np.any(operators.space.boundary[free]):
            raise ValueError('prescribed-trace projection requires an open boundary')
        self.free = np.r_[free, free+n]
        indices = np.r_[self.free, np.arange(2*n,2*n+operators.np)]
        metric = operators.mass if metric is None else metric
        saddle = operators.saddle(metric, mean_gauge=False)
        self.factor = splu(saddle[indices][:,indices].tocsc())

    def project(self, field):
        n = self.ops.nv
        u = np.asarray(field, dtype=np.float64)
        if u.shape != (n,2) or not np.isfinite(u).all():
            raise ValueError('prescribed-trace projection requires finite P2 coefficients')
        velocity = u.T.ravel().copy()
        rhs = np.r_[np.zeros(len(self.free)), -self.ops.divergence@velocity]
        correction = self.factor.solve(rhs)
        velocity[self.free] += correction[:len(self.free)]
        if not np.isfinite(correction).all() or np.linalg.norm(self.ops.divergence@velocity) > 1e-10:
            raise RuntimeError('velocity projection failed the weak divergence check')
        return velocity.reshape(2,n).T


class DiagonalMassVelocityProjection:
    """Trace-preserving projection using the positive P2 mass diagonal as metric."""

    def __init__(self, operators, prescribed):
        self.ops = operators
        n = operators.nv
        free = np.setdiff1d(np.arange(n), prescribed)
        if not np.any(operators.space.boundary[free]):
            raise ValueError("diagonal-mass projection requires an open boundary")
        self.free = np.r_[free, free+n]
        diagonal = operators.mass.diagonal()[self.free]
        if not np.all(np.isfinite(diagonal) & (diagonal > 0.)):
            raise ValueError("velocity mass diagonal must be positive")
        free_divergence = operators.divergence[:, self.free]
        self.gradient = free_divergence.T.multiply((1./diagonal)[:,None]).tocsr()
        self.factor = splu((free_divergence @ self.gradient).tocsc())

    def project(self, field):
        n = self.ops.nv
        u = np.asarray(field, dtype=np.float64)
        if u.shape != (n,2) or not np.isfinite(u).all():
            raise ValueError("projection requires finite native P2 coefficients")
        velocity = u.T.ravel().copy()
        divergence = self.ops.divergence @ velocity
        velocity[self.free] -= self.gradient @ self.factor.solve(divergence)
        if not np.isfinite(velocity).all() or np.linalg.norm(self.ops.divergence @ velocity) > 1e-10:
            raise RuntimeError("diagonal-mass projection failed the weak divergence check")
        return velocity.reshape(2,n).T
