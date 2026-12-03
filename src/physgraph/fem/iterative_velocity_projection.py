"""Iterative comparison of the existing fixed-trace consistent-mass projection."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres, splu


class IterativePrescribedTraceProjection:
    """Solve the original KKT operator with diagonal mass and a Schur preconditioner."""

    def __init__(self, operators, prescribed):
        self.ops = operators
        n = operators.nv
        free = np.setdiff1d(np.arange(n), prescribed)
        if not np.any(operators.space.boundary[free]):
            raise ValueError('projection requires the original open trace partition')
        self.free = np.r_[free, free+n]
        self.mass = operators.mass[self.free][:,self.free]
        self.div = operators.divergence[:,self.free]
        diagonal = self.mass.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError('mass diagonal must be positive')
        self.inv_diag = 1/diagonal
        schur = (self.div.multiply(self.inv_diag) @ self.div.T).tocsc()
        self.factor = splu(schur, permc_spec='MMD_AT_PLUS_A')
        self.iterations = 0
        self.true_residual = None

    def project(self, field):
        velocity = np.asarray(field, dtype=np.float64)
        if velocity.shape != (self.ops.nv,2) or not np.isfinite(velocity).all():
            raise ValueError('expected finite native P2 velocity')
        velocity = velocity.T.ravel().copy()
        count = len(self.free)
        rhs = np.r_[np.zeros(count), -self.ops.divergence@velocity]
        norm = np.linalg.norm(rhs)
        self.iterations = 0
        self.true_residual = 0.
        if norm == 0:
            return velocity.reshape(2,-1).T

        def operator(x):
            return np.r_[self.mass@x[:count]+self.div.T@x[count:], self.div@x[:count]]

        def precondition(x):
            return np.r_[self.inv_diag*x[:count], self.factor.solve(x[count:])]

        def iteration(_):
            self.iterations += 1

        shape = len(rhs),len(rhs)
        a = LinearOperator(shape,matvec=operator,dtype=np.float64)
        m = LinearOperator(shape,matvec=precondition,dtype=np.float64)
        correction, info = minres(a,rhs/norm,M=m,rtol=5e-13,maxiter=300,callback=iteration)
        self.true_residual = float(np.linalg.norm(a@correction-rhs/norm))
        velocity[self.free] += norm*correction[:count]
        if (info or not np.isfinite(velocity).all() or self.true_residual > 1e-8
                or np.linalg.norm(self.ops.divergence@velocity) > 1e-10):
            raise RuntimeError(f'iterative projection failed: {info=}, residual={self.true_residual}')
        return velocity.reshape(2,-1).T
