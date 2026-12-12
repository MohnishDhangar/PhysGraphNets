"""Trace-preserving, divergence-constrained projection with a wall metric."""
import numpy as np
from scipy.sparse import block_diag, csr_matrix

from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection


def weighted_wall_derivative(diag):
    """Map one P2 component to sqrt(ds)*normal derivative at body points."""
    shape = diag.grad_n.shape
    columns = np.broadcast_to(diag.cells[:, None, :], shape).ravel()
    values = (np.sqrt(diag.w)[..., None]*diag.grad_n).ravel()
    rows = np.repeat(np.arange(diag.w.size), shape[-1])
    return csr_matrix((values, (rows, columns)), shape=(diag.w.size, diag.ops.nv))


def correction_projector(diag, wall_weight):
    if not np.isfinite(wall_weight) or wall_weight < 0:
        raise ValueError('wall weight must be finite and nonnegative')
    metric = None
    if wall_weight:
        gradient = weighted_wall_derivative(diag)
        penalty = gradient.T @ gradient
        metric = diag.ops.mass + wall_weight*block_diag((penalty, penalty), format='csr')
    return PrescribedTraceVelocityProjection(diag.ops, diag.fixed, metric=metric)
