"""Three trainable conservative edge fluxes on a native P2 space."""
import numpy as np
from scipy.sparse import coo_matrix


class MomentumFluxGraph:
    """An oriented incidence scatter makes the action on constants vanish."""

    def __init__(self, space):
        first, second = np.triu_indices(space.cells.shape[1], k=1)
        pairs = np.stack((space.cells[:, first], space.cells[:, second]), axis=-1).reshape(-1, 2)
        self.left, self.right = np.unique(np.sort(pairs, axis=1), axis=0).T
        offsets = space.points[self.right]-space.points[self.left]
        lengths = np.linalg.norm(offsets, axis=1)
        if np.any(lengths <= 0) or not np.isfinite(lengths).all():
            raise ValueError("momentum graph requires finite nonzero edge lengths")
        self.unit = offsets/lengths[:, None]
        self.relative_length = lengths/np.median(lengths)
        index = np.arange(len(lengths))
        self.incidence = coo_matrix(
            (np.tile([1., -1.], (len(lengths), 1)).T.ravel(),
             (np.r_[self.left, self.right], np.tile(index, 2))),
            shape=(len(space.points), len(lengths))).tocsr()

    def basis(self, state, speed):
        values = np.asarray(state, dtype=np.float64)/speed
        if values.shape != (self.incidence.shape[0], 2) or not np.isfinite(values).all():
            raise ValueError("momentum graph requires finite native P2 velocity")
        left, right = values[self.left], values[self.right]
        jump = right-left
        normal_speed = abs(np.einsum("ij,ij->i", .5*(left+right), self.unit))
        normal_jump = np.einsum("ij,ij->i", jump, self.unit)
        fluxes = (jump, normal_speed[:, None]*jump,
                  (normal_speed*normal_jump)[:, None]*self.unit)
        loads = np.stack([self.incidence @ (self.relative_length[:, None]*flux) for flux in fluxes])
        norms = np.linalg.norm(loads, axis=(1, 2))
        return loads / np.maximum(norms, 1e-12)[:, None, None]


class BoundedMomentumFlux:
    """Add a capped advective dual load on the solver's own extrapolated history."""

    def __init__(self, graph, weights, speed, fraction):
        self.graph, self.weights = graph, np.asarray(weights, dtype=np.float64)
        self.speed, self.fraction = speed, fraction
        if (self.weights.shape != (3,) or not np.isfinite(self.weights).all()
                or not np.isfinite([speed, fraction]).all() or not 0 < fraction <= 1 or speed <= 0):
            raise ValueError("invalid bounded graph closure settings")
        self.capped_steps = 0

    def __call__(self, solver):
        native = solver.previous.x.array.reshape(-1, 2)
        if solver.step_number:
            native = 2*native - solver.older.x.array.reshape(-1, 2)
        state = native[solver.velocity_to_canonical]
        budget = np.linalg.norm(solver.advection_rhs.array)
        if not np.isfinite(budget):
            raise FloatingPointError("nonfinite coarse advective load")
        load = budget*np.einsum("k,kij->ij", self.weights, self.graph.basis(state, self.speed))
        norm = np.linalg.norm(load)
        if not np.isfinite(norm):
            raise FloatingPointError("nonfinite closure load")
        limit = self.fraction*budget
        if norm > limit:
            self.capped_steps += 1
            load *= limit/norm
        if np.linalg.norm(load.sum(axis=0)) > 1e-12*max(1., norm):
            raise RuntimeError("closure load violated the constant-test conservation check")
        return load
