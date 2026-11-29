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
        self.pressure_vertices = len(space.mesh.nodes)
        self.midpoints = np.empty((len(space.points)-self.pressure_vertices,2),dtype=int)
        self.midpoints[space.cells[:,3:].ravel()-self.pressure_vertices] = (
            space.mesh.triangles[:, [[0,1],[1,2],[2,0]]].reshape(-1,2))
        index = np.arange(len(lengths))
        self.incidence = coo_matrix(
            (np.tile([1., -1.], (len(lengths), 1)).T.ravel(),
             (np.r_[self.left, self.right], np.tile(index, 2))),
            shape=(len(space.points), len(lengths))).tocsr()

    def basis(self, state, speed, *, pressure=None):
        values = np.asarray(state, dtype=np.float64)/speed
        if values.shape != (self.incidence.shape[0], 2) or not np.isfinite(values).all():
            raise ValueError("momentum graph requires finite native P2 velocity")
        left, right = values[self.left], values[self.right]
        jump = right-left
        normal_speed = abs(np.einsum("ij,ij->i", .5*(left+right), self.unit))
        normal_jump = np.einsum("ij,ij->i", jump, self.unit)
        third = (normal_speed*normal_jump)[:, None]*self.unit
        if pressure is not None:
            p = np.asarray(pressure,dtype=np.float64)/speed**2
            if p.shape != (self.pressure_vertices,) or not np.isfinite(p).all():
                raise ValueError("pressure sensor requires finite native P1 pressure")
            p2_samples = np.r_[p, p[self.midpoints].mean(axis=1)]
            third = abs(p2_samples[self.right]-p2_samples[self.left])[:,None]*jump
        fluxes = (jump, normal_speed[:, None]*jump, third)
        loads = np.stack([self.incidence @ (self.relative_length[:, None]*flux) for flux in fluxes])
        norms = np.linalg.norm(loads, axis=(1, 2))
        return loads / np.maximum(norms, 1e-12)[:, None, None]


class BoundedMomentumFlux:
    """Add a capped advective dual load on the solver's own extrapolated history."""

    def __init__(self, graph, weights, speed, fraction, *, pressure_sensitive=False):
        self.graph, self.weights = graph, np.asarray(weights, dtype=np.float64)
        self.speed, self.fraction = speed, fraction
        if (self.weights.shape != (3,) or not np.isfinite(self.weights).all()
                or not np.isfinite([speed, fraction]).all() or not 0 < fraction <= 1 or speed <= 0):
            raise ValueError("invalid bounded graph closure settings")
        self.pressure_sensitive = pressure_sensitive
        self.capped_steps = 0

    def __call__(self, solver):
        native = solver.previous.x.array.reshape(-1, 2)
        if solver.step_number:
            native = 2*native - solver.older.x.array.reshape(-1, 2)
        state = native[solver.velocity_to_canonical]
        budget = np.linalg.norm(solver.advection_rhs.array)
        if not np.isfinite(budget):
            raise FloatingPointError("nonfinite coarse advective load")
        pressure = (solver.pressure.x.array[solver.pressure_to_canonical]
                    if self.pressure_sensitive and solver.step_number else None)
        basis = self.graph.basis(state, self.speed, pressure=pressure)
        load = budget*np.einsum("k,kij->ij", self.weights, basis)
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
