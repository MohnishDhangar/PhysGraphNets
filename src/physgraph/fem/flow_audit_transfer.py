"""Prepare diagnostic best-in-span and trace-respecting coarse representations."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


class TransferCeiling:
    """Best fine-grid mass residual over coarse coefficients with fixed traces."""

    def __init__(self, pu, pp, fine_mass_u, fine_mass_p, coarse_fixed, fine_fixed):
        self.pu, self.pp = pu, pp
        self.fine_mass_u, self.fine_mass_p = fine_mass_u, fine_mass_p
        self.coarse_free = np.setdiff1d(np.arange(pu.shape[1]), coarse_fixed)
        self.fine_fixed = fine_fixed
        mask = np.ones(pu.shape[0])
        mask[fine_fixed] = 0.
        self.effective = diags(mask) @ pu[:, self.coarse_free]
        self.u_system = splu((self.effective.T @ fine_mass_u @ self.effective).tocsc())
        self.p_system = splu((pp.T @ fine_mass_p @ pp).tocsc())

    def velocity(self, target, coarse_trace):
        native = coarse_trace.copy()
        native[self.coarse_free] = 0.
        lifted = self.pu @ native
        lifted[self.fine_fixed] = target[self.fine_fixed]
        native[self.coarse_free] = self.u_system.solve(self.effective.T @ (self.fine_mass_u @ (target-lifted)))
        return native

    def pressure(self, target, *, probe=None):
        native = self.p_system.solve(self.pp.T @ (self.fine_mass_p @ target))
        if probe is not None:
            row = self.pp.T @ probe
            response = self.p_system.solve(row)
            denominator = float(row @ response)
            if denominator <= 0:
                raise ValueError("coarse pressure space cannot represent the requested probe difference")
            native += response*(float(probe @ target)-float(row @ native))/denominator
        return native
