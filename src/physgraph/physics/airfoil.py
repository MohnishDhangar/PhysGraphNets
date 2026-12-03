"""Manufactured elliptic references on tagged airfoil exterior domains."""
from dataclasses import replace

import numpy as np

from physgraph.physics.cylinder import cylinder_case, CASES
from physgraph.physics.diffusion import ManufacturedEllipticCase

BOUNDARY_MODES = ("dirichlet", "airfoil_neumann", "farfield_neumann")


def airfoil_case(case: str = "quadratic", boundary_mode: str = "dirichlet",
                 diffusivity: float = 1.) -> ManufacturedEllipticCase:
    """Reuse geometry-independent polynomial fields with airfoil boundary tags.

    -k Delta u + u=f; q=k grad(u).n uses actual outward facet normals.
    No aerodynamic boundary conditions or flow equations are implied.
    """
    if boundary_mode not in BOUNDARY_MODES:
        raise ValueError(f"boundary_mode must be one of {BOUNDARY_MODES}")
    # Polynomial PDE/reference data are identical on both geometry families.
    base = cylinder_case(case, "dirichlet" if boundary_mode == "dirichlet"
                         else "cylinder_neumann", diffusivity)
    surface = ("airfoil_upper", "airfoil_lower")
    tags = {"dirichlet": surface+("farfield",), "airfoil_neumann": ("farfield",),
            "farfield_neumann": surface}[boundary_mode]
    boundary = replace(base.problem.boundary, dirichlet_tags=tags)
    problem = replace(base.problem, name=f"airfoil_{case}_{boundary_mode}", boundary=boundary)
    return ManufacturedEllipticCase(problem, base.reference)


class RampedAirfoilFlow:
    """Laminar constant-direction far field with smooth startup and natural outlet."""

    def __init__(self, viscosity, freestream, ramp_time):
        if min(viscosity, freestream, ramp_time) <= 0.:
            raise ValueError('airfoil flow scales must be positive')
        self.viscosity = viscosity
        self.freestream = freestream
        self.ramp_time = ramp_time
        self.boundary_velocity = dict(upstream=self.inflow, airfoil_upper=self.no_slip,
                                      airfoil_lower=self.no_slip)

    @staticmethod
    def no_slip(points, time):
        return np.zeros_like(points, dtype=float)

    def inflow(self, points, time):
        phase = np.clip(time/self.ramp_time, 0., 1.)
        result = self.no_slip(points, time)
        result[:,0] = self.freestream*phase**2*(3.-2.*phase)
        return result
