"""Differentially heated unit cavity in thermal-diffusion units."""
from dataclasses import dataclass

import numpy as np

from physgraph.physics.boussinesq import BoussinesqProblem
from physgraph.physics.thermal import ThermalProblem


def conduction_temperature(points, time=0.):
    return 1.-points[:, 0]


def _zero_velocity(points, *args):
    return np.zeros_like(points)


def _zero_heat(points, time):
    return np.zeros(len(points))


@dataclass(frozen=True)
class SideHeatedCavity:
    rayleigh: float = 1000.
    prandtl: float = .71

    def __post_init__(self):
        for name in ('rayleigh', 'prandtl'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
                    or not np.isrealobj(value) or not np.isfinite(value)):
                raise ValueError(f'{name} must be a finite real number')
        if self.rayleigh < 0 or self.prandtl <= 0 or not np.isfinite(self.buoyancy):
            raise ValueError('require nonnegative Ra, positive Pr, and finite Ra*Pr')

    @property
    def buoyancy(self):
        return self.rayleigh*self.prandtl

    def problem(self):
        # Unit nondimensional thermal diffusivity and unit temperature span.
        thermal = ThermalProblem(1., 1., conduction_temperature, _zero_heat,
                                  dict.fromkeys(('left', 'right'), conduction_temperature), {})
        return BoussinesqProblem(thermal, _zero_velocity, _zero_velocity, _zero_velocity,
                                self.prandtl, self.buoyancy, .5)
