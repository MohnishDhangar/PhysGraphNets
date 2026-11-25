"""Physical inputs and a manufactured 2D Boussinesq problem."""
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from physgraph.physics.base import AnalyticalReference
from physgraph.physics.navier_stokes import NavierStokesCase
from physgraph.physics.thermal import ThermalProblem


@dataclass(frozen=True)
class BoussinesqProblem:
    """Vertical buoyancy acceleration is buoyancy * (T - reference_temperature).

    Pressure is kinematic. Velocity data prescribe all exterior facets.
    """
    thermal: ThermalProblem
    forcing: Callable
    boundary_velocity: Callable
    initial_velocity: Callable
    viscosity: float
    buoyancy: float
    reference_temperature: float

    def __post_init__(self):
        if not isinstance(self.thermal, ThermalProblem):
            raise ValueError('thermal must be a ThermalProblem')
        for name in ('forcing', 'boundary_velocity', 'initial_velocity'):
            if not callable(getattr(self, name)):
                raise ValueError(f'{name} must be callable')
        for name in ('viscosity', 'buoyancy', 'reference_temperature'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
                    or not np.isrealobj(value) or not np.isfinite(value)):
                raise ValueError(f'{name} must be a finite real number')
        if self.viscosity <= 0 or self.buoyancy < 0:
            raise ValueError('viscosity must be positive and buoyancy nonnegative')


@dataclass(frozen=True)
class ManufacturedBoussinesq:
    buoyancy: float = .6
    reference_temperature: float = 2.
    conductivity: float = .15
    heat_capacity: float = 1.5
    flow: NavierStokesCase = field(default_factory=lambda: NavierStokesCase('translated_vortex'), init=False)

    def temperature(self, points, time):
        x, y = points.T
        return self.reference_temperature+np.exp(time)*(x+.25*np.sin(np.pi*x)*np.sin(np.pi*y))

    def temperature_gradient(self, points, time):
        x, y = points.T
        factor = .25*np.pi
        return np.exp(time)*np.column_stack((
            1+factor*np.cos(np.pi*x)*np.sin(np.pi*y),
            factor*np.sin(np.pi*x)*np.cos(np.pi*y)))

    def source(self, points, time):
        x, y = points.T
        rate = self.temperature(points, time)-self.reference_temperature
        advection = np.sum(self.flow.velocity(points, time)*self.temperature_gradient(points, time), axis=1)
        laplacian = -.5*np.pi**2*np.exp(time)*np.sin(np.pi*x)*np.sin(np.pi*y)
        return self.heat_capacity*(rate+advection)-self.conductivity*laplacian

    def outward_flux(self, points, normals, time):
        return -self.conductivity*np.sum(normals*self.temperature_gradient(points, time), axis=1)

    def forcing(self, points, time):
        force = self.flow.forcing(points, time)
        force[:, 1] -= self.buoyancy*(self.temperature(points, time)-self.reference_temperature)
        return force

    def exact_thermal(self, time):
        return AnalyticalReference(partial(self.temperature, time=time),
                                   partial(self.temperature_gradient, time=time))

    def problem(self):
        thermal = ThermalProblem(
            self.conductivity, self.heat_capacity, partial(self.temperature, time=0.), self.source,
            dict.fromkeys(('left', 'right'), self.temperature),
            dict.fromkeys(('bottom', 'top'), self.outward_flux))
        return BoussinesqProblem(thermal, self.forcing, self.flow.velocity,
            partial(self.flow.velocity, time=0.), self.flow.viscosity, self.buoyancy,
            self.reference_temperature)
