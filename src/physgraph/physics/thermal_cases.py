"""Manufactured thermal tests and the one-way laminar channel experiment."""
from dataclasses import replace
from functools import partial

import numpy as np

from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.base import AnalyticalReference
from physgraph.physics.thermal import ThermalProblem


SIDES = ('left', 'right', 'bottom', 'top')
CONDUCTIVITY = .15
CAPACITY = 1.5
CHANNEL_LENGTH = 2.
CHANNEL_VISCOSITY = .1


def _zero(points, *args):
    return np.zeros(len(points))


def exact_temperature(case, points, time):
    x, y = points.T
    if case == 'temporal':
        return np.full(len(points), 1+np.exp(time))
    if case == 'mixed':
        return 2+x+2*y+time
    return 2+x+.2*time+np.exp(-.2*np.pi**2*time)*np.sin(np.pi*x)*np.sin(np.pi*y)


def exact_gradient(case, points, time):
    x, y = points.T
    if case == 'temporal':
        return np.zeros_like(points)
    if case == 'mixed':
        return np.tile((1., 2.), (len(points), 1))
    factor = np.pi*np.exp(-.2*np.pi**2*time)
    return np.column_stack((1+factor*np.cos(np.pi*x)*np.sin(np.pi*y),
                            factor*np.sin(np.pi*x)*np.cos(np.pi*y)))


def manufactured_velocity(points, time):
    return np.tile((.6, 0.), (len(points), 1))


def manufactured_thermal(case):
    if case not in ('diffusion', 'mixed', 'advection', 'temporal'):
        raise ValueError(f'unknown thermal manufactured case {case}')
    exact = partial(exact_temperature, case)
    velocity = manufactured_velocity if case == 'advection' else None

    def source(points, time):
        if case == 'temporal':
            return np.full(len(points), CAPACITY*np.exp(time))
        if case == 'mixed':
            return np.full(len(points), CAPACITY)
        advection = 0 if velocity is None else .6*exact_gradient(case, points, time)[:, 0]
        return CAPACITY*(np.full(len(points), .2)+advection)

    def flux(points, normals, time):
        return -CONDUCTIVITY*np.sum(normals*exact_gradient(case, points, time), axis=1)

    tags = ('left',) if case == 'mixed' else () if case == 'temporal' else SIDES
    physical = ThermalProblem(CONDUCTIVITY, CAPACITY, partial(exact, time=0.), source,
                              dict.fromkeys(tags, exact),
                              {tag: flux for tag in ('right', 'bottom', 'top')} if case == 'mixed' else {})
    return physical, velocity


def thermal_reference(case, time):
    return AnalyticalReference(partial(exact_temperature, case, time=time),
                               partial(exact_gradient, case, time=time))


def heated_channel_mesh(n):
    mesh = tagged_unit_square_mesh(2*n, n)
    return replace(mesh, nodes=mesh.nodes*np.array([CHANNEL_LENGTH, 1.]))


def channel_thermal():
    def inlet(points, time):
        return np.full(len(points), 300.)

    def wall(points, time):
        return 300.+10.*points[:, 0]/CHANNEL_LENGTH*time/(.1+time)

    return ThermalProblem(CONDUCTIVITY, CAPACITY, partial(inlet, time=0.), _zero,
                          {'left': inlet, 'bottom': wall, 'top': wall}, {})


def channel_velocity(points, time):
    y = points[:, 1]
    return np.column_stack((4*.8*(1+.25*np.sin(time))*y*(1-y), np.zeros(len(y))))


def channel_force(points, time):
    y = points[:, 1]
    return np.column_stack((.8*np.cos(time)*y*(1-y), np.zeros(len(y))))


def channel_outlet_traction(points, normals, time):
    # The pressure datum is zero at x=L. Laplacian conormal has no x shear.
    return np.zeros_like(points)
