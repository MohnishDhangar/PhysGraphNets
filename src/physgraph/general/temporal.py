"""From-rest, time-linear manufactured Navier–Stokes data for residual insertion only."""

import numpy as np

from .manufactured import Control

BASE = Control(2)


def velocity(points, time):
    return time * BASE.velocity(points)


def pressure(points, time):
    return time * BASE.pressure(points)


def traction(points, normal, time):
    return time * BASE.traction(points, normal)


def forcing(points, time):
    """u_t + (grad u) u - nu Laplacian(u) + grad p, where (u,p) = t (v,q)."""
    v = BASE.velocity(points)
    transport = np.einsum("nij,nj->ni", BASE.gradient(points), v)
    return v + time * BASE.forcing(points) + time**2 * transport
