"""Manufactured scalar diffusion–reaction on existing tagged planar domains."""
from dataclasses import replace

import numpy as np

from physgraph.physics.base import AnalyticalReference, EllipticProblem
from physgraph.physics.diffusion import ManufacturedEllipticCase


def heterogeneous_case(template, *, offset, slopes, quadratic, wave, frequency, diffusion, reaction):
    """Manufacture f and conormal data for k = k0 + kx*x² + ky*y²."""
    coefficients = np.asarray([offset, *slopes, *quadratic, wave, *frequency, *diffusion, reaction])
    if not np.isfinite(coefficients).all() or diffusion[0] <= 0 or min(*diffusion[1:], reaction) < 0:
        raise ValueError('require finite parameters, positive diffusion and nonnegative reaction')
    k0, kx, ky = diffusion
    ax, ay = frequency

    def k(points):
        x, y = points.T
        return k0 + kx*x*x + ky*y*y

    def exact(points):
        x, y = points.T
        return offset + slopes[0]*x + slopes[1]*y + quadratic[0]*x*x + quadratic[1]*y*y + wave*np.sin(ax*x)*np.cos(ay*y)

    def gradient(points):
        x, y = points.T
        return np.column_stack((
            slopes[0] + 2*quadratic[0]*x + wave*ax*np.cos(ax*x)*np.cos(ay*y),
            slopes[1] + 2*quadratic[1]*y - wave*ay*np.sin(ax*x)*np.sin(ay*y),
        ))

    def forcing(points):
        x, y = points.T
        laplacian = 2*sum(quadratic) - wave*(ax*ax+ay*ay)*np.sin(ax*x)*np.cos(ay*y)
        conductivity_gradient = np.column_stack((2*kx*x, 2*ky*y))
        return -k(points)*laplacian - (conductivity_gradient*gradient(points)).sum(axis=1) + reaction*exact(points)

    def conormal(points, normals):
        return k(points)*(gradient(points)*normals).sum(axis=1)

    prior = template.problem.boundary
    boundary = replace(prior, dirichlet=exact, neumann=None if prior.neumann is None else conormal)
    problem = EllipticProblem('heterogeneous_'+template.problem.name, k, lambda p: np.full(len(p), reaction),
                              forcing, boundary)
    return ManufacturedEllipticCase(problem, AnalyticalReference(exact, gradient))
