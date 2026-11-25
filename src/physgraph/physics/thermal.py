"""Material and physical data for the transient heat equation."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class ThermalProblem:
    """Temperatures in K, outward conductive flux in W/m² and sources in W/m³.

    Dirichlet callbacks take (points, time). Flux callbacks take
    (points, outward_normals, time). Unassigned exterior tags are insulated.
    """
    conductivity: float
    heat_capacity: float
    initial: Callable
    source: Callable
    dirichlet: Mapping[str, Callable]
    outward_flux: Mapping[str, Callable]

    def __post_init__(self):
        for name in ('conductivity', 'heat_capacity'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                raise ValueError(f'{name} must be positive and finite')
            if not np.isrealobj(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not callable(self.initial) or not callable(self.source):
            raise ValueError('initial temperature and source must be callable')
        for name in ('dirichlet', 'outward_flux'):
            conditions = getattr(self, name)
            if not isinstance(conditions, Mapping) or not all(
                isinstance(tag, str) and tag.strip() and callable(callback)
                for tag, callback in conditions.items()
            ):
                raise ValueError(f'{name} must map tags to callbacks')
            object.__setattr__(self, name, MappingProxyType(dict(conditions)))
        if self.dirichlet.keys() & self.outward_flux.keys():
            raise ValueError('a boundary tag cannot prescribe both temperature and flux')


def sample_thermal(callback, points, *args, name, components=None):
    values = np.asarray(callback(points, *args))
    expected = (len(points),) if components is None else (len(points), components)
    if values.shape != expected or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
        raise ValueError(f'{name} must return finite real values with shape {expected}')
    return values.astype(float, copy=False)
