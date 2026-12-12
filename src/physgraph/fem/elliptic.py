"""CPU reference solver; no analytical solution is required by this API."""
from dataclasses import dataclass, replace
import warnings

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, SuperLU, splu, spsolve

from physgraph.core.types import Mesh2D
from physgraph.fem.assembly import EllipticAssembly, assemble
from physgraph.fem.loads import P1VolumeLoad, prepare_volume_load
from physgraph.fem.operators import ReducedSystem, reduce_system
from physgraph.physics.base import EllipticProblem, ScalarFunction


@dataclass(frozen=True)
class EllipticSolution:
    values: np.ndarray
    assembly: EllipticAssembly
    reduced: ReducedSystem
    absolute_residual: float
    relative_residual: float


def solve(mesh: Mesh2D, problem: EllipticProblem,
          quadrature_order: int = 4) -> EllipticSolution:
    assembly = assemble(mesh, problem, quadrature_order)
    reduced = reduce_system(mesh, problem, assembly)
    free,values = solve_reduced(reduced)
    absolute = float(np.linalg.norm(reduced.residual(free)))
    relative = absolute / max(float(np.linalg.norm(reduced.rhs)), 1e-12)
    return EllipticSolution(values, assembly, reduced, absolute, relative)


def solve_reduced(reduced: ReducedSystem) -> tuple[np.ndarray,np.ndarray]:
    """Execute the standard CPU sparse solve and restore prescribed entries."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        free = spsolve(reduced.matrix,reduced.rhs) if len(reduced.interior) else np.empty(0)
    return free,reduced.lift(free)


@dataclass(frozen=True)
class PreparedEllipticForcing:
    """Retain the operator and boundary data while volume forcing changes."""
    reduced: ReducedSystem
    quadrature: P1VolumeLoad
    factor: SuperLU | None

    def predict(self, forcing: ScalarFunction) -> np.ndarray:
        load = self.quadrature.nodal_load(forcing)
        rhs = self.reduced.rhs+load[self.reduced.interior]
        free = self.factor.solve(rhs) if self.factor is not None else np.empty(0)
        return self.reduced.lift(free)


def prepare_elliptic_forcing(mesh: Mesh2D, problem: EllipticProblem,
                            quadrature_order: int = 4) -> PreparedEllipticForcing:
    """Cache SciPy's sparse factorization for fixed geometry and boundary data."""
    static = replace(problem,forcing=lambda points:np.zeros(len(points)))
    reduced = reduce_system(mesh,static,assemble(mesh,static,quadrature_order))
    factor = splu(reduced.matrix.tocsc()) if len(reduced.interior) else None
    return PreparedEllipticForcing(reduced,prepare_volume_load(mesh,quadrature_order),factor)
