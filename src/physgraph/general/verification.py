"""Exercise the native weak operators, facet evaluator and independent Stokes solve."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.stokes import solve_stokes, taylor_hood_space
from physgraph.teacher.diagnostics import Diagnostics
from physgraph.teacher.traction_audit import polynomials

from .geometry import check
from .manufactured import Control
from .numbering import native_order


def permute(mesh, seed=42):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(mesh.nodes))
    inverse = np.argsort(order)
    facets = rng.permutation(len(mesh.boundary_edges))
    shuffled = replace(
        mesh,
        nodes=mesh.nodes[order],
        boundary=mesh.boundary[order],
        triangles=np.roll(inverse[rng.permutation(mesh.triangles)], 1, axis=1),
        boundary_edges=inverse[mesh.boundary_edges[facets]],
        boundary_edge_tags=mesh.boundary_edge_tags[facets],
    )
    space = taylor_hood_space(shuffled)
    order = rng.permutation(len(space.points))
    return replace(
        space,
        points=space.points[order],
        boundary=space.boundary[order],
        cells=np.argsort(order)[space.cells],
    )


def _max(x):
    return float(np.max(np.abs(x)))


def verify(source, case):
    signed_areas(source.mesh)
    space, order = native_order(source)
    ctrl = Control(0)
    tags = set(space.mesh.boundary_edge_tags)
    bc = {key: ctrl.velocity for key in tags}
    origin = np.array(case.spec["center"])
    problem = SimpleNamespace(
        viscosity=ctrl.viscosity,
        density=1.0,
        force_scale=1.0,
        scales=(1.0, 1.0),
        boundary_velocity=bc,
        spec=dict(loads=dict(origin=origin, drag=[1, 0], lift=[0, 1])),
    )
    diag = Diagnostics(space, problem)
    ops = diag.ops
    sites = ops.points.reshape(-1, 2)
    exact = polynomials(sites).reshape(*ops.points.shape[:2], 6)
    recovered = ops.basis @ polynomials(space.points)[space.cells]
    # A nonsymmetric interior stencil exercises each P1 basis independently.
    bary = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    tri = space.mesh.nodes[space.mesh.triangles]
    p1 = bary @ polynomials(space.mesh.nodes)[space.mesh.triangles, :3]
    errors = dict(
        p2=_max(recovered - exact),
        p1=_max(p1 - polynomials((bary @ tri).reshape(-1, 2))[:, :3].reshape(p1.shape)),
    )
    free = np.flatnonzero(~np.tile(space.boundary, 2))
    for degree in range(3):
        control = Control(degree)
        bc.update({key: control.velocity for key in tags})
        u = control.velocity(source.points)[order]
        p = control.pressure(space.mesh.nodes)
        residual = (
            ops.viscous @ u.T.ravel()
            + ops.divergence.T @ p
            - ops.volume_load(control.forcing)
        )
        errors[f"free_momentum_{degree}"] = _max(residual[free])
        components = diag.load_components(u, p)
        for arm in (origin, origin + np.array([0.11, -0.07])):
            diag.arm = diag.wall_xy - arm
            d = diag.evaluate(u, p, 0.0)
            fp, fv, m = control.loads(case.geometry["outline"], arm)
            for name, exact_force in [("pressure", fp), ("viscous", fv)]:
                force = [components[name + "_" + axis] for axis in ("drag", "lift")]
                errors[f"{name}_force_{degree}"] = _max(force - exact_force)
            for name, value in [
                ("moment", abs(d["moment"] - m)),
                ("flux", abs(d["signed_net_flux"])),
                ("weak", d["weak_divergence"]),
                ("trace", d["trace"]),
            ]:
                key = f"{name}_{degree}"
                errors[key] = max(errors.get(key, 0.0), float(value))
    check(
        np.isfinite(list(errors.values())).all() and max(errors.values()) <= 1.0e-10,
        "manufactured reconstruction, loads or weak residual failed " + str(errors),
    )
    return errors


def stokes_control(mesh):
    control = Control(2)
    solved = solve_stokes(
        mesh,
        control.forcing,
        control.velocity,
        viscosity=control.viscosity,
        dirichlet_tags=("wall", "inlet", "obstacle"),
        tractions={"right": control.traction},
        quadrature_order=4,
    )
    errors = dict(
        velocity=_max(solved.velocity - control.velocity(solved.space.points)),
        pressure=_max(solved.pressure - control.pressure(mesh.nodes)),
        trace=solved.diagnostics["max_boundary_error"],
        flux=abs(solved.diagnostics["boundary_flux"]),
        weak=solved.diagnostics["weak_divergence_residual"],
        residual=solved.diagnostics["relative_residual"],
    )
    check(
        np.isfinite(list(errors.values())).all() and max(errors.values()) <= 1.0e-8,
        "manufactured mixed solve failed " + str(errors),
    )
    return errors
