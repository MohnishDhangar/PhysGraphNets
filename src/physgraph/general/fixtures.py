"""Small, deterministic engineering fixtures. No flow simulations or sampled training inputs."""

from dataclasses import replace

import numpy as np

from .geometry import Geometry
from .meshing import Recipe
from .validation import sample_to_error


def geometries():
    def make(name, angle=0, **params):
        return Geometry(
            name,
            params,
            center=(0.2, 0.2),
            rotation_deg=angle,
            lineage="fixture/" + name,
            source="c0/fixtures-v1",
        )

    pair = make("ellipse", a=0.072, b=0.05)
    rectangle = make("rectangle", width=0.14, height=0.08)
    airfoil = make("naca", chord=0.20, thickness=0.12)
    slot = [
        [-0.06, -0.05],
        [0.06, -0.05],
        [0.06, 0.05],
        [0.02, 0.05],
        [0.02, -0.005],
        [-0.02, -0.005],
        [-0.02, 0.05],
        [-0.06, 0.05],
    ]
    irregular = [
        [-0.058, -0.01],
        [-0.03, -0.045],
        [0.055, -0.03],
        [0.045, 0.022],
        [0.027, 0.05],
        [-0.035, 0.038],
    ]
    return dict(
        circle=make("circle", radius=0.05),
        ellipse=pair,
        ellipse_rot=replace(pair, rotation_deg=28),
        square=make("square", side=0.1),
        rectangle=rectangle,
        rectangle_rot=replace(rectangle, rotation_deg=32),
        rounded=make("rounded_rectangle", width=0.13, height=0.09, radius=0.018),
        hexagon=make("regular_polygon", 12, sides=6, radius=0.058),
        concave=make("polygon", vertices=slot),
        harmonic=sample_to_error(
            make(
                "harmonic",
                radius=0.052,
                coefficients=[[0.04, -0.03], [0.1, 0.02], [0.08, -0.12]],
            ),
            0.00023,
        ),
        naca0012=sample_to_error(airfoil, 0.00025),
        polyline=make("polyline", vertices=irregular + [irregular[0]]),
    )


def layouts(g, name):
    # Compare algorithm/smoothing (B), a wall/interior sizing change (C), and
    # analytical re-sampling (D) against the common baseline (A).
    yield "A", g, Recipe()
    yield "B", g, Recipe(algorithm=5, smooth=4)
    if name in ("ellipse", "concave", "rectangle_rot", "naca0012"):
        yield (
            "C",
            g,
            Recipe(
                algorithm=5,
                wall=0.078,
                boundary=0.082,
                corner=0.057,
                far=0.70,
                wake=0.23,
                smooth=4,
            ),
        )
    if name in ("ellipse", "harmonic"):
        yield "D0", g, Recipe(preserve_chords=True, subdivide=2)
        yield "D", replace(g, samples=2 * g.samples), Recipe(preserve_chords=True)
    if name == "naca0012":
        yield "E", g, Recipe(corner=0.008)


def probes(g):
    return np.array(g.center) + g.length * np.column_stack(([1.5, 3, 5], np.zeros(3)))
