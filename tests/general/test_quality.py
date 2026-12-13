from dataclasses import replace

import numpy as np
import pytest

from physgraph.experiments.stage3b.geometry import refine
from physgraph.general.geometry import Geometry
from physgraph.general.independence import common_area, compare
from physgraph.general.meshing import plan
from physgraph.general.quality import Screens, audit, section_count


def test_statistics(square):
    m, g = square
    q = audit(m, g)
    assert q["status"] == "REVIEW" and q["edges"] == 32
    assert q["mixed_scalars"] == 112 and q["fluid_area"] == 8
    assert q["regions"]["full"]["min_angle"]["min"] == pytest.approx(45)
    assert q["first_layer_height"]["median"] == 1
    assert q["p2_wall_normal_spacing"]["median"] == 0.5
    assert section_count(m.nodes[m.triangles], [0.1, 0.1], [2.9, 2.9]) == 0
    assert section_count(m.nodes[m.triangles], [0, 0], [1, 1]) == 1
    assert section_count(m.nodes[m.triangles], [2, 1.5], [3, 1.5]) == 2


def test_shared(square):
    m, g = square
    p = len(m.nodes) - 1
    a = replace(
        m,
        nodes=m.nodes[::-1],
        triangles=p - np.roll(m.triangles[::-1], 1, axis=1),
        boundary_edges=p - m.boundary_edges,
    )
    screens = Screens(min_section_cells=1)
    same = compare(m, g, a, g, screens=screens)
    assert (
        same["counts"]["first_layer"]["shared"] == 4
        and same["counts"]["triangles"]["shared"] == 16
    )
    assert not any(same["screen"].values())
    assert same["same_oriented_connectivity"]
    child = compare(m, g, refine(m), g, screens=screens)
    assert child["screen"]["spatial_refinement"] and child["same_polygon"]
    assert (
        not child["same_body_segments"] and child["counts"]["triangles"]["shared"] == 0
    )
    assert child["common_fluid_area"] == 8 and child["density_ratio"] == 4


def test_domains(square):
    _, g = square
    shift = plan(
        Geometry("square", {"side": 1.0}, center=(2.0, 1.5), channel=(3.0, 3.0))
    )
    assert common_area(g, shift) == pytest.approx(7.5)
    # Concave L overlapping central hole in 3/4 of its area.
    concave = plan(
        Geometry(
            "polygon",
            dict(
                vertices=[
                    [-0.5, -0.5],
                    [0.5, -0.5],
                    [0.5, 0],
                    [0, 0],
                    [0, 0.5],
                    [-0.5, 0.5],
                ]
            ),
            center=(1.5, 1.5),
            channel=(3.0, 3.0),
        )
    )
    assert common_area(g, concave) == pytest.approx(8.0)
    assert common_area(shift, concave) == pytest.approx(7.5)


def test_corrupt(square):
    m, g = square
    for kwargs in [
        dict(boundary=np.zeros_like(m.boundary)),
        dict(boundary_edges=m.boundary_edges[:, ::-1]),
        dict(boundary_edge_tags=np.roll(m.boundary_edge_tags, 2)),
        dict(triangles=m.triangles[:, ::-1]),
    ]:
        with pytest.raises(ValueError):
            audit(replace(m, **kwargs), g)


def test_motion(square):
    from physgraph.general.meshing import motion_control

    m, g = square
    m = refine(refine(m))
    a = motion_control(m, "interior")
    p = compare(m, g, a, g)
    assert p["same_body_segments"] and p["same_indexed_triangles"]
    assert p["interior_degree_wasserstein"] == 0.0
    assert not p["screen"]["unseen_mesh_candidate"]
    assert p["same_oriented_connectivity"]
    with pytest.raises(ValueError):
        motion_control(m, "other")


def test_diagonal_flip(square):
    m, g = square
    t = m.triangles.copy()
    t[:2] = [[0, 1, 4], [1, 5, 4]]
    p = compare(m, g, replace(m, triangles=t), g)
    assert not p["same_oriented_connectivity"]
    assert p["edges_changed_on_shared_nodes"] == 2
