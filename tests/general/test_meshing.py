import os
import shutil

import numpy as np
import pytest

from physgraph.general.geometry import Geometry
from physgraph.general.meshing import Recipe, generate, plan, read, script

G = Geometry("rectangle", dict(width=0.12, height=0.08), rotation_deg=31)
TOOL = os.getenv("GMSH", "gmsh")


def test_relative():
    a = plan(G)
    b = plan(G, Recipe(speed=0.2, duration=0.5))
    assert a.sizes["box"][1] > b.sizes["box"][1]
    assert len(a.corners) == 4
    assert b.sizes["box"][1] - b.sizes["box"][0] == pytest.approx(0.1)
    assert "PointsList" in script(a)
    with pytest.raises(ValueError):
        plan(G, Recipe(algorithm=10))
    with pytest.raises(ValueError):
        plan(G, Recipe(wall=1e-7))


def test_format(tmp_path):
    f = tmp_path / "bad.msh"
    f.write_bytes(b"$MeshFormat\n4.1 1 8\n\x90")
    with pytest.raises(ValueError, match="ASCII"):
        read(plan(G), f)
    with pytest.raises(FileNotFoundError):
        generate(plan(G), tmp_path / "job", "/absent/gmsh")


@pytest.mark.skipif(not shutil.which(TOOL), reason="requires isolated external Gmsh")
def test_mesher(tmp_path):
    case = plan(G)
    path = tmp_path / "job"
    result = generate(case, path, TOOL, reserve=0)
    assert len(result["mesh_sha256"]) == 64
    mesh, q = read(case, path / "mesh.msh")
    assert q["holes"] == 1 and q["area"] + case.descriptors["area"] == pytest.approx(
        2.2 * 0.41
    )
    assert np.sum(mesh.boundary_edge_tags == "obstacle") == len(case.boundary)
    from physgraph.general.independence import compare
    from physgraph.general.meshing import motion_control

    for region, expected in [
        ("interior", "isolated_interior_motion"),
        ("body", "localized_wall_motion"),
    ]:
        moved = motion_control(mesh, region)
        d = compare(mesh, case, moved, case)
        assert d["same_oriented_connectivity"] and d["vertex_motion"]["vertices"] > 0
        assert d["screen"][expected] and not d["screen"]["unseen_mesh_candidate"]
    with pytest.raises(FileExistsError):
        generate(case, path, TOOL)
    with pytest.raises(ValueError, match="space"):
        generate(case, tmp_path / "job2", TOOL, reserve=10**30)
    lines = (path / "mesh.msh").read_text().splitlines()
    for i in [lines.index("$PhysicalNames") + 2, lines.index("$Elements") + 2]:
        copy = lines.copy()
        if '"' in copy[i]:
            copy[i] = copy[i + 1]
        else:
            fields = copy[i].split()
            fields[1] = "9"
            copy[i] = " ".join(fields)
        bad = tmp_path / "corrupt.msh"
        bad.write_text("\n".join(copy))
        with pytest.raises(ValueError):
            read(case, bad)


def test_all_fixtures():
    from physgraph.general.fixtures import geometries, layouts
    from physgraph.general.validation import Admission

    assert len(geometries()) == 12
    for name, body in geometries().items():
        for _, g, recipe in layouts(body, name):
            case = plan(g, recipe)
            assert Geometry.restore(case.geometry).resolve() == case.geometry
            assert case.descriptors["minimum_passage"] > 0
        for ulps in (32, 512):
            assert (
                plan(body, policy=Admission(ulps=ulps)).descriptors["orientation"]
                == "CCW"
            )
