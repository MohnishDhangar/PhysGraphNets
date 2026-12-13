# Constrained channel meshing

**Use the external Gmsh executable with explicitly prescribed straight facets.** Retain the historical radial-ring and jitter generator for replication. Its centroid filter and radial offsets rely on geometry properties that a general concave body does not have. No part of the historical generator, FEM importer, solver or Kaggle package has been replaced.

[Meshing API](../../src/physgraph/general/meshing.py) · [recipes and fixtures](../../src/physgraph/general/fixtures.py) · [case table](evidence/cases.csv) · [full requests and achieved data](evidence/meshes.json)

```python
from pathlib import Path
from physgraph.general.geometry import Geometry
from physgraph.general.meshing import Recipe, plan, generate, read
from physgraph.general.quality import audit
from physgraph.general.validation import Admission

shape = Geometry("rectangle", {"width": 0.14, "height": 0.08},
                 center=(0.2, 0.2), rotation_deg=32)
case = plan(shape, Recipe(algorithm=6), Admission(wall_gap=0.02))
path = Path("outputs/rectangle-example")    # fresh directory
receipt = generate(case, path, tool="gmsh")
mesh, import_checks = read(case, path / "mesh.msh")
quality = audit(mesh, case)
```

## Construction and sizing

The input policy admits +x inflow in a straight channel. Reverse or oblique inflow needs a new domain and tag policy. The speed and duration are declared operating inputs for a **sizing heuristic**. They provide no evidence of wake development. With streamwise and cross-stream bounding dimensions W and H, set $s=\max(H,0.4W)$. The width contribution keeps the target scale usable for thin bodies. For a body bounding box ending at $x_b$ with vertical extent $[y_0,y_1]$, the wake extends to the smallest of the outlet, $x_b+7H$ and $x_b+UT$. Expand vertically by H/2 on both sides, clipped to the domain. All multipliers are recipe parameters or v1 conventions recorded with the generating code.

The baseline targets are 0.095s at the obstacle, 0.115s for boundary segments, 0.065s at corners, 0.22s through the wake and 0.68s far away. Cap wall and boundary targets at one fifth of the minimum polygonal passage. Divide each chord into equal straight pieces by rounding the required count upward. In locked mode keep the supplied chords and apply an explicit subdivision factor. A transfinite count of two per piece fixes both endpoints. Analytical resampling happens separately. The wake field is clipped and graded over s. Wall sizing transitions over 0.1s–2s. At vertices turning by at least 22°, point-based refinement transitions over 0.06s–0.8s.

The generated script takes the minimum of the curve-distance threshold, graded wake box and optional corner threshold. These operations use the [Gmsh field definitions and tutorial 10](https://gmsh.info/doc/texinfo/gmsh.html#t10). A single CCW rectangular outer loop and a clockwise hole bound the fluid surface. The four named curve groups and the single surface group are mandatory. Field targets guide insertion. Actual tangential spacings, first-cell altitudes and gradients of element size still need measurement.

| Code | Construction | Intended use |
|---|---|---|
| A | Frontal-Delaunay, three smoothing passes | Baseline engineering fixture |
| B | Delaunay, four passes, same locked facets as A | Interior and wall-adjacent layout change |
| C | Delaunay, different sizing and chord subdivisions on four cases | Check sensitivity to simultaneous size and layout shifts |
| D0 | Split each original chord into two collinear pieces | Double boundary elements without moving the physical polygon |
| D | Re-evaluate at twice the original sample count | Compare with D0 at equal boundary count |
| E | NACA corner target 0.008s | Local quality experiment |
| I, W | One 0.32 relaxed Laplacian sweep on selected free vertices, retaining tags and connectivity | Interior-only and local wall motion controls |
| R | Uniform four-way affine subdivision of A | Resolution control at fixed polygon |

## Import, cost and reliability

The [Gmsh file model](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format) is restricted here to ASCII MSH 2.2, eight-byte floats, z = 0, first-order lines and affine triangles. The reader checks the format before delegating to [the A/B validator](../../src/physgraph/foundation/geometry.py) and [channel reader](../../src/physgraph/teacher/mesh.py). It rejects duplicate, missing or misdirected groups, extra sections, invalid cells, nonplanar coordinates, unsupported types including quadratic triangles, or a different declared body. There is no order reduction. Use the original geometry and a new affine export if a curved mesh needs a separate investigation.

The executable is invoked with explicit arguments, no shell, one meshing thread, a fresh directory and per-call timeout. It receives a script constructed from checked numbers and fixed physical names. Reserve 25 GB by default. V1 bounds input files at 64 MiB, the prescribed ring at 4,096 points and mesh-size proxies before allocation. These resource guards leave production accuracy unassessed. A timeout, error log or missing mesh is a failure. Inspect the retained inputs before retrying in another directory.

Gmsh 4.15.2 produced and imported all 33 requests. Each fresh repeat matched both GEO and MSH SHA-256. The first executions reported no warnings and took 67.8–114.5 ms each, median 79.5 ms, excluding version lookup and parsing. Median import took 30.9 ms. The other ten layouts were constructed in memory. Median mixed-space construction across 43 cases was 21.3 ms. These timing samples cover a single CPU and a small drawing collection. They cannot establish reliability on arbitrary CAD or across mesher versions. Compare geometry invariants and measured quality as well as hashes after any version change.

![Full channel, two constrained layouts, re-entrant corner and downstream probe corridor](evidence/mesh_views.png)

## Distribution

Gmsh's [license appendix](https://gmsh.info/doc/texinfo/gmsh.html#License) states GPL version 2 or later with a specific exception for listed combinations. This branch contains the script generator and invokes a separately installed executable. It bundles no Gmsh binary, linked library or copied meshing implementation. Review the actual licenses of any proposed redistributed package or linked build separately before shipping it.
