# Geometry preparation and limits

The [historical generator](../../src/physgraph/teacher/mesh.py) builds a radial first layer, jitters a Cartesian grid, applies unconstrained Delaunay and removes triangles by the position of their centroid. The wake box has absolute limits. It remains the reproducible parent recipe. A centroid can lie in fluid while an edge crosses a thin solid. A radial displacement is oblique on a rotated face and can cross a re-entrant boundary. Corners can lose incident faces. Closely spaced layers can meet across narrow gaps. Equal angle increments underresolve high curvature. Near a thin trailing edge a plausible-looking cell count does not ensure distinct upper and lower traces.

## Offline interface

[geometry.py](../../src/physgraph/foundation/geometry.py) builds line segments in a separate .geo file. Its accepted geometry is one simple counterclockwise polygon in metres strictly inside the rectangle. It rejects nonfinite points, repeated vertices, backtracking, degenerate areas and self-intersections. Store the resolved outline, parent identity and coordinate hash. This fixture generator is for the trusted supplied definitions. It does not certify arbitrary CAD, variable clearances, curve joins or user-supplied scripts. Before admitting a new near-contact outline, bound both the absolute gap and the number of cells across it. Use local feature spacing and a separate corner-distance field where needed. Measure the achieved wall spacing and transition, then qualify the solve.

Use the external Gmsh executable to emit ASCII MSH 2.2, first-order triangles, planar nodes, one fluid surface and named inlet, outlet, wall and body physical lines. Preserve fluid-left orientations, meaning clockwise traversal of the hole. The case role map identifies names. A transfinite two-node constraint on each already sampled chord fixes segment count. Provide sufficient samples on each long straight side **before** meshing. Distance to body points and sampled curves controls a Threshold field. Combine this with a downstream Box through Min. In these fixtures, for height H, the requested background length runs from H/14 to H/2 over distances 0.1H to 2H. The wake requests H/6 through seven heights aft, with one height of transition. Controls are hypotheses and do not guarantee achieved sizes. See the [Gmsh size-field tutorial](https://gmsh.info/doc/texinfo/gmsh.html#t10) and [file format reference](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format).

The strict reader requires matched extents, groups, connectivity, ownership, orientation and outline. Do not silently demote curved elements or accept an unreviewed format converter. The offline admission step accepts exactly the MeshFormat, PhysicalNames, Nodes and Elements sections in order. It rejects a repeated dimension and tag, unexpected sections and missing or ambiguous group names before the FEM reader runs. No meshio dependency was needed. [Gmsh licensing](https://gmsh.info/) specifies GPL v2 or later with an exception for linking external libraries. No Gmsh code or binary is incorporated. Review distribution and linking obligations before product bundling, including any contemplated commercial license.

## Fixture evidence

The isolated 4.15.2 wheel SHA-256 was 4076a948ce22625330d1413d4982e22b5c69fc2f0f7951f5df64c778cf54108c. A first .geo writer emitted lines before all endpoints existed. The CLI emitted parser errors despite a successful process status. All points are now declared first and the runner checks stderr and stdout as well as exit status and full mesh admission.

| Geometry | Accepted triangles | Minimum angle |
|---|---:|---:|
| Rounded rectangle | 3,176 | 25.13° |
| Rotated rectangle | 2,494 | 31.80° |
| Concave polygon | 3,159 | 31.30° |

[Fixture identities and quality](geometry_fixtures.json) include the tagged polygon and mesh digests. All three passed mixed DOF construction and area checks. An initial launch of a wheel wrapper by absolute path used the solver Python and failed to import the isolated mesher. The launcher now sets the worker PATH from the requested executable directory. All three regenerated fixture records matched byte for byte. No new-family CFD was run. These fixtures justify continued mesh development only. New family qualification needs independent layouts, boundary variation and clock controls at central and difficult anchors. Keep sharp-corner force and airfoil conventions separate. Require geometry-grouped splits and a blind remesh test before proposing a limited supervised study.
