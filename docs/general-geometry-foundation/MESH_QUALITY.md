# Mesh quality and spatial coverage

[Regional audit](../../src/physgraph/general/quality.py) · [tests](../../tests/general/test_quality.py) · [per-mesh records](evidence/meshes.json)

## What the audit measures

All triangle areas must be finite and positive. The [native checks](../../src/physgraph/mesh/quality.py) require one connected component, one positive outer boundary, disjoint simple exterior cycles, manifold edge incidences, consistent opposing interior directions, correct Euler characteristic and agreement of triangle and boundary areas. The general adapter requires exactly one negative loop, unique coordinates, the complete fluid-left tagged boundary, correctly placed outer facets and coverage of every obstacle chord by straight subsegments. The rectangle area must equal fluid plus solid. This scope covers our constrained, oriented channel meshes. General CAD self-overlap requires a separate check.

For V vertices, E unique edges and T triangles, there are V+E vector-valued velocity locations and V pressure sites. The unconstrained scalar total is 3V+2E. The actual linear-system size can depend on constraints. For each cell report the maximum side h, longest/shortest side, longest side/minimum altitude $h^2/(2A)$, and angle extrema from signed area and dot products. Adjacent ratios compare larger h to smaller h across a shared edge.

Minimum, p05, median, p95 and maximum are reported for the full domain and for overlapping regions. The near-body mask uses centroids within 0.5s of a prescribed boundary point. The corner mask uses 0.22s around flagged turns. The wake mask uses the recipe's box. Obstacle-adjacent cells touch at least one obstacle vertex. First-layer cells own an actual obstacle edge. Null regional statistics denote an empty mask. The regions serve different purposes and their counts cannot be summed to a total.

For an obstacle facet of length b and area A of its owner, $2A/b$ is the wall-normal altitude. The nearest off-edge P2 midpoints lie at half this normal distance. These are facet-based spacings. An owner with two obstacle edges contributes twice to the spacing distribution and once to the cell set. Neither distance is a resolved boundary-layer thickness.

Each straight [passage witness](GEOMETRY_VALIDATION.md) is intersected with triangle half-planes. Greedy interval coverage counts the fewest triangles needed to span the section. It excludes contacts at a single point, avoids double counting aligned facets and returns zero for a gap. This finite set bounds resolution on those sections alone. Duplicate witnesses may occur on parallel edges.

## Observations

All 43 layouts had one component and passed the documented provisional screens. Counts ranged from 757 to 4,304 vertices, 1,409 to 8,296 triangles and 6,603 to 38,112 mixed scalars. The smallest section count was nine on concave B. The global worst angle was 5.94°, largest angle 146.75°, maximum edge ratio 8.87 and maximum aspect 10.17. These extremes occurred on NACA meshes. Every other fixture stayed above 20° minimum angle.

| Layout | T | Median h, full (mm) | Near body | Corner | Wake | Median first altitude (mm) | Fewest cells |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ellipse A | 1,814 | 22.41 | 11.63 | — | 22.03 | 7.61 | 13 |
| Ellipse B | 1,870 | 24.39 | 12.42 | — | 23.00 | 7.56 | 13 |
| Concave A | 2,074 | 22.19 | 9.35 | 8.07 | 22.04 | 6.41 | 10 |
| NACA A | 1,615 | 26.38 | 8.35 | 5.40 | 17.30 | 5.30 | 16 |
| NACA E | 2,433 | 10.46 | 1.48 | 0.72 | 0.73 | 5.15 | 18 |

The NACA corner target raised the minimum angle from 5.94° to 25.36° and reduced the worst side ratio from 8.87 to 2.25 at 11,406 versus 7,725 scalars. B reached 12.81° at 8,103 scalars. R preserved the 5.94° angle at 29,985 scalars. E also concentrated cells in the near wake. Its wake median is a cell-count statistic and does not imply that the entire wake has sub-millimetre spacing. Compare regional maps and matched output errors before adopting E. A geometry-only pass cannot certify trailing-edge loads.

![Same NACA 0012 chords with different corner targets](evidence/trailing_edge.png)

## Criteria and their basis

`Screens` exposes minimum angle, maximum side ratio and minimum section coverage. The first two defaults, 3° and 12, preserve the [A/B selective control's guards](../../src/physgraph/foundation/selective.py#L154). Three section cells is a provisional flag for a passage with only one or two layers where walls and interior cannot be well distinguished. The sizing request aims for five. These values are triage conventions. Violations produce `REVIEW`. They carry no universal implication for truncation error or stability. The historical importer also has a hard minimum scaled quality of 10⁻⁴. Any scientifically approved family-specific margin must be recorded before inspecting outcomes.
