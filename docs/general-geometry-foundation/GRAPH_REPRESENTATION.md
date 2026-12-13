# Graph reach on the physical mesh

[Traversal code](../../src/physgraph/general/graph.py) · [43 new layouts](evidence/graphs.json) · [historical graph records](evidence/storage.json) · [mixed arrays](DATASET_SPECIFICATION.md)

The graph is the triangular vertex skeleton with each unique edge represented by two arcs. P2 velocity also lives at each undirected edge midpoint. The graph counts below use the vertex skeleton so they can be compared with the original 28-hop audit. Explicit midpoint nodes would define a different traversal experiment.

Multi-source unweighted shortest paths start from all obstacle vertices. Inlet and outlet distances are the minimum distance to a vertex of each role. Probes are on the body-anchor line at 1.5, 3 and 5 reference lengths downstream. All examples use 0.1 m for this reference, hence x = 0.35, 0.50 and 0.70 m at y = 0.20 m. Reject probes outside the fluid. Measure hops to the nearest vertex and retain the physical offset, with ties broken by coordinates. A double sweep from the lexicographically first vertex supplies a lower bound on diameter. All graphs had one component.

## Scale and latency

Construction times are medians of three builds of the edges, arcs and sparse adjacency. They exclude shortest paths, disk I/O, field reconstruction and future processing. Bytes count explicit int64 edges and arcs. The compressed sparse row matrix, vertices, FE maps and model memory are separate.

| Layout | V | E | Arcs | P2 sites | Inlet / outlet | Diameter ≥ | Probe hops | Build ms | Edge + arc bytes |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| F32 | 3,511 | 10,419 | 20,838 | 13,930 | 9 / 39 | 53 | 6,16,28 | 16.40 | 500,112 |
| F32-H1 | 13,930 | 41,562 | 83,124 | 55,492 | 18 / 78 | 107 | 12,31,56 | 69.38 | 1,994,976 |
| R32 | 3,512 | 10,422 | 20,844 | 13,934 | 9 / 39 | 54 | 6,15,28 | 15.86 | 500,256 |
| R32-H1 | 13,934 | 41,574 | 83,148 | 55,508 | 18 / 78 | 109 | 13,31,56 | 68.54 | 1,995,552 |
| Ellipse A | 972 | 2,786 | 5,572 | 3,758 | 7 / 36 | 42 | 6,14,21 | 2.58 | 133,728 |
| Ellipse R | 3,758 | 11,014 | 22,028 | 14,772 | 14 / 72 | 86 | 12,27,41 | 11.37 | 528,672 |
| Concave A | 1,115 | 3,189 | 6,378 | 4,304 | 8 / 36 | 46 | 7,14,21 | 3.06 | 153,072 |
| Concave R | 4,304 | 12,600 | 25,200 | 16,904 | 16 / 72 | 93 | 14,29,42 | 13.12 | 604,800 |

F32-H1 has a median degree of six, p05/p95 of five/seven and maximum eight. Its CSR adds 471,344 bytes and a native FP64 frame 999,312 bytes. Ellipse A has p05/p95 of four/seven and maximum nine. Degree histograms are indexed by degree in the graph records. Fairly stable degree says little about physical reach.

| Percentage of vertices reachable from the obstacle | 3 hops | 6 | 10 | 15 | 20 | 30 |
|---|---:|---:|---:|---:|---:|---:|
| F32 | 3.79 | 8.49 | 17.00 | 23.04 | 29.79 | 54.83 |
| F32-H1 | 1.82 | 3.30 | 6.12 | 10.77 | 16.31 | 22.58 |
| R32 | 3.79 | 8.57 | 17.11 | 22.89 | 30.01 | 54.81 |
| R32-H1 | 1.82 | 3.31 | 6.19 | 10.85 | 16.42 | 22.42 |
| Ellipse A | 19.55 | 32.72 | 43.31 | 54.94 | 74.79 | 93.72 |
| Ellipse R | 10.24 | 17.75 | 26.93 | 37.39 | 42.52 | 54.02 |
| Concave A | 26.73 | 39.46 | 50.22 | 61.43 | 79.37 | 94.53 |
| Concave R | 14.54 | 24.63 | 34.11 | 44.03 | 49.44 | 60.50 |

![Probe reach and fraction of vertices within fifteen hops under affine subdivision](evidence/graph_reach.png)

## Implications

Every A mesh required 15–23 hops to the far probe. Its distance on the six red splits was 31–42. The historical far-probe distance doubled from 28 to 56. A fixed number of one-edge interactions carries information across a shorter physical length as the local grid is refined. Graph distance alone cannot predict accuracy or minimum model depth. Vertex fractions weight dense regions more heavily than area fractions.

For the thin airfoil the geometry-scaled corridor ends upstream of the far probe. Its A offset is 30.6 mm, compared with 6.7 mm for the ellipse. Fewer hops can signal a coarser wake. A future protocol should explicitly cover the required probe corridor and use FE point evaluation for physical scores. Do not compare nearest-vertex values as though they were at the requested points.

Test global shape and inlet information, then regional pooling or a boundary-aware connectivity hierarchy if long-range error persists. Define receptive lengths and feature distances in physical scales, use cell areas to control density bias, and prevent shortcuts through the solid when coarsening. Preserve the native fine-level map and check forces there. The [approach review](FUTURE_ARCHITECTURE_DECISIONS.md) proposes falsifiable comparisons without implementing a model.
