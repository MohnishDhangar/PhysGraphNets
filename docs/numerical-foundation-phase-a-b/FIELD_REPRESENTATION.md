# Exact field representation

The mesh-level compressed graph.npz contains vertices, triangles (also local P1 indices), unique sorted edges, both directed arcs and their arc_to_edge indices, outward fluid normals, tags, lengths, oriented boundary pairs, P2 points and cells, areas, lumped vertex areas, scales, integration and output spacing. Vertex positions are the pressure sites. Time, step and run identity travel with the fields and segment seal. SI units and the analytic forcing travel in resolved.json.

The six velocity indices are vertices 0,1,2 followed by edges 01,12,20. Each midpoint has one shared vector. The arc displacement changes sign on reversal. The physical normal is computed once from a fluid-left boundary pair, (dy,−dx)/length, and indexed by either arc. Interior edge normals are zero. No averaging across corner facets. Mixed storage uses C-order velocity pairs then pressure. [pack and unpack](../../src/physgraph/foundation/mixed.py) reject nonfinite or reduced precision. The solver uses explicit native-to-canonical permutations. Static data are stored once. Only verified scratch memmaps are used to reuse fields across comparison tiles.

## Archived controls

The executable [audit.py](audit.py) is the exact fenced calculation from roadmap REPLAY.md. [Output](replay.txt) covers both sets of 200 states. The independent degree-four area integral uses six quadrature points. Midpoint force quadrature is exact for the affine straight-edge traction. The moment check uses a separate higher-order Cartesian integral. Differences at the level of roundoff from the roadmap's different Python/NumPy versions do not change any failure count.

| Layout | Linear velocity error (m/s) | Drag RMS | Worst event shift (ms) | FP32 velocity error (m/s) | Obstacle hops to three probes | Reached in 15 |
|---|---:|---:|---:|---:|---|---:|
| F32 | 0.01535635 | 0.03774439 | 22.94715 | 1.6354×10⁻⁸ | 6,16,28 | 809 / 3,511 |
| R32 | 0.01586871 | 0.03123076 | 7.32337 | 1.6348×10⁻⁸ | 6,15,28 | 804 / 3,512 |

Reconstructed native forces match within 4.0×10⁻¹⁵. FP32 shifts were under 0.0005 ms, yet all 400 rounded states violated weak continuity, including after restoring prescribed DOFs. Maxima after trace repair were about 1.13×10⁻⁶. Keep only FP64 restart and certification. No reusable reduced-precision product is authorized. The graph distances measure nearest vertices, whereas scientific probes use full P2 interpolation. They are distinct questions. The analysis does not train or benchmark a neural processor.
