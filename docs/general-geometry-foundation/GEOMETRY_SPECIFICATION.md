# Geometry v1

The physical object is a single stationary solid in a rectangular, two-dimensional channel. The origin is the lower-left corner. Coordinates and characteristic length are in metres. The physical placement is `center + R(rotation_deg) × local_point`, with positive rotation counterclockwise. The centre is a placement anchor, which can lie outside the material of a concave solid. For a NACA section the anchor is the chord midpoint.

Use [Geometry](../../src/physgraph/general/geometry.py) to resolve an input, [admit](../../src/physgraph/general/validation.py) before meshing, and `Geometry.restore` on a resolved record. [Twelve JSON examples](evidence/examples.json) include physical outlines and complete digests. The [JSON Schema](schemas/geometry.schema.json) checks structure. The Python implementation also evaluates the formulas, verifies identity and performs geometric tests.

```python
from physgraph.general.geometry import Geometry, encode
from physgraph.general.validation import admit, sample_to_error

shape = Geometry("ellipse", {"a": 0.072, "b": 0.05}, center=(0.2, 0.2),
                 channel=(2.2, 0.41), rotation_deg=28, length=0.1,
                 source="drawing-17", lineage="wing-3")
shape = sample_to_error(shape, 2e-4)
measurements = admit(shape)
record = shape.resolve()
payload = encode(record)
assert Geometry.restore(record).resolve() == record
```

## Physical descriptions

| Family | Local definition |
|---|---|
| `circle` | Positive radius |
| `ellipse` | Positive semiaxes `a` and `b` along local x and y |
| `square` | Positive side length |
| `rectangle` | Positive width and height. Use placement rotation for a rotated rectangle |
| `rounded_rectangle` | Width and height are outer dimensions. Add a disk of radius r to the inset rectangle, with 0 < r < min(width, height)/2 |
| `regular_polygon` | Circumradius and 3–512 sides, first vertex on local +x |
| `polygon` | One implicitly closed ring, 3–4,096 vertices. Non-star-shaped concavity is supported |
| `polyline` | The same piecewise-linear semantics with a required exact repeated closing point. Supply local coordinates and explicit provenance |
| `harmonic` | Radial contour with 1–12 cosine and sine coefficient pairs and total amplitude ≤ 0.45 |
| `naca` | Symmetric closed NACA thickness polynomial, chord > 0 and thickness ratio 0.06–0.24. Uses the [historical function](../../src/physgraph/mesh/airfoil.py) including the −0.1036 trailing-edge term |

For angle t, the harmonic radius is $R[1+\sum_{k=1}^K(a_k\cos kt+b_k\sin kt)]$. Bounding the sum of the Euclidean coefficient amplitudes keeps the radius at least 0.55R. This restriction applies only to this analytical family. Arbitrary simple rings use straight segments. The NACA chord fraction is $(1+\cos t)/2$, with opposite signs for the two surfaces. This clusters samples at the nose and tail.

Every spec contains the family, parameters, units, centre, channel dimensions, rotation, reference length, roles, samples, source, lineage, parent and `geometry/1` version. The resolved record adds a definition, the canonical physical-coordinate polygon and its projected width and height. The analytical dimensions stay in the parameters. The role map sends physical groups `inlet/outlet/wall/body` to `inlet/outlet/wall/obstacle`. The existing mesh reader names the outlet `right`. The surface is `fluid`.

## Identity boundaries

| Key | Inputs | Changes it is designed to detect |
|---|---|---|
| `geometry_id` | Geometry version, metres, channel, placement, normalized angle, family and canonical parameters | A new analytical contour, a changed user ring or a moved solid |
| `approximation_id` | `chords/1`, channel and ordered world outline | New contour sampling or different straight segments |
| `boundary_id` | Actual prescribed Gmsh boundary vertices in order | New subdivision along the same chords |
| `mesh_id` | Version prefix, ordered FP64 coordinates, triangle and directed exterior indices, tags | Changes to layout, refinement, numbering or boundary roles |
| `problem_id`, `solver_id` and `trajectory_id` | [Separate physical, numerical and chronological metadata](DATASET_SPECIFICATION.md) | Operating conditions, discretization clock, implementation and run ancestry |
| `reference_id` | Complete native trajectory manifest including file hashes and the static bundle digest | Changed coefficients, diagnostics or eligibility evidence |

A refined interior alone retains the first two IDs. Collinear subdivisions made by the mesher retain the parent chords. Explicit collinear vertices in a user's ring are preserved as supplied features. A changed reference length or provenance remains in the full record. A reference scale used for physics also enters the problem ID. Distinct parametrizations can describe geometrically equivalent bodies. Their equality for partitioning is a separate, deliberately conservative [relatedness decision](LEAKAGE_PREVENTION.md).

Serialization uses sorted-key JSON with compact separators, default ASCII escapes, finite numbers only and SHA-256 over those bytes. Pretty-printed files are for inspection. Canonicalization uses CCW winding and the lexicographically first vertex, normalizes coordinate signed zeros and reduces angles modulo 360°. It never smooths vertices, rounds the contour to a grid or removes short edges. Store the emitted coordinates and versions. A different math library can change a final bit and therefore a contour hash. A mismatch requires review.

## Historical adapters and limits

`from_channel` recognizes a one-mode ellipse only if re-evaluation yields the exact sampled points. Otherwise it preserves the historical sampled ring as a polygon, retains the original parent ID and rejects any change in the coordinates. This was checked on ellipse, ellipse-lift, ellipse-v2, rounded-rectangle and challenge. `from_dfg` checks the sampled cylinder and converts legacy tags and edge orientation while retaining every DFG triangle. The NACA check compares the existing half-thickness and profile area. The historical generators remain available unchanged.

V1 excludes multiple solids, inner solid cavities, touching boundaries, disconnected fluid, open curves, CAD or spline imports, arbitrary outer domains, moving bodies, cambered analytical NACA profiles and three dimensions. An externally sampled simple closed outline can enter as a polyline, subject to validation. Such a record only certifies the supplied polygon.
