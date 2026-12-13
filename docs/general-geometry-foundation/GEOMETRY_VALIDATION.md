# Admission of an interior obstacle

[Admission code](../../src/physgraph/general/validation.py) · [transformation and rejection tests](../../tests/general/test_validation.py) · [recorded descriptors](evidence/meshes.json)

## Scope and failure semantics

A single simple closed polygon strictly inside an open rectangle leaves a connected fluid domain with one hole. This follows from the separation of the plane by a simple closed curve and the positive gap to the outer boundary. V1 enforces these hypotheses before meshing and checks the actual mesh components and boundary cycles again after import. A concavity can have a narrow entrance even if all points are well inside the channel.

1. Check family, units, role map, numeric ranges and exactly one finite planar ring. A polyline must explicitly close. A repeated vertex inside the ring is invalid.
2. Canonicalize winding and starting index. The descriptors keep the supplied winding of user rings. Reject near-zero edges and adjacent collinear reversals. Translate the polygon to its first point before taking the signed shoelace sum to reduce cancellation.
3. Reject nonpositive or unresolved area, outside placement, contact and inadequate clearance. Subtract the analytical chord error from wall clearance. Add twice the error to the projected height for the blockage screen.
4. For nonadjacent segments, prune with enlarged bounding boxes, then test signed point-to-supporting-line distances in both directions. Crossings, overlaps and near contacts are rejected. The closest vertex-to-nonincident-edge separation must also be resolved.
5. Project each vertex onto nonincident edges, including their endpoints. Keep local distance minima on both incident sides whose midpoint lies on the fluid side. Use these throat witnesses and four extremal wall sections for mesh checks. Count the cells that cover each section after import.

The clearance screen is conservative for wall distance. The sampled throat witnesses are diagnostics, with no global guarantee of the medial axis or resolution of every branch of a complicated inlet. Verify additional sections for a new class of deep or winding slots. The reported minimum feature is the smaller of the shortest segment and nonincident separation. It can reflect sampling density on a smooth curve. Curvature estimates use the signed inverse circumradius of three points. These are discrete estimates on curved families. For polygonal families the record gives corner angles and null curvature. A sharp corner has no finite pointwise curvature or guaranteed regular traction.

## Resolution and tolerances

With domain extents L and H, the default length tolerance is $128\,\epsilon_{64}\max(L,H)$. This uses coordinate resolution at channel scale with headroom for subtractions, normalizations and cross products. The degeneracy test compares area with tolerance times perimeter. Backtracking compares a cross product with tolerance times the longer incident edge. An ambiguous input is refused. These floating-point tests are designed for a resolved drawing. Exact predicates would be appropriate for ill-conditioned CAD data.

All twelve fixtures passed at 32, 128 and 512 machine epsilons, corresponding to about 1.56×10⁻¹⁴, 6.25×10⁻¹⁴ and 2.50×10⁻¹³ m in the 2.2 m channel. The U-shaped control kept its area and perimeter scaling, 270° corners and 0.02 times scale throat after translation, 33° rotation and scaling by 0.001, 1 and 50. Cyclic reordering and reversal gave identical resolved records. A 0.021 m required passage rejects the original control. These observations only describe those tests. A geometry closer to the tolerance boundary can change classification. The historical MSH reader also has absolute tolerances, so successful geometric scaling alone cannot guarantee import at arbitrary scales.

For a twice differentiable arc with parameter step $\Delta t$, the linear interpolation error is bounded by $\max\|x''(t)\|\,\Delta t^2/8$. Use radius for circular arcs, the larger semiaxis for ellipses and $R[1+\sum (k+1)^2\sqrt{a_k^2+b_k^2}]$ for harmonics. For the NACA half-sections, the cosine map turns the square root into $|\cos(t/2)|$. For the kth power of the chord fraction, $k(k+1)/4$ bounds the second derivative. Sum coefficient-weighted bounds on each side with the endpoints included. Use `sample_to_error` to increase the multiple-of-four sample count up to 2,048. The harmonic mode count also requires at least eight samples per mode.

The 48-point ellipse has a 0.1542 mm positional bound. Doubling samples reduces it to 0.03855 mm. Dividing its straight facets leaves the bound unchanged. The harmonic and NACA examples achieved bounds of 0.2191 and 0.2408 mm. Each bound concerns position only. It gives no load, timing or flow error bound.

## Project-specific criteria

`Admission(wall_gap=..., max_blockage=..., min_passage=..., ulps=...)` sets metre clearances, a dimensionless height fraction and floating-point margin. The defaults impose strict containment and resolvability with no additional presumed operational clearance. Set engineering margins from a declared investigation before generating candidates. A smaller throat than a requested numerical margin fails even if a polygon is topologically valid. Review the bounding box, projected aspect ratio, blockage, perimeter, area, minimum gap, feature scale, convexity, angles and individual sections in the request record for each layout.
