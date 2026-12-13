# Independent layout evidence

**The historical F/R pair isolates interior variation. The two new Gmsh algorithms also change the first fluid layer.** Distinguish these experiments whenever a wall force, near-body error or unseen-mesh claim is evaluated.

[Comparison code](../../src/physgraph/general/independence.py) · [31 new pairs](evidence/comparisons.json) · [four historical pairs under historical_comparisons](evidence/storage.json)

## Pairing method

Match physical vertices by nearest distance, using $256\,\epsilon_{64}\max(L,H)$ by default, about 1.25×10⁻¹³ m here. Reject ambiguous matches with another vertex within twice that tolerance. Compare unordered edge and triangle keys using matched vertex IDs. Report both set sizes, intersection and intersection divided by the smaller set size. Separate exterior facets, body segments, first-layer owners, the complete obstacle vertex star and cells with no exterior vertex. This prevents a shared first layer from disappearing in a global percentage.

The topology check starts at the outgoing bottom-left boundary facet. Transport its endpoints to the corresponding facet on the other mesh. The third vertex of each oriented triangle fixes the next two edges, so a consistent bijection through all cells preserves connectivity even after arbitrary numbering and coordinate perturbations. Record identical indexed triangles separately. Also report changed edges among shared vertices, interior triangle Jaccard change, Wasserstein distances of interior degree and cell h, and ratios of cell density, median body edge and median first altitude.

The common area in the same channel is rectangle area minus the two hole areas plus their intersection. A signed fan decomposition and triangle clipping handle non-star-shaped outlines without a convex-hull replacement. Both one-sided excluded areas are reported. This is a geometric area comparison. Field comparison still requires quadrature on the common fluid domain and independent reporting of omitted strips.

## Main results

| Pair | Shared vertices | Shared edges | Shared fluid cells | Shared body segments | Shared first-layer cells | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Historical F32 / R32 | 146 | 210 | 64 | 32/32 | 32/32 | Interior only |
| Historical F32-H1 / R32-H1 | 356 | 612 | 256 | 64/64 | 64/64 | Interior only |
| Circle A / B | 129 | 129 | 0 | 48/48 | 0 | Combined layout |
| Ellipse A / B | 130 | 130 | 0 | 48/48 | 0 | Combined layout |
| Concave A / B | 156 | 156 | 0 | 73/73 | 0 | Combined layout |
| NACA A / B | 183 | 183 | 0 | 84/84 | 0 | Combined layout |
| Ellipse A / I | 251 | 302 | 107 | 48/48 | 48/48 | Fixed obstacle neighbourhood |
| Ellipse A / W | 929 | 2,566 | 1,632 | 48/48 | 5 | Local motion, same connectivity |
| Concave A / I | 313 | 433 | 173 | 73/73 | 73/73 | Fixed obstacle neighbourhood |
| Concave A / W | 1,035 | 2,799 | 1,762 | 73/73 | 2 | Local motion, same connectivity |

The historical meshes share 100% of the 64 or 128 obstacle-adjacent cells even though only 0.93% of all triangles coincide. On the H1 pair, 128 shared triangles are also strictly interior after subdivision. All 12 new A/B comparisons retained every body segment and shared zero fluid triangles. Density ratios were 1.024–1.079 and median first-height ratios 1.006–1.131. Repeating identical recipes gave identical file hashes. A nominal seed difference would provide no corresponding evidence.

I moves 721 ellipse and 802 concave free vertices with the boundary and body star locked. W moves 43 and 80 free vertices in that star, respectively. Surrounding cells incident on those vertices also move. W keeps topology and falls short of the independent-wall screen. It provides a localized sensitivity control. C passes the combined candidate screen only on the concave fixture. Its other three pairs exceed the wall-balance limit. E changes density by a factor of 1.507 and shares four first-layer cells with A. It addresses corner quality.

Six R comparisons pass the spatial screen. Each has four times as many cells, half the median altitude and 3.88–3.92 times as many mixed scalars, retaining the original polygon. The D0/D comparisons isolate a change in boundary approximation at equal boundary counts. Ellipse uses 96 segments on both sides with 0.89069834 m² common fluid and 2.420×10⁻⁵ m² removed from D0. Harmonic uses 144 on both sides, with one-sided exclusions of 1.143×10⁻⁵ and 4.321×10⁻⁷ m². The interiors are independently remeshed, so a future contour study must repeat across layouts.

## Provisional screens

`Criteria` is stored with each pair. These defaults contrast small overlap and roughly matched resolution with clearly different refinement levels. They are preflight choices, open to sensitivity testing before a numerical protocol is frozen.

- Require passing quality on both sides. For layout tests keep one physical and polygon ID and a density factor at most 1.25. Limit median wall and first-height ratios to 1.35 for balanced comparisons.
- Permit at most 1% overlap of the smaller relevant cell set. Apply separately to interior, first layer and obstacle-adjacent cells. A locked star with a fixed exterior and at least 80% changed strictly interior cells also supplies an interior control.
- Require both balanced layout screens, at most 1% overlap of all triangles and changed oriented connectivity for an unseen-mesh candidate. Thirteen pairs qualify for the **geometric** screen, including all A/B pairs. No label or flow transfer is certified.
- Require at least 1.5 times density, smaller median and p95 h, smaller median body edge and nonincreasing first height at fixed physical and polygon IDs for spatial refinement.
- Compare different polygon IDs of the same physical description with matched density for a contour test. Verify comparable wall counts and excluded areas separately. Neither a topology change nor equal wall counts proves numerical independence of errors.
