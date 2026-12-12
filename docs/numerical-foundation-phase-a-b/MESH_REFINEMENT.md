# Fixed polygon and conforming refinement

The pinned F32 and R32 mesh SHA-256 values are b21ef5e5f1d3188b5d25766029ee14e4329e52581de3525afbd1d52101a297eb and f23f12b07566fdab945881f28328cc49880cb26fd2094fa807d6d5c3dbcc3c82. Read [the manifest](mesh_manifest.json) for complete child identities, DOF hashes, SI measures, group counts, quality distributions' extrema, graph bytes, generation timings and explicit oriented child pairs in original boundary-row order.

| Mesh | Vertices | Triangles | Edges | P2 sites | Mixed scalars | Minimum angle | Minimum area (m²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F32 | 3,511 | 6,908 | 10,419 | 13,930 | 31,371 | 6.213° | 1.23151×10⁻⁵ |
| F32-H1 | 13,930 | 27,632 | 41,562 | 55,492 | 124,914 | 6.213° | 3.07877×10⁻⁶ |
| R32 | 3,512 | 6,910 | 10,422 | 13,934 | 31,380 | 6.294° | 1.23151×10⁻⁵ |
| R32-H1 | 13,934 | 27,640 | 41,574 | 55,508 | 124,950 | 6.294° | 3.07877×10⁻⁶ |

The existing Stage 3B refine function sorts the vertex pair on every undirected edge and allocates exactly one shared midpoint. In triangle order (a,b,c), write i,j,k for midpoints 01,12,20. Children are (a,i,k), (i,b,j), (k,j,c), (i,j,k). Child vertex IDs are exactly parent P2 location IDs. Edge e in the lexicographically sorted unique list has midpoint ID V+e. Its two halves are (a,V+e) and (V+e,b) in the original edge direction. The boundary version of this map is stored explicitly.

Four similar CCW triangles partition every parent. All inherited sides are bisected on both incident cells. This proves conformity for the admitted parent and excludes hanging nodes. The strict reader independently checks owner counts, opposing interior directions, unique vertices, connected components, Euler characteristic, two disjoint boundary cycles, exactly covered fluid-left boundary lines, roles and channel extent. For these affine, positive, consistently oriented cells the tiled area and simple prescribed contours also constrain overlap by winding number. This is not a general CAD collision test.

The finite geometry uses exactly the original 32 chords. HalfSegments supplies the expected intermediate points to the existing clockwise facet check. Each parent boundary row maps to two tagged lines with bitwise midpoint equality. No point is projected onto the analytic ellipse. Maximum absolute coordinate tolerance against the declared polygon is 10⁻¹² m, length tolerance per group 10⁻¹² m and child cell area tolerance against one quarter 10⁻¹⁵ m². The four fluid areas equal 0.890762797451871 m². Body area is 0.011237202548129 m² within 2×10⁻¹⁷ m² of the regular parameter polygon value 16ab sin(2π/32). Maximum longest-to-shortest edge ratio is 5.90912 throughout. Uniform refinement preserves poor angles. It cannot assess curvature error or repair grading.

P1 and P2 monomials were transferred to every child site to absolute error below 10⁻¹². The manufactured vector field (x²+xy, y²−xy) and pressure 2x−3y test invariance of all three signed loads. The independent Cartesian load comparison differed by at most 5.0×10⁻¹⁶. Unknown or reversed segments fail. The legacy point-cloud Hausdorff diagnostic in labels.common_region can give a nonzero result for collinear subdivisions. Use the segment map and integrated common area here.

## Computed mesh views

[Full channel](figures/channel.png) · [Body and segment markers](figures/body.png) · [Leading and trailing regions, inlet and outlet](figures/wall.png) · [Wake](figures/wake.png) · [Quality distributions](figures/quality.png)

![Mesh quality](figures/quality.png)
