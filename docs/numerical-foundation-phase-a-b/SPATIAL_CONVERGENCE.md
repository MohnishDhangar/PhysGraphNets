# What spatial refinement resolved

**Clearly beneficial for most layout differences. Insufficient for late wake velocity, full near-body velocity and lift timing.** Both H1 solutions evolved independently on exactly the same physical polygon as their parents. The conclusions below apply to the fixed 1.25 ms clock, the named norms and this forcing schedule.

## Contraction and shared changes

The [unshifted summary](convergence_summary.csv) covers 17 RMS measures in each of three windows plus two event rows. Direct layout improvement is parent discrepancy minus H1 discrepancy. Ratios below one indicate contraction. The margin columns use the loose research screens and include the limiting refinement path separately.

| Test | Absolute drop | Relative drop | H1 / parent | H1 margin | Worst path or H1 margin |
|---|---:|---:|---:|---:|---:|
| Late wake velocity (m/s) | 0.002310 | 53.95% | 0.4605 | 0.013029 | −0.003284 |
| Full near-body velocity (m/s) | 0.011908 | 80.55% | 0.1945 | 0.012125 | −0.002688 |
| Full near-body pressure (m²/s²) | 0.008521 | 78.48% | 0.2152 | 0.012664 | 0.003704 |
| Full drag | 0.002092 | 73.64% | 0.2636 | 0.014251 | 0.007110 |
| Full lift | −0.000316 | −12.58% | 1.1258 | 0.012173 | 0.002964 |
| Primary lift timing (ms) | 19.863 | 81.29% | 0.1871 | 7.427 | −23.907 |
| Dense lift timing (ms) | 19.149 | 80.73% | 0.1927 | 7.429 | −23.884 |

Why can small layout differences coexist with large refinement effects? Write f = F₁−F₀ and r = R₁−R₀ for the two signed field or signal changes, with a common space-time RMS inner product. Let p and h denote the norms of R₀−F₀ and R₁−F₁. Subtracting these two layout differences gives r−f. Consequently

$$
|p-h|\leq\|r-f\|\leq p+h,\qquad
\cos(r,f)\geq\frac{\|r\|^2+\|f\|^2-(p+h)^2}{2\|r\|\|f\|}.
$$

This is a mathematical deduction about the measured changes. Use identical physical sites across all four layouts for the masked regions to make the discrete norm common. The [two-sided bounds](correction_alignment.csv) give cosines of at least 0.9405 for late wake velocity, 0.9757 for full lift, and 0.9064 for full drag. The two layouts underwent strongly aligned changes. Their mutual agreement hides much of the effect of halving h. Full near-body velocity has a weaker bound of 0.4895 to 0.7680. Late moment changes have opposite projections, with an upper bound of −0.3576. No bound gives the sign or magnitude of error against an unknown continuum solution. Event offsets are outside this argument.

## Numerical cross-checks

- The area discrepancy in any tiled comparison was at most 3.34×10⁻¹⁶ m². Reintegrating parent-to-child bulk errors on exact child mass matrices changed velocity by at most 1.05×10⁻¹⁷ m/s and pressure by at most 5.21×10⁻¹⁸ m²/s².
- On the common denser physical-region rule, full near-body velocity RMS values in matrix order are 0.0147917, 0.0172829, 0.0176831 and 0.0028762 m/s. Late wake values are 0.0042790, 0.0182814, 0.0178939 and 0.0019715 m/s. The largest absolute difference from the primary mask rule across all field windows is below 8.74×10⁻⁶ in the corresponding units. Neither secondary resolution reverses a loose decision. This is a sensitivity test, without a rigorous integration error bound.
- The wake rectangle occupies 16.17% of the fluid area. Its share of the late velocity squared change is approximately 64.2% for F and 64.6% for R, using area times the denser regional RMS squared divided by fluid area times bulk RMS squared. The wake carries substantial discrepancy. A downstream concentration cannot establish the upstream source.
- Full perimeter RMS differences in normal velocity derivative are 8.53, 11.31, 12.25 and 1.44 s⁻¹. Corresponding pressure trace RMS values are 0.00763, 0.00985, 0.01063 and 0.00163 m²/s². Independent Cartesian load integration agrees to roundoff. Large path changes occur in the native wall fields, despite small signed integrated loads.
- The two late dense lift biases change from −0.000507 between parents to +0.0000464 between H1 layouts. F and R path biases are −0.001209 and −0.000656. In F, the viscous contribution alone is −0.001208. In R, −0.001015 viscous and +0.000358 pressure partially cancel. The varying pressure contribution is larger than the varying viscous one on both paths. Centered lift discrepancies are 0.00555 and 0.00487. A constant baseline correction would leave substantial disagreement. See [events and wake signals](PHASE_B_RESULTS.md).

## What the design can identify

Holding the boundary fixed rules out a *change* of physical shape as the cause of these differences. Shared polygon error is still possible. Shared poor angles survive red subdivision. Cell size, wall-normal resolution, separation-region coverage, wake sampling and the numerical propagation of the transient all change together. This study cannot separate them. Outlet reversal is present in all solutions. Late reversal RMS changes on the paths are about 0.000108 and 0.000100 m²/s. No outlet or domain control establishes a causal role. Neither solver success nor the small differences in linear residual eliminate nonlinear approximation, temporal error or interactions between h and the clock.

The earlier F32 time-step comparison gave 0.001415 m/s late wake change. Both spatial path changes here exceed that by more than a factor of twelve. This prioritizes spatial diagnosis. It does not transfer the parent time-step result to H1. Two resolutions give only one refinement increment per path. The independent pair tests layout variability. There is no defensible asymptotic order estimate, Grid Convergence Index or Richardson extrapolation from this design.

## Next measurement

A paired local intervention on H1 with the 32 physical chords fixed offers higher diagnostic value than simultaneously changing time, curvature and cell size. First assess sensitivity to propagation by refining only the downstream wake and leaving the separation mesh unchanged outside a logged conformity transition. If wall changes dominate the residual after that test, isolate the wall and separation region. This ordering is a prospective decision. It is not evidence that targeted refinement is superior. See [costs and decision rules](outstanding_experiments.json).
