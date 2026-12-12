# Two independently evolved fixed-polygon refinements

**The refined layouts agree much better on event times. Both parent-to-child paths fail.** All four matched refined lift events are inside 12 ms. The two refinement paths each have three events outside 12 ms. Both paths also fail two velocity tests. This is useful evidence of spatial sensitivity and a negative result for broad teacher certification.

## Admission

Both serial N1 jobs started from rest, advanced 6,400 steps of 1.25 ms through t = 8 s and passed complete-chain verification. Each supplied 200 native FP64 histories and 2,001 dense diagnostics. The [run manifest](experiment_manifest.json), [F configuration](F32-H1-resolved.json), [R configuration](R32-H1-resolved.json) and [independent verification](verified.json) bind their inputs and outputs. [Protocol](PHASE_B_EXPERIMENT_PROTOCOL.md) defines windows, signs and scales.

| Returned-state or solver maximum | F32-H1 | R32-H1 |
|---|---:|---:|
| Prescribed trace (m/s) | 0 | 0 |
| Absolute signed flux (m²/s) | 3.89×10⁻¹⁶ | 3.89×10⁻¹⁶ |
| Weak continuity (m/s) | 4.43×10⁻¹⁴ | 4.39×10⁻¹⁴ |
| Outlet reverse flux (m²/s) | 0.0256731 | 0.0256619 |
| Accepted linear residual | 1.00×10⁻¹⁴ | 9.99×10⁻¹⁵ |
| N1 nonlinear residual | 1.18×10⁻⁸ | 1.18×10⁻⁸ |
| Absolute independent coefficient error | 4.89×10⁻¹⁵ | 3.55×10⁻¹⁵ |

The first four rows use returned states. The residuals cover all steps. Independent loads cover every returned state. All probe stencils reproduced the quadratic basis within 3.34×10⁻¹⁶. No algebraic or conservation gate failed. N1 makes one correction. There is no Nstar error estimate for the H1 meshes.

## Measured differences

Each column links to its complete RMS tables, history, extrema, matched events, wall integrals and wake fits. Positive offsets indicate the first named mesh is later. Use m/s for velocity, m²/s² for pressure and dimensionless coefficients. Full means (0,8] and late means [6,8] s. [All quantities, startup and margins](convergence_summary.csv) retain full precision.

| Quantity | [R32−F32](layout.json) | [F32-H1−F32](F.json) | [R32-H1−R32](R.json) | [R32-H1−F32-H1](refined.json) |
|---|---:|---:|---:|---:|
| Full bulk velocity | 0.002977 | 0.006096 | 0.006066 | 0.000796 |
| Late bulk velocity | 0.002454 | 0.009174 | 0.008954 | 0.001004 |
| Full wake velocity | 0.002818 | 0.010426 | 0.010304 | 0.001237 |
| Late wake velocity | 0.004281 | **0.018284** | **0.017893** | 0.001971 |
| Full near-body velocity | 0.014783 | **0.017281** | **0.017688** | 0.002875 |
| Full bulk pressure | 0.001997 | 0.002716 | 0.002688 | 0.000474 |
| Full wake pressure | 0.000693 | 0.003347 | 0.003425 | 0.000394 |
| Full near-body pressure | 0.010858 | 0.011296 | 0.010786 | 0.002336 |
| Full drag | 0.002841 | 0.005815 | 0.007890 | 0.000749 |
| Full lift | 0.002511 | 0.012036 | 0.007101 | 0.002827 |
| Full moment | 0.002208 | 0.000918 | 0.001831 | 0.000534 |
| Worst primary event (ms) | 24.436 | **21.846** | **35.907** | 4.573 |
| Worst dense event (ms) | 23.720 | **20.821** | **35.884** | 4.571 |

All nine prespecified startup quantities were below 0.003 on all four pairs. Full lift is the exception to a general improvement between layouts. Its RMS discrepancy increases 12.58%, though its late-only value decreases from 0.001747 to 0.000484. The largest full refined lift difference is +0.005931 at 4.00 s. Both refined lift minima occur at the 7.04 s sample, −0.026412 and −0.025898. Their maxima occur at 7.96 s, +0.023943 and +0.023594. These extrema use the primary clock.

![Spatial screens](figures/screens.png)

## Events and probes

All eight time series by mesh and clock have four ordered lift roots. The table gives dense times in seconds and signed offsets in milliseconds. [Every event on both clocks](lift_events.csv) includes brackets' slopes, local absolute peaks, force components and all three native transverse values. Brackets, local probe responses and the linearized timing check are also in each pair JSON.

| Direction | F32-H1 | R32-H1 | Parent Δ | F path Δ | R path Δ | Refined Δ | Refined primary Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Falling | 6.147248 | 6.146668 | −23.720 | −20.821 | +2.319 | −0.580 | −0.544 |
| Rising | 6.479050 | 6.477796 | +0.129 | +19.224 | +17.841 | −1.254 | −1.249 |
| Falling | 6.814868 | 6.811119 | −21.361 | −2.984 | +14.628 | −3.750 | −3.738 |
| Rising | 7.380808 | 7.376237 | −21.607 | +18.847 | +35.884 | −4.571 | −4.573 |

The refined lead grows across the four events. At the last F32-H1 root the R32-H1 lift excess is +0.000448, composed of +0.000380 pressure and +0.000068 viscous. The F32-H1 slope there is +0.10017 s⁻¹. The first-order estimate −4.48 ms is close to −4.57 ms. The R path at the last coarse root has a smaller reference slope of +0.07395 s⁻¹. Its linear estimate +49.14 ms differs appreciably from +35.88 ms. The local derivative alone cannot describe a changing waveform.

| Pair | x = 0.35 m | x = 0.50 m | x = 0.70 m |
|---|---:|---:|---:|
| Parent layouts | −23.84 | −25.07 | −22.89 |
| F path | −7.23 | +10.49 | +13.57 |
| R path | +18.76 | +30.09 | +30.22 |
| Refined layouts | −2.45 | −4.40 | −4.43 |

These are fixed-gain fitted delays in ms at y = 0.20 m over [7,7.8] s. The last refined probe spans −7.67 to −2.36 ms across the four dense fixed-gain windows. Local fits on ±80 ms at the final root can differ even in sign, and the F path first probe hits the −120 ms search boundary. These fits do not establish a unique propagation delay. The R path has a residual of 0.0182 m/s even after fitting at x = 0.50 m. Do not time-align fields to decide admission.

![Clocked events](figures/events.png)
![Phase comparison](figures/phase.png)

## Figure index

[Drag, lift and moment](figures/loads.png) · [Pressure and viscous contributions](figures/components.png) · [Transverse histories](figures/probes.png) · [Meshes](MESH_REFINEMENT.md) · [Cost](figures/cost.png)

The common snapshot at 7.16 s is a late-wake visualization. Every panel uses the same physical time and a common scale within the figure. Speed and velocity differences use analytic P2 values. Curl is evaluated inside the owning affine triangle and may jump at element boundaries. Pressure is P1 with the natural datum. White holes are excluded. Numerical scores use quadrature over physical regions, independently of pixel resolution.

[Speed](figures/Speed.png) · [Pressure](figures/Kinematic.png) · [Vorticity](figures/Vorticity.png) · [Velocity errors](figures/wake-Velocity.png) · [Pressure errors](figures/wake-Pressure.png) · [Near-wall velocity](figures/wall-Velocity.png) · [Near-wall pressure](figures/wall-Pressure.png)

![Velocity difference](figures/wake-Velocity.png)
