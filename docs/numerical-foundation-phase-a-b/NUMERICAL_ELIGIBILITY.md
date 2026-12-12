# Output-specific decisions

These are **spatial sensitivity screens** at 1.25 ms on the fixed 32-chord ellipse. Every row stands alone. The [machine decisions](numerical_eligibility.csv) use the worst of the two refinement increments and the refined layout difference, across all declared windows. The [summary](convergence_summary.csv) gives individual windows. Signed load histories use unshifted RMS. Timing is a maximum absolute ordered event offset. The strictly smaller reference limits of 0.003 and 3 ms and loose limits of 0.015 and 12 ms are inclusive. Passing denotes evidence for this numerical test only.

| Output | Status | Limiting observation |
|---|---|---|
| Bulk velocity | QUALIFIED_LOOSE | F late 0.0091745 m/s |
| Wake velocity | FAILED | F late 0.0182840 m/s |
| Near-body velocity | FAILED | R full 0.0176876 m/s |
| Bulk pressure | QUALIFIED_STRICT | F full 0.0027159 m²/s² |
| Wake pressure | QUALIFIED_LOOSE | R full 0.0034246 m²/s² |
| Near-body pressure | QUALIFIED_LOOSE | F full 0.0112962 m²/s² |
| Drag coefficient | QUALIFIED_LOOSE | R full 0.0078902 |
| Lift coefficient | QUALIFIED_LOOSE | F full 0.0120361, layout RMS grew |
| Moment coefficient | QUALIFIED_STRICT | R full 0.0018306 |
| Lift timing | FAILED | R last, 35.9071 ms primary and 35.8836 ms dense |
| Wake timing | INCONCLUSIVE | Window-dependent fits, no frozen acceptance threshold |
| Conservation | QUALIFIED_STRICT | Three integrity limits on all returned FP64 states |
| Native-field supervision | BLOCKED | No admitted multi-geometry, multi-clock label set |
| Query-mesh delivery | FAILED | Earlier Q32/V32 tests failed. H1 delivery NOT_TESTED |

Q32 and V32 corrected drag discrepancies are about 0.044 against a 0.020 representation allowance. Pressure, wall gradients, strong incompressibility and stability after transfer need separate tests. Do not transfer H1 labels to arbitrary user meshes on this evidence. No pressure-component, viscous-component, wall-derivative or reverse-flow limit was inferred. Passing lift RMS cannot override failed lift timing.

## Planning allocation

The provisional absolute allocation 0.015 + 0.020 + 0.015 = 0.050 can organize like-for-like RMS errors with the same reference scales, geometry, measure and time samples. Use m/s for velocity, m²/s² for kinematic pressure, and the declared coefficient scale for each load. A fixed 0.015 can be large compared with this signal. For example the F32-H1 sampled lift minimum has magnitude 0.0264, and the magnitude of its moment is much smaller than 0.015. Even the strict moment decision therefore needs a task-specific scale before engineering use. An allocation in one observable cannot pay for another observable.

Likewise, 12 + 16 + 12 ms can only compose if event identity remains intact throughout. A missing root or an ill-conditioned near-tangency cannot be handled by summing offsets. The 40 ms primary spacing is not evidence of 40 ms timing accuracy. Neither a paired difference nor contractive behavior supplies a true-error upper bound. Representation, learning and final integrated errors remain unqualified. No learning study has been authorized by this numerical screen.
