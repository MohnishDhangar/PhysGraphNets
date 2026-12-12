# Which information must survive the move from CFD to a graph?

12 December 2026 · [Decision record](README.md) · [Runnable audit](REPLAY.md)

## New measurements from saved solutions

**Decision. Preserve velocity at every vertex and every edge midpoint. Keep the authoritative solution in FP64. Give each graph access to whole-body information.** These choices follow from three independent checks on the two existing ellipse trajectories. No new CFD solve, learned predictor, GPU experiment or numerical solver change was involved.

### Experiment manifest

- Input `PhysGraphNets_Ellipse_1p25ms_Both_Experiments_Full_2026-12-11.zip`, inner SHA-256 `7ee94921f5f90c821146111fa70cbc5f5a5368f901b84b2830985f5eca247e70`. Fields are in `native/{F32,R32}-1p25ms`. Raw data are excluded from this Git commit. The exact analysis is embedded in [REPLAY.md](REPLAY.md) in this revision. Python 3.12.14, NumPy 2.3.5, CPU. The inspected repository parent is `316252034f11812cc69bbef98fbe22e050cbd70e`. The handoff names `4dac16471fbecb4dafebe60df36580b7ef7b5d85` plus its source snapshot for reproduction.
- Same straight-sided 32-facet ellipse, semi-axes 0.072 and 0.05 m, centered at (0.2, 0.2) in a 2.2 × 0.41 m channel. Its center is 5 mm below the channel midline. Half-sine parabolic inflow from rest, peak centerline speed 1.5 m/s, density 1, viscosity 0.001 m²/s, natural Laplacian conormal outlet. Nominal Re 100 uses the peak bulk speed of 1 and length 0.1. Signed loads use those scales.
- N1 BE/BDF2, step 1.25 ms, 6,400 steps per layout. All 200 primary fields per layout, every 32 steps from 0.04 to 8 s inclusive. The late analysis uses the 51 primary fields from 6 through 8 s. The 400 observations share two related trajectories. They are not 400 independent tests of geometry generalization.
- **Provenance trap.** The bundled F32 `case.json` solver defaults say `dt=0.02`. Its `contract.json` configuration and actual field steps say `0.00125`. The stage runner overrides defaults. Resolve and store the effective clock, compare all field timestamps, seals and run metadata, and reject unresolved disagreement. Inferring a rate from a folder or the default here could give a factor-of-16 error.

### 1. Exact vertex values alone can produce inaccurate loads

For the linear control keep the exact P1 pressure and exact vertex velocities, set each edge velocity to its endpoint average and evaluate the resulting linear function. For the storage control round all P2 velocity and P1 pressure coefficients to float32 and widen to double before evaluation. Geometry stays in double. The former also linearizes the inlet. The load integral below depends only on the body-adjacent coefficients. There was no re-evolution from the changed inlet.

| Layout and operation | Full velocity RMS, m/s | Worst frame, m/s | Drag coefficient RMS | Lift coefficient RMS | Worst late crossing change, ms |
|---|---:|---:|---:|---:|---:|
| F32 linear | 0.0153564 | 0.0226607 | 0.0377444 | 0.00355212 | 22.94715 |
| R32 linear | 0.0158687 | 0.0234891 | 0.0312308 | 0.00112820 | 7.32337 |
| F32 float32 | 1.63543e−8 | 2.29499e−8 | 1.55261e−8 | 2.05263e−8 | 0.0004691 |
| R32 float32 | 1.63484e−8 | 2.27359e−8 | 1.72693e−8 | 1.78641e−8 | 0.0001178 |

Velocity is the square root of the uniform time mean of the **whole fluid area mean** of squared vector error, using a degree-four triangle rule. This measure differs from wake-only scores. Loads integrate `ρ(p n − ν ∂ₙu)` with n pointing out of the fluid, divided by 0.05 N/m. The edge midpoint rule is exact here for affine pressure and the derivative of quadratic velocity on straight edges. Native drag and lift agreed with the archived signed diagnostics within 3.56e−15 across both layouts. This checks the implementation and sign convention on this fixture.

All four late events retained their order ↓ ↑ ↓ ↑. Linear interpolation between successive signed lift samples gives the following shifts relative to each layout's own native trajectory.

| Operation | 1 ↓ | 2 ↑ | 3 ↓ | 4 ↑ |
|---|---:|---:|---:|---:|
| F32 linear, ms | −22.947 | +15.761 | −14.179 | +3.533 |
| R32 linear, ms | −6.855 | +4.778 | −7.323 | +1.428 |

On F32, even the first event alone exceeds the proposed 16 ms representation allocation. The full-window linear drag error exceeds 0.020 on **both** layouts. This rejects the cheap linear reconstruction for the proposed load service. It does not rule out a vertex-based processor with an explicit learned midpoint decoder. Treat sub-microsecond changes as arithmetic sensitivity of an interpolated score, never as the time resolution of the physical flow.

### 2. Near-perfect loads can hide a continuity failure

Independently assemble `dᵢ = ∫ φᵢ div(u)` for the linear pressure basis with the three edge midpoints per triangle, exact for this quadratic integrand. Use `sqrt(Σ dᵢ² / ∫φᵢ)` in the sense of a sum of individually weighted terms, `|Σ dᵢ|` for net flux by the divergence theorem, and maximum absolute change at prescribed velocity coefficients. This last number is relative to the saved prescribed trace. The historical teacher limits are 1e−9, 1e−10 and 1e−12, respectively.

| Layout and representation | Max weak divergence | Max absolute net flux | Max trace change | Frames exceeding each limit, in column order |
|---|---:|---:|---:|---|
| F32 native | 2.08e−14 | 3.72e−16 | 0 | 0 / 0 / 0 |
| R32 native | 2.09e−14 | 2.29e−16 | 0 | 0 / 0 / 0 |
| F32 linear | 0.6300 | 5.19e−3 | 0.02344 | 200 / 200 / 199 |
| R32 linear | 0.6780 | 5.22e−3 | 0.02344 | 200 / 200 / 199 |
| F32 float32 | 1.152e−6 | 1.629e−8 | 5.93e−8 | 200 / 176 / 198 |
| R32 float32 | 1.149e−6 | 1.324e−8 | 5.93e−8 | 200 / 176 / 198 |
| F32 float32 with prescribed trace restored | 1.134e−6 | 7.758e−9 | 0 | 200 / 185 / 0 |
| R32 float32 with prescribed trace restored | 1.133e−6 | 8.187e−9 | 0 | 200 / 190 / 0 |

Simply widening the tensor or overwriting the boundary cannot recover the interior constraint. Preserve the double-precision labels for final evaluation, restarts, reference physics and any strict conservation claim. A reduced cache may supply supervised fields after a round-trip check. Derive residual scales in the actual training precision and report its floor. These data provide no GPU, mixed-precision training or inference performance claim.

### 3. How much of this mesh can receive an obstacle message?

Multi-source breadth-first search starts at all obstacle vertices and travels along undirected triangle edges. Counts include the sources. Probe distances use the nearest vertex to each point at y=0.2 m, not the exact FE evaluation stencil.

| Layout | Vertices / triangles | Reached at 6 / 10 / 15 hops | Hops at x=0.35 / 0.50 / 0.70 m | First outlet / maximum |
|---|---|---|---|---|
| F32 | 3,511 / 6,908 | 298 / 597 / 809 | 6 / 16 / 28 | 39 / 49 |
| R32 | 3,512 / 6,910 | 301 / 601 / 804 | 6 / 15 / 28 | 39 / 49 |

A 15-step local mesh processor can propagate fresh body-node information to only about 23% of vertices in one call. A six-step processor reaches about 8.5%. This bound concerns strictly local updates. Previous flow state, explicit geometry features, repeated rollout and global aggregation change the question. For direct prediction from rest, supply shape information to every vertex, test the same network without that path, then consider multiscale processing only if justified.

## Prior results we should carry forward

These are **historical scores from the named handoffs**. They have different domains, units, references and levels of independence. The new audit above did not rerun their solvers.

| Evidence | What it establishes | Consequence |
|---|---|---|
| [Scalar potential validation](../pignn_potential_validation_20261125.md) | Both scalar objectives passed 0/15 seed–resolution cells even with exact prescribed values. | Keep the identity and held-out checks. Establish supervised CFD performance before adding residual losses. |
| Stage 3 numerical handoff, `QUALIFICATION.md` | Original DFG L32 N1 at 2.5 ms, 1,511 FEATFLOW pairs from 0.445–7.995 s. Fixed-scale drag, lift and pressure-difference discrepancies 0.0962%, 1.4180%, 2.9741%. L16 NGSolve agreement on 1,076 paired steps was below 1e−9 relative in both fields. | Retain these regression controls. Agreement on one discrete problem cannot certify another geometry or its early transient. |
| Same handoff, L16 and R1 Nstar, 5 ms | 401 paired wake samples, lift discrepancy 12.33747%, peak at 6.145 vs 6.170 s. | Require an independent layout even when the boundary matches. R1 here is a DFG mesh. |
| Same handoff, `NACA.md` | Re 1,000, distinct ramp, symmetric stress and force convention. At 8° late mean lift drift 0.00407046 exceeds 0.001. Temporal evidence exists but spatial and steady claims remain open. | Separate airfoil protocol. No static polar or pooling with the channel campaign. |
| Same handoff, `CPU.md` and `PERFORMANCE.md` | Reused wake GMRES component, Xeon 1.422 s vs T4 8.286 s. Level-8 Kaggle one vs two independent one-thread workers delivered 14.21 vs 27.68 scored trajectories/h, medians of three. | Keep CPU CFD. Rebenchmark concurrency on the real job. Component timings do not predict neural training speed. |
| [Teacher investigation](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/PhysGraphNets_CFD_Teacher_Qualification_Findings_2026-12-11) and `PhysGraphNets_Ellipse_Lift_and_Query_Forces_2026-12-11.zip`, `docs/lift/REPORT.md` | E32–F32 lift RMS 0.2027443. Independent integration and weak reactions support a real evolved-field discrepancy. On older 20 ms source fields, wall-weighted correction reduced Q32 drag error 0.34681 → 0.043972 and V32 0.31803 → 0.04386. Both exceed 0.020. All four transfers failed full-window bulk, wake and near-body velocity and near-body pressure. | Use exact-layout supervision first. Keep the wall correction experimental. Re-evaluate on a qualified source before declaring any mesh transfer dependable. |
| Full ellipse packet, `F32-temporal/review/REPORT.md` | F32 late wake velocity RMS fell from 0.0055253 to 0.00141539 m/s as comparisons changed from 5 vs 2.5 to 2.5 vs 1.25 ms. Worst primary lift offset fell from 36.93 to 9.170 ms. | Temporal control is encouraging on F32. There is no justification here for blanket 0.625 ms runs. |
| Same packet, `R32-layout/review/{REPORT.md,tables.md,freeze.json}` | At 1.25 ms, R32–F32 late wake 0.00428115 m/s passes 0.015 and exceeds 0.003. Full near-body velocity 0.01478295 leaves only 0.00021705 m/s at the loose screen. Three of four primary lift offsets exceed 12 ms. Worst −24.436 ms, dense −23.720 ms. Late wake probe leads about 23–25 ms. | Spatial sensitivity still blocks a timing label. Alignment would conceal the failure. Physical application was explicitly unset. |

Stage 3 source for the named records is `PhysGraphNets_Stage3_Numerical_Release_Handoff.zip`. See also the [earlier Stage 3 research release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage-3-research-handoff). None of these comparisons proves continuum convergence, experimental validation or suitability for every user outline.
