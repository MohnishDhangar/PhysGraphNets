# PhysGraphNets • Development decision for 2D flow surrogates

12 December 2026 · Research and engineering plan · Numerical implementation and training remain separate decisions

**Proceed with a CPU finite-element teacher and a mesh-native graph surrogate. Hold large-scale training.** The next two expensive runs should measure what happens when both existing ellipse meshes are independently refined at the same 1.25 ms step. This separates spatial uncertainty from the time-step question already investigated. Do not start another solver migration, GPU CFD campaign or bulk dataset run.

The long-term product takes an unfamiliar 2D outline and mesh, predicts transient velocity, pressure and supported loads at specified times, and saves substantial end-to-end time at a declared accuracy. The first release must distinguish supported inputs, meshes requiring refinement and requests that must be declined or routed to numerical CFD. Shape generality and mesh independence require separate evidence.

## Read in decision order

1. [New measurements and the historical evidence ledger](EVIDENCE.md) — what the teacher can support, where precision matters and why lift timing remains open.
2. [Upstream source audit](PROJECT_AUDIT.md) — component decisions, pinned source files, licenses, integration risks and trigger conditions for alternatives.
3. [Scientific execution plan](EXECUTION.md) — refinement matrix, geometry policy, dataset splits, physical constraints and the exact gates for GNN and PIGNN work.
4. [Kaggle, storage and speed plan](OPERATIONS.md) — first jobs, resume rules, spending limits and break-even tests.
5. [Independent replay](REPLAY.md) — reproducible NumPy analysis for the two archived ellipse solutions. The full input archive is required.

## Three results that determined this design

| New check on 400 saved fields | Finding | Choice |
|---|---|---|
| Rebuild quadratic velocity using exact vertex values and linear interpolation | Drag coefficient RMS error 0.03774 and 0.03123 on F32 and R32. F32's first late lift crossing moved by 22.95 ms. | Predict one shared midpoint velocity per edge and pressure at vertices. Retain the quadratic field for loads. |
| Round all mixed coefficients to float32 | Worst lift-event shift below 0.0005 ms. Every frame exceeded the original weak-divergence limit, even after restoring prescribed values. | Keep FP64 authorities. Use FP32 only as a replaceable supervised cache subject to checks. |
| Measure graph distances from the obstacle | The far probe's nearest vertex is 28 edges away on both meshes. Fifteen local rounds reach about 23% of vertices. | Give every node a global summary of the body and fluid. Test the local-only network as a control. |

The analysis concerns two layouts of one ellipse. It does not measure neural accuracy or speed. Existing layout evidence also shows a 24.436 ms lift timing difference against a 12 ms reference screen despite acceptable loose wake RMS. A model could learn an accurate-looking field and inherit incorrect lift timing.

## Decision register

| Choose now | Reason | Reconsider when |
|---|---|---|
| CPU, FP64 Taylor–Hood P2/P1, fitted triangles, native signed diagnostics | Preserves existing discrete verification, pressure and boundary gradients | An equal-accuracy alternative beats the full workload including setup and scoring |
| Strict tagged meshes and offline constrained generation for new outlines | Enables reproducible corner, gap, wall and wake control | A new format passes geometry, tags, DOF and conservation round trips |
| Local graph builder and future small PyTorch implementation | Avoids incompatible framework dependencies and ambiguous mixed indices | A measured bottleneck justifies PyG, checkpointing or a hierarchy |
| MeshGraphNets residual interactions plus global shape information and time conditioning | Direct from-rest prediction fits the known initial state and fixed forcing protocol | A matched rollout wins on full-horizon accuracy, speed and reliability |
| Labels and tests on independently evolved meshes first | Existing query transfer can damage forces even with correct continuity | Exact-field transfer passes on previously unseen layouts |
| Three qualified families for a diagnostic pilot | Separates generalization from memorizing the cylinder while controlling costs | Validation learning curves and sealed geometry tests justify expansion |
| Separate airfoil and sharp-corner qualification | Different stress conventions, trailing-edge and corner sensitivity | Each has independent spatial, temporal and output eligibility evidence |

## Sequence and stop decisions

| Milestone | Deliverable | What it unlocks |
|---|---|---|
| A • Restore and verify | Reviewed teacher version, effective configuration, recovered scores, restart and negative tests | Two new spatial controls |
| B • Resolve the ellipse | Finer F and R, both parent–child comparisons and the fine-pair comparison. Check the candidate clock and smooth geometry separately. | Output-specific teacher eligibility. A failed timing gate withholds timing. |
| C • Qualify the input envelope | Circle, ellipse, rounded rectangles. Start square/rectangle mesh diagnostics in parallel. | A native-field dataset for eligible families. Query delivery still has its own gate. |
| D • Freeze data and cost | Geometry-grouped pilot, mixed-field reconstruction tests, viable measured Kaggle throughput and verified archive recovery | Explicit decision to open a limited supervised experiment |
| E • Demonstrate predictive value | Direct and rollout comparisons against simple controls, 8 s evaluation, residual consistency and timing | Small PIGNN ablations, then larger training only after demonstrated incremental value |
| F • Test as a product | Fresh layouts and outlines, exact-field transfer first, failures and fallback counted, equal-accuracy timing | Limited release with published scope, supported outputs and rejection rules |

**Pilot cap.** Start with 20 independent base outlines across three eligible families and three qualified conditions each, giving 36 training, 12 validation and 12 pilot-test trajectories. Additional numerical controls cost extra. Four hundred eighty primary cases are a conditional ceiling for the next study. The first 60 are sufficient to test the pipeline and learning trend, not to claim universal generalization.

**Speed objective.** Aim for ≥10× inclusive speedup, then measure it on real requests. A 20× inference path with a full solver fallback on 10% of requests delivers only 6.67× under equal-cost assumptions. A single fast neural kernel is insufficient evidence for deployment.

**Publication scope.** This directory contains decisions, sources, measurement results and the replay calculation. No solver, training dependency, weights, private dataset, cloud job or notebook release was added. Proposed thresholds are research screens pending application-specific accuracy requirements.
