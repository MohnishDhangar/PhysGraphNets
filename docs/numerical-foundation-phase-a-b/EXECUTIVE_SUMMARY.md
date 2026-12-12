# Scientific verdict

**Phase A consolidation and the prescribed Phase B experiment are complete. Broad numerical qualification failed. Keep training frozen.** Two independent meshes with the same 32 straight ellipse chords were uniformly subdivided, then evolved separately from rest through eight seconds on one local CPU worker. Their worst primary lift offset fell from 24.436 to 4.573 ms. The two parent-to-child changes reached 21.846 and 35.907 ms. Each also exceeded 0.015 m/s in full near-body velocity and late wake velocity. The answers below apply to this experiment.

![Matched phase diagnostics](figures/phase.png)

## Decisions by question

| # | Question | Verdict |
|---:|---|---|
| 1 | Correct teacher identified and consolidated? | **Yes.** The executed 4dac164 snapshot adds observers to one file. The same FP64 N1 mixed step is authoritative for this channel. |
| 2 | Can the previous findings be reproduced? | **Partly.** The native ellipse scores, earlier clock and transfer checks, representation audit and public DFG controls reproduced. GPU and independent NGSolve results remain historical receipts. |
| 3 | Numerical equivalence preserved? | **Verified within tested scope.** The F32 step 32 and 64 states matched exactly. Archived scores matched. Full re-evolution of the historical parents was unnecessary. |
| 4 | Reliable checkpoint recovery? | **Yes on tested Linux.** Split tests, actual interruption, immutable ancestry checks and a clean runtime step-96 resume passed. WSL, a physical power cut and Kaggle remain NOT_TESTED. |
| 5 | Force calculations independently verified? | **Yes for the specified conormal.** Cartesian reconstruction, pressure and gradient patch tests and nonzero torque agree. Physical accuracy against an independent ellipse experiment remains open. |
| 6 | Geometry preserved? | **Yes.** Exact shared midpoints, inherited oriented segments and tags, unchanged areas and lengths within the declared tolerances. |
| 7 | Does layout agreement improve? | **Generally yes.** Largest timing error fell 81.29%. Full lift RMS instead increased 12.58%. |
| 8 | Is lift timing resolved? | **FAILED overall.** Both H1 clocks meet 12 ms between layouts. Both paths fail. |
| 9 | Is near-body velocity resolved? | **FAILED overall.** H1 pair 0.002875 m/s, paths 0.017281 and 0.017688 m/s. |
| 10 | Is pressure converged for the application? | **INCONCLUSIVE.** Bulk pressure passes strict spatial checks. Wake and near-body pressure pass loose checks. No application target or independent truth was supplied. |
| 11 | Are wake dynamics layout-insensitive? | **Insufficient.** Smaller H1 offsets coexist with late wake changes of 0.018284 and 0.017893 m/s. Probe timing has no frozen pass threshold. |
| 12 | Best measured accuracy per cost? | **INCONCLUSIVE.** Parents are cheaper. H1 is more repeatable for most measures. A common true accuracy or application loss is missing. |
| 13 | Is original F32 suitable for training? | **BLOCKED.** Retain as an inexpensive numerical control. Its passing spatial outputs are research candidates only. |
| 14 | Is H1 required for authoritative generation? | **INCONCLUSIVE.** Prefer retaining both H1 witnesses. Necessity and sufficiency of that resolution are unproven. |
| 15 | Can 2.5 ms be selected? | **NOT_TESTED on H1.** F32 met the loose clock screen, including 9.170 ms primary timing. That does not transfer across meshes. |
| 16 | Is a smaller timestep necessary? | **No current justification.** The largest spatial changes outweigh the measured F32 timestep response. Retain 1.25 ms during spatial diagnosis. |
| 17 | Is further boundary refinement needed? | **INCONCLUSIVE.** Chord subdivision did not change the physical boundary. Curvature bias is unidentified. |
| 18 | Must a true 64-facet geometry be qualified? | **Separate study needed for a curved-ellipse claim.** A genuine 64-point resampling is a useful control. Its sufficiency is NOT_TESTED. |
| 19 | Is targeted refinement preferable? | **NOT_TESTED.** Both [wake meshes](controls/PROTOCOL.md) passed geometric checks. Pilot admission was BLOCKED by available memory. Cost superiority requires a paired pilot and solve. |
| 20 | What can be supervised? | **None cleared for training.** Bulk pressure and moment are strict spatial candidates. Bulk velocity, regional pressures, drag and lift RMS are loose candidates. |
| 21 | What remains unsuitable? | **Failed or unresolved.** Wake and near-body velocity, lift timing, wake timing, unqualified deliveries and unrestricted geometry outputs. |
| 22 | Arbitrary query transfer? | **FAILED.** Q32 and V32 drag remain near 0.044 versus 0.020. H1 delivery is NOT_TESTED. |
| 23 | Production cost per accepted trajectory? | **56.08 and 58.72 min in accepted H1 blocks.** R wall 59.57 min including repeated setup. F wall incomplete. There is no all-output accepted trajectory. |
| 24 | Storage for a pilot? | **Estimate 21.88 GB for 60** at the larger H1 checkpoint footprint, 32.09 GB with the stated controls and failure reserve. 480 with reserves would take 246.50 GB before backup. |
| 25 | Dominant risk? | **Shared numerical error can survive layout agreement.** Unqualified remeshing adds a separate delivery risk. |
| 26 | Can Phase C start? | **Mesh and import work only.** Three offline geometry fixtures passed. Hold broad CFD qualification until output requirements and spatial controls are resolved. |
| 27 | Can limited supervised learning start? | **No.** The freeze remains in effect. There is no independently qualified multi-geometry label set. |
| 28 | What evidence is still needed? | **Controlled spatial and clock witnesses, boundary checks, application limits, multiple independent geometries and layouts, tested delivery and fallback, blind splits and matched-accuracy end-to-end timing.** |

## Basis for the decision

[Provenance](SOURCE_PROVENANCE.md) · [Numerical method](NUMERICAL_FORMULATION.md) · [Archived scores](PHASE_A_CONSOLIDATION.md) · [New measurements](PHASE_B_RESULTS.md) · [Shared-change analysis](SPATIAL_CONVERGENCE.md) · [Eligibility](NUMERICAL_ELIGIBILITY.md) · [Cost](COMPUTATIONAL_COST.md) · [Proposed controls](outstanding_experiments.json)

The terms strict and loose describe numerical research screens in physical or coefficient units. They do not set validated engineering tolerances. No learned prediction, arbitrary user-mesh guarantee, steady airfoil qualification or acceleration result follows.
