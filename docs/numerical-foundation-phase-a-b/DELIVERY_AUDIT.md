# Delivery audit

**The prescribed Phase A investigation and the four-comparison Phase B experiment have run. Three required spatial outputs failed their screens.** The experiment closure does not authorize training. The conditional diagnostic studies and portability checks have their own status below. The [28 decisions](EXECUTIVE_SUMMARY.md) describe the evidence from the original fixed-polygon pair.

## Where each part stands

| Request | Evidence delivered | Limit |
|---|---|---|
| §§2–3, A1 | [Source table](SOURCE_PROVENANCE.md), [16 archive records](source_manifest.json), six roadmap documents at 9837449, Full archive verified | Public receipts and locally recovered code have different evidential strength. Some Git objects require the local historical repository. |
| §§4–5 | [Host and runtime](environment.json), [explicit dependencies](../../configs/environments/fenicsx-linux-64.explicit.txt), [serial costs](COMPUTATIONAL_COST.md) | No new neural, GPU or external solver investigation. |
| §6, A2–A3 | [Equations and loads](NUMERICAL_FORMULATION.md), [configuration resolution](PHASE_A_CONSOLIDATION.md), [effective F](F32-H1-resolved.json) and [R](R32-H1-resolved.json) cases | The 20 ms template is retained as a default. All four trajectories in the spatial matrix use 1.25 ms. |
| A4–A5 | [Regression and mesh demo](REGRESSION_RESULTS.md), [replayed scores](qualification_results.json), [representation audit](replay.txt) | Existing GPU and NGSolve runs are historical evidence. No physical experiment is implied. |
| A6 | [Chronological history](RESTART_AND_RECOVERY.md), [prefix](checkpoint_validation.json), [seal recovery](recovery_rehearsal.json) | Linux recovery exercised. A physical power cut, WSL and hosted session interruption remain untested. |
| A7 | [P2/P1 contract](FIELD_REPRESENTATION.md), [800 returned states](field_export_audit.json) | Exact FP64 export. Every derived FP32 state failed weak continuity, including after trace repair. |
| A8, §9 | [Per-observable decisions](numerical_eligibility.csv), [allocation and units](NUMERICAL_ELIGIBILITY.md) | No blanket teacher or query-mesh qualification. |
| B1–B4 | [Parent hashes, uniform refinements](mesh_manifest.json), [protocol](PHASE_B_EXPERIMENT_PROTOCOL.md) | Same polygon. Curved-geometry bias is unidentified. |
| B5–B6 | [Pilots](pilot.csv), [production](resource_measurements.csv), [verification](verified.json) | Both H1 jobs completed locally from rest. The first interrupted F run lost a wall-time receipt. |
| B7–B10 | [Comparison matrix](PHASE_B_RESULTS.md), [events](lift_events.csv), [all norms and margins](convergence_summary.csv), [interpretation](SPATIAL_CONVERGENCE.md) | Both paths fail wake velocity, near-body velocity and lift timing. No formal order follows. |
| B11 | [Conditional experiments](outstanding_experiments.json), [experimental controls](controls/PROTOCOL.md) | A targeted increment cannot change the original decision. Additional physical hypotheses require separate evidence. |
| §10 | [Geometry evaluation](PHASE_C_RECOMMENDATIONS.md), [three meshes](geometry_fixtures.json) | Only offline import and mixed-space construction tested for new shapes. |
| §11 | [Three parameterized files](../../notebooks/numerical-foundation), [input and recovery guide](KAGGLE_EXECUTION_GUIDE.md) | Local offline Linux execution only. No hosted throughput or reliability claim. |
| §§12–13 | [Storage](storage.json), [19 original figures](figures/), [downstream mesh](controls/mesh-W.png) | Raw histories and package binaries remain private. The 60 and 480 job sizes are estimates. |
| §§14–18 | [Evidence index](README.md), [reproduction](REPRODUCTION.md), [decisions](EXECUTIVE_SUMMARY.md), [risks](REMAINING_RISKS.md) | Committed on the development branch. No merge, notebook release or public dataset. |

## Changes after the first published experiment

1. **Terminal recovery.** An interruption after the last durable block could leave a complete clock with no final seal. The public reader now rejects incomplete and conflicting terminal records. A separate metadata-only continuation recovers the absent seal. Both real trajectories produced the identical original seal without advancing.
2. **Mixed-field export.** The original round-trip test used the internal mixed coefficients. The explicit standalone exporter now binds one topology, a physical clock and full-precision arrays. The separate optional FP32 product is diagnostic only.
3. **Interchange and notebooks.** Stricter group admission, rejection of mixed layouts on single-job runs and an offline rehearsal now cover expanded input folders as well as ZIPs. The old and current checks are recorded in the [original ZIP receipt](notebook_validation_90d2af7.json) and the [expanded-input receipt](notebook_validation.json). Local ZIP restoration also reproduced the full resource table using the [original monitor files](process_receipts.json).
4. **Scientific follow-up.** The common wake response motivates a paired local split. The [control record](controls/PROTOCOL.md) preserves its separate meshes, resource budget and decision rule. It cannot answer a curvature or timestep question.

## How to check the record

The [original experiment manifest](experiment_manifest.json) records the numerical implementation and scorer **as executed**. The [delivery manifest](delivery_manifest.json) pins the later source and three notebook files. The H1 source hashes in both resolved configurations are unchanged. The [compact verifier](verify_delivery.py) independently recomputes the ten field, load and timing decisions from the four score records, including both refinement paths. See [commands](REPRODUCTION.md) for archive verification and full numerical replay. Checksums verify integrity relative to a trusted copy of this branch.
