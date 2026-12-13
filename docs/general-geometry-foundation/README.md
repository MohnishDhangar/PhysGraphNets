# PhysGraphNets · General geometry foundation

13 December 2026 · Phase C0 · [Executive summary](EXECUTIVE_SUMMARY.md) · [Reproduce](REPRODUCTION.md) · [Implementation](../../src/physgraph/general) · [Tests](../../tests/general)

**The offline geometry, meshing, mixed-field and dataset controls are operational.** Every new transient CFD qualification remains **NOT_TESTED**. Training remains **BLOCKED**. The [B2 intake record](COMPATIBILITY_WITH_PHASE_B2.md) identifies the reviewed A/B source and explains the missing B2 execution binding.

![Twelve representative outlines with their first fluid cells highlighted](evidence/atlas.png)

## Read the evidence

| Question | Report | Records |
|---|---|---|
| Which shapes and units are supported? | [Geometry specification](GEOMETRY_SPECIFICATION.md) and [validation](GEOMETRY_VALIDATION.md) | [JSON examples](evidence/examples.json) |
| How are independent meshes built and assessed? | [Generation](MESH_GENERATION.md), [quality](MESH_QUALITY.md) and [independence](MESH_INDEPENDENCE.md) | [All cases](evidence/cases.csv), [raw measurements](evidence/meshes.json), [pairs](evidence/comparisons.json) |
| Do the mixed operators preserve the correct problem? | [Manufactured verification](MANUFACTURED_VERIFICATION.md) | [Regression and convergence](evidence/regression.json) |
| How are numerical records represented and separated? | [Dataset specification](DATASET_SPECIFICATION.md), [partitions](DATASET_SPLITS.md) and [leakage](LEAKAGE_PREVENTION.md) | [Schemas](schemas), [sample receipt](evidence/sample_metadata.json), [historical partition witness](evidence/historical_splits.json) |
| What will the data and CPU work cost? | [Storage benchmark](STORAGE_BENCHMARK.md) and [CPU performance](CPU_PERFORMANCE_AUDIT.md) | [I/O and history](evidence/storage.json), [capacity](evidence/capacity.json), [CPU](evidence/cpu.json) |
| How does refinement affect graph design? | [Graph measurements](GRAPH_REPRESENTATION.md) and [project review](FUTURE_ARCHITECTURE_DECISIONS.md) | [All graph records](evidence/graphs.json) |
| What remains conditional? | [Compatibility and intake](COMPATIBILITY_WITH_PHASE_B2.md) and [remaining gates](REMAINING_SCIENTIFIC_GATES.md) | [Source comparison](evidence/compatibility.json), [experiment manifest](evidence/experiment_manifest.json) |

## Status by geometry

Each row covers its complete set of layouts. Import refers to external Gmsh layouts. I, W and R are verified in-memory controls. Quality uses provisional engineering screens. Layout means the A/B pair passed the geometric unseen-mesh screen. Mixed covers space construction and polynomial reconstruction. Manufactured covers the residual, force, moment, trace, flux and permutation checks. The small mixed Stokes solve has its own column and applies only to A. The [case ledger](evidence/cases.csv) separates every stage per layout.

| Geometry | Layouts | Spec | Valid | Mesh | Import | Quality | Layout | Mixed | Manufactured | Stokes A | CFD | Training |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Circle | A B R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Ellipse | A B C D0 D I W R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | BLOCKED |
| Ellipse 28° | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Square | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | BLOCKED |
| Rectangle | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Rectangle 32° | A B C R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Rounded rectangle | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Regular hexagon | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| Concave polygon | A B C I W R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | BLOCKED |
| Asymmetric harmonic | A B D0 D R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |
| NACA 0012 | A B C E R | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | BLOCKED |
| Irregular closed polyline | A B | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | NOT_TESTED | NOT_TESTED | BLOCKED |

All twelve A meshes also passed the [analytical export and weak-balance test](evidence/analytical.json) at two different clocks. Verify the compact package from the repository root with `python docs/general-geometry-foundation/verify.py -v`. The branch contains no private field arrays or solver histories.
