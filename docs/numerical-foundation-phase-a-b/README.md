# Numerical foundation A and B

**Complete experiment, mixed numerical outcome.** Refinement reduced the independent layouts' worst lift timing discrepancy from 24.44 to 4.57 ms. The individual paths still moved by up to 35.91 ms. Both exceeded the loose near-body and late wake velocity limits. Retain the FP64 teacher and all four layouts. Hold supervised learning and arbitrary query-mesh delivery.

Start with the [delivery audit](DELIVERY_AUDIT.md), [28 decisions](EXECUTIVE_SUMMARY.md), [four-way results](PHASE_B_RESULTS.md) and [output eligibility](NUMERICAL_ELIGIBILITY.md). The two H1 trajectories were executed locally on CPU. No cloud hardware or neural acceleration is claimed.

![Measured comparisons relative to the loose screen](figures/screens.png)

The [compact verifier](verify_delivery.py) checks source identity, resolved clocks and output decisions with only the Python standard library and Git. See [reproduction](REPRODUCTION.md) for the commands.

## Research record

| Topic | Reading | Evidence |
|---|---|---|
| Source and teacher | [Provenance](SOURCE_PROVENANCE.md), [equations](NUMERICAL_FORMULATION.md) | [Intake](source_manifest.json), [environment](environment.json) |
| Historical controls | [Consolidation](PHASE_A_CONSOLIDATION.md), [regression](REGRESSION_RESULTS.md) | [DFG](dfg.csv), [earlier clocks](earlier.json), [transfer](historical_transfer.json), [Full replay](qualification_results.json), [tests](regression.json) |
| Delivery review | [Scope and remaining work](DELIVERY_AUDIT.md), [conditional controls](controls/PROTOCOL.md) | [Code pins](delivery_manifest.json), [field export](field_export_audit.json), [completion recovery](recovery_rehearsal.json) |
| Native fields | [Representation](FIELD_REPRESENTATION.md), [recovery](RESTART_AND_RECOVERY.md) | [Graph and precision audit](replay.txt), [prefix witness](checkpoint_validation.json) |
| Fixed geometry | [Refinement and figures](MESH_REFINEMENT.md) | [Mesh identifiers, maps and quality](mesh_manifest.json) |
| Phase B controls | [Protocol](PHASE_B_EXPERIMENT_PROTOCOL.md), [original freeze](qualification_protocol.json) | [Run manifest](experiment_manifest.json), [F configuration](F32-H1-resolved.json), [R configuration](R32-H1-resolved.json), [checks](verified.json) |
| Comparisons | [Results and figure index](PHASE_B_RESULTS.md), [convergence](SPATIAL_CONVERGENCE.md) | [All metrics](convergence_summary.csv), [alignment](correction_alignment.csv), [matched events](lift_events.csv), [decisions](numerical_eligibility.csv) |
| Resources | [Cost and storage](COMPUTATIONAL_COST.md) | [Pilot](pilot.csv), [production](resource_measurements.csv), [bytes and private ZIP digests](storage.json) |
| Operations | [Reproduction](REPRODUCTION.md), [Kaggle instructions](KAGGLE_EXECUTION_GUIDE.md) | [Notebooks](../../notebooks/numerical-foundation), [notebook checks](notebook_validation.json), [checksums](SHA256SUMS) |
| Next steps | [Risks and decisions](REMAINING_RISKS.md), [Phase C](PHASE_C_RECOMMENDATIONS.md) | [Geometry fixtures](geometry_fixtures.json), [conditional follow-ups](outstanding_experiments.json) |

[Implementation](../../src/physgraph/foundation) · [Teacher](../../src/physgraph/teacher) · [Finite elements](../../src/physgraph/fem) · [Tests](../../tests/test_foundation.py) · [Plotting](../../src/physgraph/visualization/foundation.py) · [Configurations](../../configs/teacher) · [All 19 figures](figures/)

## Completion checklist

- [x] Read the six roadmap documents at 9837449 and audit the working and executed source trees.
- [x] Verify the exact Full archive. Retain scientific worktrees and restore the executed CPU dependency path.
- [x] Resolve effective clocks, replay controls, test native representation and restart at an integration-step boundary.
- [x] Validate the two fixed-polygon refinements and independent manufactured witnesses.
- [x] Pilot serially, retain both prefixes, complete both full trajectories and verify their immutable chains.
- [x] Complete and score all four physical-time pairs and issue independent output decisions.
- [x] Exercise offline geometry import, test repository regressions, publish compact inputs, plots, results and instructions.
- [ ] Resolve the failed spatial outputs and the separate geometry, clock, delivery and application questions before training.

The private raw histories are deliberately excluded from version control. [Reproduction](REPRODUCTION.md) names the archive, digest and commands. Checkout paths are relative to this branch. The top-level project installation alone does not include the compiled CPU reference runtime.
