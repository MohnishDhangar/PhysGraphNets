# Phase B2 compatibility and intake

**Execution binding remains UNVERIFIED.** The requested `research/phase-b2-numerical-campaign` branch was absent from the local worktrees, refs and the authenticated GitHub branch inventory on 13 December 2026. A fetch and the local GitHub CLI confirmed the A/B and roadmap heads among 13 remote branches before publication. No independently attributable B2 execution manifest was located. The solver, input package, exact Kaggle revision and scoring contract actually used by B2 cannot be identified from these facts. No B2 result is inferred.

## Known identities

| Evidence | Verified binding |
|---|---|
| Phase C branch | `development/general-geometry-foundation`, a separate worktree descended directly from the [reviewed A/B delivery](https://github.com/MohnishDhangar/PhysGraphNets/commit/cb5828d83f6eac927233017adc4b6a78286c1b4f) |
| A/B delivery checkout | `cb5828d83f6eac927233017adc4b6a78286c1b4f` |
| A/B experiment implementation | `41cbc1e508c1dc9ecbb5ed14201459c5b133fe64` in the [executed experiment record](../numerical-foundation-phase-a-b/experiment_manifest.json) |
| Historical resolved source base | `2ed96646b8368691fa0c6854c8cc6af965ff3f52` in [F32-H1](../numerical-foundation-phase-a-b/F32-H1-resolved.json) and [R32-H1](../numerical-foundation-phase-a-b/R32-H1-resolved.json) |
| A/B runtime source map | `98794cc635deb7949fa896154e193a37a8876eb2a0a30f9e0f5045875d611aa4` over the shared map of 95 files |
| A/B notebook study digest | `3ee523fe1e45f8e5907d71687b971ebcc13e6eddebb3c763e4acc0c0737fe18b` from [notebook validation](../numerical-foundation-phase-a-b/notebook_validation.json) |
| Roadmap reviewed separately | [9837449e64960faef480147aaae8e70173d0295d](https://github.com/MohnishDhangar/PhysGraphNets/tree/9837449e64960faef480147aaae8e70173d0295d/docs/roadmap-2d) |
| C0 mesh, graph, CPU and storage measurements | [23ee0fd97e5f6d607e512e0c876c1b5016a7daf3](https://github.com/MohnishDhangar/PhysGraphNets/commit/23ee0fd97e5f6d607e512e0c876c1b5016a7daf3) |
| Additional analytical export controls and final regressions | [d7a026b584023a6b6146846f3bbee62014b68bd5](https://github.com/MohnishDhangar/PhysGraphNets/commit/d7a026b584023a6b6146846f3bbee62014b68bd5) |

[Read-only inventory](evidence/compatibility.json) · [comparison code](../../src/physgraph/general/compatibility.py) · [historical provenance](../numerical-foundation-phase-a-b/SOURCE_PROVENANCE.md).

Only files under `src/physgraph/general`, `tests/general` and this documentation directory are added. The 95 original runtime file hashes and 47 delivery pins, including the three notebooks, matched. The historical verifier also reproduced the ten spatial decisions and all 79 listed document checksums matched. The worktree has its own ignored experiment output. Historical files were read for verification. No campaign branch, Kaggle execution package, private output or previous release was edited. Fresh C0 scripts import A/B interfaces in one direction. No historical module imports C0.

## Intake proposal when the campaign is available

1. **Preserve the incoming evidence.** Keep the original package and results immutable in a separate intake area. Inventory source and notebook digests, run IDs, input meshes, solver configuration, environment, command, checkpoint links, terminal seals, scoring program and protocol. Keep private arrays out of Git. Record missing or conflicting metadata as an intake failure.
2. **Identify the executed revision.** Require the full commit from the actual job or packaged source manifest, with the bundled source hashes, local changes if any and study signature. A branch head alone is insufficient. Fetch the advertised ref and compare the supplied full commit with `python -m physgraph.general compatibility outputs/intake.json --campaign "$REVISION"`. The utility inventories changes to the known A/B paths. Inspect additions and B2-specific contracts separately. It intentionally never certifies execution from a diff.
3. **Verify before adaptation.** In the independent campaign environment, check the complete chronological chain, solver history, source, clocks, mesh, element order, native DOF order, BCs, pressure datum, reference scales and signed loads. Reproduce decisions with the frozen campaign scorer and its original tolerances. Do not transfer historical thresholds to a new protocol by default.
4. **Register new records without overwriting earlier ones.** Use an explicit adapter from the actual B2 schema. Derive the physical and approximation IDs, retain all legacy IDs and bind every numbered mesh, solver, timestep, cadence and recovery lineage. Rebuild topology and diagnostics, and compare native FP64 coefficients bytewise. If an analytical description is unavailable, keep the observed polygon. Unknown datum or basis blocks conversion.
5. **Keep decisions output-specific.** Retain both refinement paths and the independent comparison, time and nonlinear controls, exact windows and ordered event identities. Use common-fluid FE quadrature on declared clocks. Preserve failed comparisons, exclusions, incomplete runs and unshifted scores. Recompute quality, wall-cell sharing, reach, storage and cost for each candidate configuration. C0's `W` means local vertex motion and has no connection to the historical [downstream W experiment](../numerical-foundation-phase-a-b/controls/PROTOCOL.md).
6. **Independent decision.** If a candidate meets its declared screens, submit only that configuration and those outputs for review. If the evidence conflicts, keep the failed or inconclusive status and identify a discriminating control. If B2 changes the preferred mesh, timestep or nonlinear arm, create new numerical identities and rerun the bounded checks. Keep all prior evidence and release policies unchanged until explicit review. No automatic training transition exists.

The missing B2 binding is an outstanding provenance dependency. Actual B2 package compatibility and numerical qualification remain open.
