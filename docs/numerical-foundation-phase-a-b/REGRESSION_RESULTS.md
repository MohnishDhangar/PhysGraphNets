# Regression evidence

The serial [environment](environment.json) ran the repository suite from the root with src on PYTHONPATH. The numerical checkout for the delivery audit was 0e90254. The original 3fc4177 run had 610 passes and the same ten skips. The two convergence demonstrations produced identical numerical records.

| Command | Observed outcome |
|---|---|
| `python -m pytest -q` | Exit 0. 628 passed, 0 failed, 10 skipped in 133.48 s |
| `python scripts/mesh_convergence.py --sizes 8 16 32` | Exit 0. All three rows present |
| Historical benchmark and release adjudication | Both CSV comparisons byte identical |
| Full score replay | All 66 archived RMS comparisons matched exactly |
| Notebook structure | Three nbformat 4 validations and all code cell parses passed |

One missing-dependency branch was skipped because FEniCSx was present. Eight ROCm flow tests and one ROCm refactor test require explicit physical GPU execution. No GPU investigation or neural experiment was launched. [Exact skip records and demo data](regression.json) give the scope.

| Sine control intervals per side | Triangles | Relative L² | Relative H¹ seminorm | Relative residual |
|---|---:|---:|---:|---:|
| 8 | 128 | 0.0422122 | 0.194378 | 1.52×10⁻¹⁵ |
| 16 | 512 | 0.0107514 | 0.0979258 | 6.78×10⁻¹⁵ |
| 32 | 2,048 | 0.00270066 | 0.0490562 | 3.07×10⁻¹⁴ |

The expected decreases on this scalar manufactured control do not determine an ellipse convergence order.

[Foundation tests](../../tests/test_foundation.py) extend the restored channel, traction, nonlinear wake, data delivery and Stage 3 tests. They exercise cell orientation, topology, group direction, layout and number changes, native permutations, exact polynomial sampling, rejection inside solids, pressure and wall derivatives, nonzero signed torque, mixed packing, clock and DOF conflicts, continuous versus split history, corrupted and conflicting prefixes, ordered event failures, cross-layout overlay, nested mass, physical masks and curl. The rotation check uses u = a(−y,x) relative to the center. Its integrated viscous moment is 2aρν times the polygon area before normalization.

The two actual restarted F32 states agreed exactly with the archival arrays. [Trajectory verification](verified.json) is a stronger coverage check for the large layouts than a manufactured fixture alone. The first production interruption and early mesher parser failure are documented in [recovery](RESTART_AND_RECOVERY.md) and [geometry](PHASE_C_RECOMMENDATIONS.md). No threshold was relaxed.

The [original ZIP launcher checks](notebook_validation_90d2af7.json) confirmed exact current and previous velocity and pressure archive bytes after a separate step-96 continuation. The isolated scoring runtime reproduced the full four-way comparison, including both decision CSVs, with only the recorded process memory varying between the four pair reports. The first ad hoc assertion attempted arithmetic on a checksum string after a successful solve. Direct byte and typed-array comparison passed on its existing output. The local MPI stack logged network-interface discovery warnings inside the restricted environment. Single-rank solves and the isolated CPU checks completed. These results do not demonstrate multi-rank or hosted-platform support.

The subsequent tests exercise [completion recovery](../../tests/test_foundation_recovery.py), [coefficient export](../../tests/test_foundation_export.py), transition-cell quality and ambiguous group rejection. One mock seal test supplied a 32-step chain where the immutable worker requires 6,400. The corrected test supplies all 200 block identities. Two small body-region meshes failed the original side ratio limit. The conforming closure now subdivides poor transition cells fully. Both test meshes pass under the original limit. See the [control protocol](controls/PROTOCOL.md) for measured ratios. The three Gmsh fixtures were regenerated using an absolute path to a separate mesher and matched geometry_fixtures.json byte for byte.

At 0e90254 the [expanded-input rehearsal](notebook_validation.json) exercised all three current launchers on Linux. The 64-step validation, exact zero-step seal recovery and all four comparisons passed. Both decision CSVs and the verification JSON were byte-identical to production. The complete score objects agreed except for measured process memory. All three notebook schemas and six code cells passed separate nbformat and AST validation. The [compact verifier](verify_delivery.py) independently recalculated the ten screened field, load and timing decisions from these published numerical records.

The local ZIP restoration test started with a scratch work root, prepared mesh directories and the four private ZIPs. An initial attempt found a missing parent directory in the temporary staging area. After adding the two staging parents, all four manifests passed. A duplicate restoration was rejected. Verification recovered both original tips, 200 frames and 2,001 dense samples per job. The [15 supervisor measurements](process_receipts.json) let the local reporter regenerate [resource_measurements.csv](resource_measurements.csv) byte for byte. No CFD was rerun.
