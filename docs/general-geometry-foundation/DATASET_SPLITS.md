# Whole-trajectory partitions

[Implementation](../../src/physgraph/general/splits.py) · [split schema](schemas/split.schema.json) · [tests](../../tests/general/test_splits.py) · [leakage audit](LEAKAGE_PREVENTION.md)

An allocation unit is a connected group of **trajectories**. All timestamps, intervals, cached precisions, diagnostics and postprocessing products inherit their source partition. Assemble the full identity catalog before looking at response fields. Reserve a protected test set before model selection. No allocation below authorizes the use of labels.

## Identity intake

Use `Identity.from_geometry` for design catalogs. For a loaded native receipt use `Identity.from_reference`. It checks the resolved outline, geometry digest and precision, then copies the reference's trajectory, numbered mesh and recovery chain. Supply the mesh method, a positive ordered resolution index increasing with fineness, and a canonical operating-condition ID. Form the condition ID from the declared physical protocol, fluid properties, forcing, times and boundary values **without** shape, meshing or solver IDs. Review protocols with dimensionless similarity separately. A full physical problem ID includes the body and cannot safely stand for an operating condition.

Supply predecessor, repeat, symmetry and parameter-perturbation group IDs from the study registry when applicable. Retain the same chain through restarts and exported intervals. Retain lineage and parent shape across related variants. The registry must map a mesh to one geometry, method and resolution and each geometry to one family. For arbitrary polyline data, determine whether multiple sources sampled the same original shape before assigning lineage.

```python
from physgraph.general.splits import Identity, manifest, verify_manifest

row = Identity.from_reference(series, shape, method="gmsh-6",
                              resolution=1, condition=physical_protocol_id)
# catalog contains complete rows, including row and other independent groups.
split = manifest(catalog, mode="geometry", seed="study-v1",
                 ratios=(0.6, 0.2, 0.2))
verified = verify_manifest(split, split["split_id"])
```

In actual use store the expected split digest outside the manifest. Pass `assignment={trajectory_id: label, ...}` for a predeclared, matched evaluation. Labels are `train`, `validation` and `test`. Explicit assignments are checked for coverage, leakage and controls. Ratios are design targets and cannot guarantee nonempty partitions in a caller-supplied assignment. Verify the intended counts and operating ranges before locking.

## Evaluation contracts

| Mode | Kept apart | Required relationship to training |
|---|---|---|
| `geometry` | Complete related shape groups | General geometric holdout |
| `within_family` | Complete related shape groups | Every held-out family also occurs in training |
| `outside_family` | Entire families and related shapes | No family crosses partitions |
| `unseen_mesh` | Mesh IDs and run ancestry | Same physical shape, condition, method and resolution. Requires a separate [layout audit](MESH_INDEPENDENCE.md) |
| `condition` | Operating-condition groups | Same geometry and numbered mesh at a different condition |
| `joint` | Both shape groups and condition groups | Neither dimension may cross partitions |
| `resolution` | Resolution levels and mesh IDs | Finer than every matched training level, with a same-method control |
| `method` | Generating methods and mesh IDs | Same shape, condition and resolution under another method |

A diagnostic mesh or condition comparison deliberately shares a physical body. Never pool its metrics with unseen-geometry accuracy. Separate manifests are required for questions with incompatible sharing rules. A connected experimental grid can leave no valid joint holdout. Design disjoint condition blocks before computation or decline that evaluation.

## Allocation and scale

The default allocator sorts rows by trajectory, forms components, ranks large components first, and uses a seeded SHA-256 tie break. Resolution mode ranks by increasing fineness. The first group enters training. Subsequent groups fill the largest remaining target, reserving enough components for empty requested partitions. A final audit rejects invalid controls. This is deterministic and deliberately does not try to optimize every possible assignment. An infeasible automatic result can be replaced by an independently specified, audited assignment.

The pilot planning cap of 36 training, 12 validation and 12 diagnostic test trajectories totals 60. A conditional 300/60/60/60 scenario totals 480, with the last two 60s for distinct within-family and outside-family tests. Keep separate test catalogs using one sealed training roster, and audit their union for overlaps. Plan capacity with [storage scenarios](STORAGE_BENCHMARK.md). Choose actual sizes only after qualification, family coverage and learning-curve evidence. No trajectories were generated for these counts.
