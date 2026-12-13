# Native numerical dataset v1

[API](../../src/physgraph/general/dataset.py) · [immutable storage](../../src/physgraph/general/records.py) · [history adapter](../../src/physgraph/general/history.py) · [tests](../../tests/general/test_dataset.py)

The data model is a static mesh and a sequence of exact native coefficient vectors. It accepts different sizes, placements, reference scales, timesteps and cadences. Version 1 covers affine P2/P1, SI units and the incompressible Laplacian problem with a natural pressure datum. A different pressure convention, curved elements or variable integration steps within a series require a separately validated adapter. Discrete clocks can change between series. No learned-model library is required.

## Authoritative records

[Topology schema](schemas/topology.schema.json) · [example topology manifest](evidence/sample_topology.json) · [trajectory schema](schemas/trajectory.schema.json) · [example trajectory manifest](evidence/sample_metadata.json). Public examples contain manifests and a geometric outline. The source fields, histories and topology arrays stay private.

| Directory below a dataset root | Contract and contents |
|---|---|
| `meshes/<mesh_id>` | `native-topology/1`. One `graph.npz` plus the resolved geometry, basis and file manifest |
| `references/<trajectory_id>` | `native-trajectory/1`. Read-only FP64 `fields.npy`, FP64 `clock.npy`, separate `diagnostics.json` and a manifest |
| `checkpoints/<reference_id>/<step>` | `previous-velocity/1`. Exact previous velocity and controller receipt for an archival test. No solver installation pathway |
| `derived/<reference_id>` | `diagnostic-cache/1`. Optional FP32 rows with restart, conservation and training flags false |
| A separate visualization destination | Disposable figures only. Figures and predictions are never part of a reference or restart |

A run records boundary conditions by role, forcing, initial data, density, kinematic viscosity, pressure convention, units, reference scales, force and moment estimator, origin and orthonormal axes. It records the integration method, FP64 precision, code identity, software versions and options. It also records original run ID, immutable source digest and revision, physical mesh binding, ancestry and eligibility. Conditions are descriptions for provenance. The loader does not execute arbitrary PDE expressions.

The physical problem ID combines the physical geometry and physics. The solver ID combines solver metadata and the integration step. The trajectory ID combines problem, approximation, numbered mesh, solver, provenance, recovery chain, first step, output interval and frame count. Each committed manifest includes the sizes and SHA-256 hashes of all members. The external digest of the trajectory manifest is its `reference_id`. The trajectory binds the verified static manifest via `static_id`. The [historical adapter](../../src/physgraph/general/historical.py) also retains the old solver, mesh, DOF and physical keys intact. Neither the new digest nor successful loading upgrades historical eligibility.

## Exact arrays

Let V, E, T, B and F be vertex, edge, triangle, exterior-facet and frame counts. Use zero-based indices.

| Array | Shape | Meaning |
|---|---|---|
| `vertices`, `triangles` | V×2, T×3 | Physical FP64 coordinates and CCW cells |
| `edges`, `arcs`, `arc_to_edge` | E×2, 2E×2, 2E | Sorted undirected pairs, both orientations and parent indices |
| `boundary`, `boundary_tags` | B×2, B | Fluid-left directed exterior and tag per facet |
| `lengths`, `tags`, `normals` | E, E, E×2 | Edge length, role and outward fluid normal. Zero normal on interior edges |
| `velocity_points` | (V+E)×2 | Vertices followed by unique edge midpoints |
| `velocity_cells`, `pressure_cells` | T×6, T×3 | P2 local order 0,1,2,01,12,20 and vertex P1 order |
| `areas`, `vertex_area` | T, V | Positive areas and incident A/3 weights for P1 integration. Use native quadrature for P2 fields |
| `fields.npy` | F×(3V+2E) | Contiguous rows, interleaved velocity components at all V+E sites, followed by V kinematic pressures |
| `clock.npy` | F | Physical seconds, aligned exactly to integration steps |

The [legacy packer and topology builder](../../src/physgraph/foundation/mixed.py) are reused. Case-specific clocks and scales live on the run. Identical mesh IDs with conflicting resolved geometry are refused. When opened, topology, P2 locations, pressure maps, normals and weights are rebuilt and checked. Both directions of an exterior arc use the physical edge's normal. Reversing an arc does not reverse the fluid normal.

## Streaming and integrity

```python
from physgraph.general.dataset import static, export, open_reference

link = static(root, mesh, shape)
# run is a Run. frames yields (integer_step, time_s, u_fp64, p_fp64, metrics).
receipt = export(root, link, run, frames)
series = open_reference(root, **receipt)
u, p = series.frame(0)
times, native_rows = series.interval(7.6, 7.8)  # half-open interval
```

Keep the returned receipt in a trusted, independently protected catalog. A checksum inside the same untrusted directory cannot establish origin. An output interval must be an integer multiple of dt. Each timestamp is the FP64 value of step × dt. A later window can start on an explicitly declared positive integration step. Diagnostics carry the same step and time and a nonempty metric object. Rest starts cannot reuse a parent checkpoint. Continuations and restarts require a parent digest and persistent chain ID.

Publication uses one writer per destination on a POSIX filesystem, a private staging directory on the same volume, file flushes, directory sync and rename. Insufficient disk, missing or extra rows, invalid precision, nonfinite values, off-clock data or an interrupted producer fail before publication. An abandoned staging directory is outside the trusted catalog. Never treat it as complete. The default free-space reserve is 25 billion bytes. The size estimate includes a diagnostics allowance, so check actual capacity for unusually verbose diagnostics. This is a local design with no distributed locking.

Opening verifies hashes and scans all rows once, then uses read-only memory maps for requested frames and interval views. The static graph, clocks and diagnostic list must fit RAM. The reader avoids copying the full field matrix. Many repeated trusted accesses should share an open series. Random I/O measurements in the [storage study](STORAGE_BENCHMARK.md) exclude the first integrity scan.

## Precision and recovery evidence

Twelve contiguous, sealed F32-H1 snapshots from steps 6,048 through 6,400 round-tripped byte for byte, including 55,492 velocity sites and 13,930 pressure DOFs. Regenerating the static bundle reproduced its digest. A separate archival record paired the current state at 8 s with the actual step 6,399 velocity at 7.99875 s, the next BDF2 stage, a required refresh and the sealed origin. A previous **output** would be 32 steps old. Recovery requires the immediately preceding **integration** state. This exercise preserves history evidence without authorizing a restart or deletion.

The [A/B precision audit](../numerical-foundation-phase-a-b/FIELD_REPRESENTATION.md) found that all 800 rounded states violated the weak threshold even after trace repair. The FP32 cache cannot enter the native reader, continuity certification or restart path. Casting rounded data back to FP64 cannot restore provenance. Never admit it as a new native source. Operational qualification and authentic producer seals remain external requirements.
