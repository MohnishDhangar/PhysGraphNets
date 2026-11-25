# Pre-showcase solver and data evidence

The existing qualified CPU cavity and scalar results remain historical evidence. The streamed DFG runner and paired-cavity learning comparison were implemented on `research/flow-solver-deliverables`. The pre-showcase gates remain open for full DFG wake refinement and learned flow generalization. [Scope and methods](../pre_showcase_deliverables.md)

## DFG cylinder

The archive audit at `260a23c` reproduced the original finest-pair discrepancy. It left the historical acceptance and artifacts intact.

| Comparison | Drag RMS | Lift RMS | Signed pressure-difference RMS | Lift squared error after 4 s |
|---|---:|---:|---:|---:|
| Spatial, level 8 to 16 at dt .005 | 0.378% | 18.973% | 14.635% | 99.98% |
| Temporal, dt .01 to .005 at level 16 | 0.156% | 14.917% | 4.252% | 99.98% |

The temporal final pressure summary also failed the historical 3% criterion. The windows indicate that an especially short startup pilot does not measure the region in which the lift history is most sensitive. The audit attributes error in time and does not establish a unique cause of the discrepancy.

The clean level-32 two-step MUMPS startup pilot at `260a23c` had 28,285 vertices and 55,252 triangles. Discrete tests passed. It took 40.49 s inside the solver and 44.15 s wall time including meshing, storage, and diagnostics. A ten-step preliminary cost sample ran while unrelated source files were changing and consequently failed the source-unchanged guard. Its 118.12 s solver time is indicative only. If these rates persisted, the single 3,200-step local trajectory would take roughly 10.5–18 hours. These are startup extrapolations, separate from the total five-run cost and the independent computation. The full level 8/16/32 streamed qualification schedule is frozen in its own checksummed file. It remains unexecuted.

The resumed 3-step level-2 smoke at `5cd23c0` verified three committed segments, preserved the first velocity projection and pressure timestamps, and matched an independently evolved FEniCSx trajectory. The maximum differences were 6.90e-15 in velocity and 3.66e-15 in pressure. It has published status `not_assessed`. The existing regression also compares streamed and ordinary short-run force, flux and pressure histories exactly.

## Paired thermal-flow data and model results

The paired dataset has eight training and four development physical identities, six solved times per identity, and disjoint whole-instance splits. The development set contains two cases at the seen 4→8 mesh pair and two at the unseen 8→16 pair. Files contain native P2 velocity and P1 temperature and pressure, with separately defined pressure availability. The development manifests have every seed, case, and time row.

The table is the mean of per-seed, per-identity error ratios, relative to the matched interpolation control. Ratios below 1 indicate improvement. Projected rows use the same projection for the interpolation control. No training was repeated for the correction diagnostic.

| Method | Mesh pair | Velocity L² | Pressure L² | Temperature L² | Full gate cells |
|---|---|---:|---:|---:|---:|
| Single level | 4→8 | .616 | .678 | .525 | 0/6 |
| Two level | 4→8 | .481 | .458 | .502 | 0/6 |
| Single level | 8→16 | 3.869 | 2.273 | 2.978 | 0/6 |
| Two level | 8→16 | 4.305 | 2.414 | 2.985 | 0/6 |
| Single level, projected | 4→8 | .561 | .678 | .525 | 6/6 |
| Two level, projected | 4→8 | .438 | .458 | .502 | 6/6 |
| Single level, projected | 8→16 | 3.550 | 2.273 | 2.978 | 0/6 |
| Two level, projected | 8→16 | 3.736 | 2.414 | 2.985 | 0/6 |
| Single level, scaled and projected | 8→16 | .859 | .974 | .661 | 2/6 |
| Two level, scaled and projected | 8→16 | .839 | .953 | .655 | 4/6 |

Mesh scaling does not alter the 4→8 corrections. All matched projected cases passed continuity. The maximum weak-divergence residual over all projected models was 5.09e-15. In the best scheme, seed 1 had unseen-mesh pressure ratios of 1.096 and 1.023. The other seeds passed both cases. Mean hot-wall Nusselt error for the best corrected unseen-mesh method was .468 times the projected interpolation error. Both experiments retain `development_failed`. This is a coarse-conditioned supervised result. A solver-backed coarse trajectory contributes to every prediction.

The original study took 55.77 s and used 254,160 KiB peak process RSS. Dataset generation took 7.73 s. The two-level model had 4,484 parameters versus 2,776 for the single-level model. The matched projection setup took 0.114 s across the four development cases, and the correction study took 3.36 s. CPU forward timings are logged. They do not establish a matched end-to-end speed advantage.

## Reproduction

Run from the research checkout with fresh outputs. The correction command is pinned to the previously recorded original manifest and checkpoints in `outputs/cavity_learning_20261125`. The initial comparison was run at `260a23c`; the correction and resumed smoke ran at `5cd23c0`.

```bash
ROOT=/home/mohnish/Projects/PhysGraphNN
PY="$ROOT/.fenicsx-env/bin/python"
BASE="$ROOT/.pignn-venv/bin/python"
export PYTHONPATH=src UCX_TLS=self OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-pre-showcase.XXXXXX)"

"$PY" scripts/audit_cylinder_refinement.py --archive "$ROOT/outputs/cylinder_full_qualification_20261112" \
  --output outputs/dfg_refinement_audit_NEW/manifest.json
"$PY" scripts/run_cylinder_flow.py --level 32 --dt .0025 --final-time .005 --linear-backend mumps \
  --output outputs/dfg_fine_clean_pilot_NEW
"$PY" scripts/run_cylinder_flow.py --level 2 --dt .02 --final-time .02 --chunk-steps 1 \
  --output outputs/dfg_streamed_smoke_NEW
"$PY" scripts/run_cylinder_flow.py --level 2 --dt .02 --final-time .06 --chunk-steps 1 --resume --fenicsx \
  --output outputs/dfg_streamed_smoke_NEW
"$PY" scripts/run_cavity_learning.py --config configs/experiments/cavity_learning.json \
  --output outputs/cavity_learning_NEW
"$PY" scripts/run_cavity_repair.py --config configs/experiments/cavity_learning_correction.json \
  --prior outputs/cavity_learning_20261125 --output outputs/cavity_correction_NEW
"$PY" -m pytest -q -rs
"$BASE" -m pytest -q -rs tests/test_mesh.py tests/test_elliptic.py tests/test_poisson.py tests/test_io.py \
  tests/test_mesh_import.py::test_roundtrip_orientation_materials_and_reference_patch \
  tests/test_mesh_import.py::test_gmsh_noncontiguous_ids_and_tags tests/test_thermal.py \
  tests/test_boussinesq.py tests/test_cavity.py tests/test_flow_solver_deliverables.py tests/test_velocity_projection.py
"$PY" scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/pre_showcase_scalar_convergence_NEW
```

The original learning archive passed all 20 indexed checksums. Its manifest digest is `963f9b94f0eb715d1b3f3148f3e206d3f575b1022c2d41696a866b01bc9ff412`. The correction manifest digest is `e4f75db397d4070eb802d0cecdd9266d0b18a2f00ae1a8769c27163b1f30f8b9`. All scientific runs used one OpenMP/OpenBLAS thread with Python 3.12.13. The GPU and optional-dependency checks retain their original policies.

The final full suite returned **638 passed and 10 expected skips in 148.78 s**. The skips are one absent-dependency-branch test in the installed FEniCSx environment and nine explicit real-GPU checks. The no-Torch base subset returned **60 passed and 10 skipped** (nine FEniCSx cases and one Torch case). The existing sine demo returned relative L² .04221224/.01075142/.00270066 and H¹ .19437753/.09792576/.04905618 at n=8/16/32.

The full DFG candidate uses `scripts/qualify_cylinder_flow.py --config configs/experiments/cylinder_flow_fine_streamed.json --output outputs/dfg_fine_streamed_NEW` in the same environment. An interrupted local study resumes by adding `--resume` and keeping the same config, source revision, backend, thread settings and output directory. Its expected wall time requires a separate long CPU allocation. The two learned pressure failures require a better pressure correction or resolution-aware training and a fresh evaluation before making a transfer claim.
