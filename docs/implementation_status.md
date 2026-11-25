# Implementation status — 17 November 2026

The project is not publication-ready. Status labels describe separate evidence
levels; successful training does not establish scientific qualification.

Latest recovery evidence: see [investigation](pignn_recovery_20261117.md) and
[measured tables](pignn_recovery_results_20261117.md). The FEM-corrected candidate
passes unchanged n=3 validation and locked holdout gates for all five seeds,
but fails n=5 transfer. The original failed raw-model study remains historical
evidence. Latest completed recovery regression: 554 passed, 10 skipped.

| Deliverable | Current status |
|---|---|
| Existing scalar FEM/PINN | Historical evidence preserved; full regression passed |
| Local supervised GNN | IMPLEMENTED; historical accuracy qualification FAILED |
| Global-square supervised GNN | Historically QUALIFIED only for declared restricted family |
| Scalar weak residual and optional-label trainer | IMPLEMENTED / TESTED; label-free training verified |
| Mesh-general architecture / external ingestion | IMPLEMENTED / TESTED within documented scope; qualification PENDING |
| Multi-geometry instance factory / five-seed communication ablation | IMPLEMENTED / TESTED; declared validation accuracy gates FAILED |
| Fresh final test benchmark / full baseline comparison | PENDING |
| Cylinder reference | Historical spatial/temporal qualification FAILED |
| Learned fluid surrogate | PENDING, reference qualification required |
| GPU performance advantage | PENDING; existing sparse trials not evidence of advantage |
| Viewer / release / manuscript | PENDING |

Initial `python -m pytest -q` on system Python failed: pytest unavailable.
The first installed-environment run terminated with exit 143 before completion;
it is not counted as passed. The bounded sandbox retry also terminated. The
outside-sandbox full regression completed: 526 passed, 10 skipped, 140.01 seconds.
One skip exercises missing FEniCSx; nine require an explicit real GPU run.
The expanded final regression completed after mesh/provenance additions:
**545 passed, 10 skipped in 113.85 seconds**. CI now also runs the physics-only
smoke workflow in the CPU Torch job; hosted CI execution is still pending.

See [measured evidence and reproduction](validation_pignn_20261117.md),
[mathematics and cost limitations](technical_decisions.md), and
[mesh support contract](pignn_mesh_contract.md). The development runs passed
training smoke checks but neither communication candidate passed the declared
five-seed multigeometry validation accuracy criteria. No final test was inspected.

Reproduce the new smoke run with:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python scripts/run_pignn.py --config configs/experiments/pignn_physics_smoke.json
```

`run_pignn.py` writes the resolved config, training manifest/checkpoint,
validation-only metrics and saved learned fields. Reference evaluation follows
checkpoint selection. The smoke criterion is improvement and exact boundaries,
not the historical GNN accuracy gates. No final test set is inspected.

## Mesh-transfer update — 17–18 November 2026

The prior paragraph is a point-in-time status. A fresh locked n=5/n=7 test has
now been run once on five frozen, validation-selected checkpoints. It **FAILED**
the unchanged L²/H¹ gates for all five seeds at both resolutions. Exact boundary
enforcement passed. The geometry-normalized multiresolution candidate improved
validation means over the matched single-resolution candidate but did not
generalize to the fresh test. Do not use that test for further model selection.

The fixed eight-DOF correction is supplemented by sparse residual-controlled
Galerkin V-cycle and multilevel-PCG implementations. Cylinder PCG iterations
were stable at 11/12/14/15 for n=3/4/5/7 while coarse DOFs stayed at 24. The
learned initialization did not demonstrate a matched-accuracy end-to-end
benefit: plain CG took more iterations from the learned field, and the small
multilevel-PCG iteration reduction did not pay for neural inference.

The solver residual diagnostic now uses the stopping-tolerance scale for tiny
right-hand sides. Final regression: **566 passed, 10 skipped in 117.95 seconds**;
mesh convergence was rerun. See [the complete transfer and solver report](pignn_mesh_transfer_recovery_20261117.md)
and the updated [project audit](final_project_audit.md). Source restoration is
implemented in the working tree; clean-checkout reproduction is not marked
complete until the branch commit is available.
