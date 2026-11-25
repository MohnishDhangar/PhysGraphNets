# Scalar PIGNN implementation evidence — 16–17 November 2026

Status: IMPLEMENTED / TESTED for the scoped scalar pipeline. Broader scientific
qualification remains PENDING; multigeometry validation accuracy FAILED.
Historical local-GNN failure, restricted global-square success and cylinder
refinement failure are preserved without threshold or report modifications.

## Mathematical and implementation checks

Independent Torch element assembly implements the P1 weak diffusion/reaction
residual with variable coefficients, source, outward conormal Neumann flux and
exact nonzero Dirichlet elimination. Energy and lumped-mass dual norms use
physical quadrature scaling; see `technical_decisions.md`. The energy norm is
an expensive correctness baseline with a 1024-free-DOF dense factorization limit.
There is no claimed computational advantage over FEM.

Executed tests cover element/residual autograd gradcheck, independent finite
differences, variable coefficients, polynomial patch recovery, mixed/non-affine
boundaries, annular hole normals, mesh refinement, exact energy-error identity,
coefficient rescaling, independent SciPy residual parity, permutation, graph
isolation and exact checkpoint resume for all three training modes. A protected
sample raises if a physics trainer reads a label; independent FEM calls are
also forbidden during that test. Label-free nodal optimization recovers the
independent FEM solution. The new architecture has scalar/vector boundary and
permutation tests; vector heads do not constitute a fluid PDE implementation.

The baseline system Python lacked pytest. Sandbox suite runs terminated at the
FEniCSx integration stage and are not counted as passed. The outside-sandbox
full suite completed with **526 passed, 10 skipped in 140.01 seconds** before
the additional mesh/factory/provenance tests. The final expanded suite completed:
**545 passed, 10 skipped in 113.85 seconds**. Most recent focused checks:
**36 passed in 4.37 seconds**. These tests ran in the installed environment;
hosted CI has not been executed in this session.

Original Poisson convergence n=8/16/32 completed:

| n | Relative L2 | Relative H1 seminorm |
|---:|---:|---:|
| 8 | .0422122429 | .1943775294 |
| 16 | .0107514232 | .0979257566 |
| 32 | .0027006552 | .0490561759 |

## Three-mode development experiment

Python 3.12.13, CPU Torch 2.10.0, float64, one training thread, seed 0,
width 16, depth 2, Adam .003, 200 epochs. Two training physical instances,
one distinct validation instance, n=4 (25 nodes, 32 triangles). Exact boundary
error was zero for all modes. Checkpoints were selected only by validation.

| Mode | Initial/final training objective | Validation FEM-relative L2 | H1 | Training+export seconds | Process peak RSS bytes |
|---|---|---:|---:|---:|---:|
| Physics | .221676 / .000839889 | .00802144 | .0570183 | 2.00388 | 331100160 |
| Hybrid physics + relative L2/H1 | 9.51732 / .0374865 | .00708513 | .0562089 | 2.67242 | 331272192 |
| Supervised MSE | 1.68467 / .00752374 | .0208504 | .190539 | 1.86261 | 330735616 |

These objectives have different scales. No cross-objective loss comparison is
an accuracy comparison. The final hybrid unweighted component gradient norms
were .00162379 physics and .0213191 data; equal coefficients did not balance
gradient magnitudes. No universal hybrid weighting has been established.
RSS is Linux process-lifetime high-water memory including imports/evaluation.
Training+export includes checkpoints/manifests. These are development timings,
not warm/cold inference measurements or evidence of any speed advantage.

Artifacts: `outputs/pignn_development_20261116/{physics,hybrid,supervised}/`.
Each has its config, training/checkpoint, prediction archives and manifests.
Source SHA-256 for these original runs:
`31634165ff373e63344adb3d796d852428437784cb08952477d6913952161dc4`.
They ran from a dirty checkout at revision `7479abc`; later implementation
changes have distinct source identities. Exact original source snapshots were
not archived for these early development runs; this reproducibility limitation
is retained. Subsequent experiment drivers archive checksummed source ZIPs and
reject source mutation during execution. The final source is rerun separately.

## Controlled communication development ablation

The three-epoch multigeometry smoke passed execution/loss improvement but had
large field errors. It did not establish accuracy. The subsequent frozen
`pignn_communication_ablation.json` used all seeds 0–4, n=3, 100 epochs, three
training and three validation physical instances (square, annulus, cylinder).
The two variants differ by global mean exchange and its extra MLP input weights;
parameter counts are therefore different. Neither variant was selected on test.

All ten runs completed in 25.5103 seconds total, including I/O and evaluation.
Pooled statistics over all seed/instance pairs:

| Variant | Mean / median / std / max L2 | Mean / median / std / max H1 | Validation result |
|---|---|---|---|
| Local | .082213 / .060539 / .062511 / .207702 | .633644 / .643843 / .398202 / 1.323404 | FAILED |
| Global mean | .072275 / .054058 / .050745 / .149776 | .581289 / .525835 / .343693 / 1.044439 | FAILED |

Standard deviations above are population statistics over seed-instance pairs,
not standard errors or seed-mean uncertainty. Per-seed rows, worst physical
identities and worst seeds are retained in the manifest. Per-geometry means:

| Geometry, n=3 | Local L2 / H1 | Global L2 / H1 |
|---|---|---|
| Square | .122579 / .905170 | .138688 / .981694 |
| Annulus | .019154 / .183107 | .022200 / .210795 |
| Cylinder | .104906 / .812656 | .055935 / .551376 |

The preset mean/max limits remained L2 .05/.1 and H1 .2/.4. Boundary error
tolerance 1e-12 passed with exact zero errors. Global exchange helped aggregate
errors but did not help every geometry, and neither candidate passed. This
small parameter-shift validation set is not geometry-held-out generalization.
No final test set or historical 16-instance holdout was loaded.

Artifacts: `outputs/pignn_development_20261116/communication_ablation/` with
immutable config, every seed checkpoint/result, aggregate manifest and failures
against declared accuracy criteria. Failed accuracy is not hidden by smoke success.

## Reproduction and remaining gates

Use a fresh output path for every command:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python -m pytest -q
.fenicsx-env/bin/python scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/pignn_new_convergence
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python scripts/run_pignn.py --config configs/experiments/pignn_physics_smoke.json
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python scripts/run_pignn.py --config configs/experiments/pignn_hybrid_smoke.json
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python scripts/run_pignn.py --config configs/experiments/pignn_supervised_smoke.json
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .fenicsx-env/bin/python scripts/run_pignn_study.py --config configs/experiments/pignn_communication_ablation.json --output outputs/pignn_new_ablation
```

Final reruns under `final_physics/`, `final_hybrid/`, `final_supervised/` and
`final_communication_ablation/` reproduced the numerical rows exactly and contain
source archives. Their source SHA-256 is
`683393bcff264b7d629813bd249e5893305ab55c241be7e1d50de2e9a7d73b57`.
The three-mode source archive checksum is
`e06f8bcd70b4a9ff3067779c655dd313ba2d3ef2acd5c2479a260d7a418fcd48`.
Final three-mode elapsed times were 2.90558 / 2.66051 / 2.01472 seconds and
process high-water RSS 331964416 / 332488704 / 332619776 bytes. These three
reruns ran sequentially in one process, so later RSS values inherit earlier
allocations; use the original isolated CLI runs for separate process measurements.
The final convergence rerun reproduced the original rows exactly as well.

Source modules added: `losses/weak_form.py`, `training/pignn.py`,
`models/general_gnn.py`, `datasets/pignn.py`, `io/mesh_import.py`,
`io/source_snapshot.py`, `experiments/pignn.py`, `experiments/pignn_study.py`.
New CLI orchestrators: `run_pignn.py`, `run_pignn_study.py`, `import_mesh.py`.
Tests and JSON configs accompany these modules. No existing numerical baseline
was replaced and no new dependency was added.

Remaining: mesh-overlap certification, scalable dual preconditioners/batching,
successful multigeometry accuracy, train/validation-controlled improvements,
new final-test protocols and all baselines, cross-resolution/held-out geometry
qualification, flux/conservation and full cost metrics. Cylinder/fluid qualification,
GPU profiling/acceleration, viewer, deployment and publication remain open.
No model is promoted to general scientific qualification by this increment.
