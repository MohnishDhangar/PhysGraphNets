# PIGNN mesh-transfer recovery and solver qualification

**Run window:** 17–18 November 2026  
**Branch:** `pignn/multigeometry-recovery-20261117`  
**Overall result:** the learned mesh-transfer qualification **FAILED**. Geometry-aware, multiresolution training improves the validation trend, but the fresh locked test fails at both n=5 and n=7 for all five seeds. The new Galerkin hierarchy controls FEM solver residuals across mesh sizes; the learned initial guess does not provide a matched-accuracy end-to-end benefit.

## Status

| Work item | Status | Evidence |
|---|---|---|
| Restore the PIGNN source, configurations, scripts, tests and documentation missing from the branch | IMPLEMENTED in the working tree; clean-checkout verification pending until the branch changes are committed | The recovery modules and driver files were untracked at audit time; historical source ZIP hashes retained |
| FEM weak-form and independent-assembly correctness | TESTED | Existing independent assembly, manufactured and gradient tests; new suite result below |
| Diagnose original resolution-sensitive prediction and fixed correction | TESTED | Read-only stage replay at outputs/pignn_mesh_transfer_20261117/p1_original_physics/ |
| Multi-resolution training and feature ablations | TESTED; accuracy gates FAILED | Five seeds, fixed width/depth and epoch budgets; clean 100-epoch validation study |
| Fresh locked PIGNN transfer qualification | FAILED | 70 rows: five seeds × seven new physical cases × n=5,7; all five seeds fail each resolution |
| Growing geometric Galerkin hierarchy and residual-controlled solver | TESTED within four scalar families | Hierarchy grows with free DOFs; cylinder PCG 11, 12, 14 and 15 iterations for n=3,4,5,7 |
| Benefit from PIGNN initialization at matched solver tolerance | FAILED as an end-to-end claim | Plain CG usually takes more iterations from PIGNN; multilevel-PCG saves less than one iteration on average, while inference overhead exceeds the solver-time reduction |
| Clean-clone reproduction | PENDING | Requires the source changes to be committed to the branch |
| GPU qualification | UNVERIFIED | CPU-only PyTorch; 9 explicit GPU tests skipped |

The acceptance limits were unchanged: mean/max relative FEM L² ≤0.05/0.10, mean/max relative FEM H¹ ≤0.20/0.40, and maximum Dirichlet error ≤1e-12.

## 1. Forensic findings

### FEM and weak-form assembly

No stiffness, orientation, area, quadrature, source-sign, Neumann-sign, or boundary-index defect was found in the investigated cases. The differentiable element residual agreed with the independent FEM assembly to approximately 6e-15–1.8e-14 in the stage replay. The current regression includes positive-orientation and nonzero-boundary checks, independent assembly comparisons, finite-difference/autograd checks, mixed boundaries, and solver permutation tests. This does not establish correctness for every possible external mesh or coefficient field.

The locked test's FEM references were independently compared to analytical solutions where available. Mean analytical-reference errors for FEM were 0.0154 L² / 0.1807 H¹ at n=5 and 0.0083 / 0.1319 at n=7. These reference errors are much smaller than the learned errors overall, though the largest n=5 analytical FEM H¹ error was 0.4102; analytical and FEM-relative metrics remain separate in the artifacts.

### Learned initialization and the original fixed corrector

The frozen seed-0 cylinder replay reproduces the reported deterioration. For the parameter-shift cylinder, raw relative FEM H¹ grows from 5.5725 at n=3 to 8.4759 at n=5; raw relative energy error grows 3.7585 to 5.7154, and the raw assembled residual relative to the reduced right-hand side grows 31.14 to 70.22. The independent weak-residual discrepancy remains around 1e-14, so this is a poor predicted field rather than a discrepancy between the two assemblers.

The old corrector has 8 coarse DOFs while free DOFs grow 192 → 640. Its normalized Jacobi minimum eigenvalue falls 0.01155 → 0.00406. For this same case, post-coarse H¹ is 0.2548 at n=3 and 0.8331 at n=5; after the four local steps it is 0.2331 and 0.7903. The correction improves the field but does not remove the resolution dependence. See the raw/pre/coarse/final maps and data in `outputs/pignn_mesh_transfer_20261117/p1_original_physics/`.

### Graph features and training behavior

The selected model uses an 11-channel geometry-aware node representation and 9-channel edge representation. Coordinates and displacements are scaled by graph length scale, nodal areas by length scale squared, and edge length is expressed relative to median mesh size. Training feature statistics weight physical instances and their refinements rather than letting the finest graph dominate. Refinements of each physical identity remain in one split. A node-renaming evaluation changed predictions by at most 8.9e-16.

The quadrature/operator-feature ablation adds integrated nodal weak load and log stiffness diagonal. In the 25-epoch controlled ablation it performed worse than geometry-normalized features at n=5 and n=7 (mean H¹ 1.513/1.857 versus 1.230/1.584). It was not selected. This does not prove forcing aliasing is absent; it shows these operator features did not improve this budget and model.

The fresh test errors are especially high for unseen parameter and boundary shifts. This is evidence of unresolved distribution shift and weak physics-only approximation, not proof of one isolated cause. The evaluation is label-free during training, but the final predictions have large assembled equation residuals and poor FEM-field accuracy. Exact boundary enforcement remains intact.

### Solver residual diagnostic correction

The first locked evaluation used an unstable diagnostic `||r|| / max(||b||, 1e-30)`. When the reduced right-hand side is zero or nearly zero, this ratio can be enormous although the solver satisfied `||r|| ≤ max(atol, rtol ||b||)`. This did not affect solver updates, saved fields, or PIGNN gates. The diagnostic now scales by `max(||b||, atol/rtol, 1e-30)`, which is at most `rtol` when the stopping test passes. A tiny-load regression covers CG, the V-cycle, and multilevel-PCG. The immutable locked manifest retains its original values; `solver_residual_scaling_posthoc.json` contains the derived corrected ratios and hashes the manifest it used.

## 2. Controlled training and feature ablations

The 25-epoch exploratory study changed one major factor at a time. All candidates failed the declared gates. Geometry normalization improved n=5/n=7 mean L² and H¹ versus single-resolution training; quadrature/operator features degraded both. Instance-balanced versus node-pooled normalization had smaller, metric-dependent differences.

The clean 100-epoch validation comparison kept architecture (`general_global`), width 16, depth 2, optimizer, seeds 0–4 and training budget fixed. The multiresolution candidate trained on n=3 and n=5. Validation instances were physically disjoint and evaluated at n=3,5,7. It was selected before the fresh test using the predeclared rule: lower mean validation H¹ at both n=5 and n=7, with L² as tie-breaker.

| Model | n=3 mean L² / H¹ | n=5 mean L² / H¹ | n=7 mean L² / H¹ |
|---|---:|---:|---:|
| Single-resolution n=3 | 0.1046 / 0.8509 | 0.1793 / 1.5122 | 0.2195 / 1.9400 |
| Multiresolution + geometry features | 0.0861 / 0.6106 | 0.1231 / 0.9853 | 0.1441 / 1.2987 |

The candidate lowers the validation n=5 and n=7 means by roughly 31–34% in both metrics, but its validation means and maxima still fail the unchanged gates. The candidate, selection rule, protocol checksum, and all five checkpoint hashes were frozen in `outputs/pignn_mesh_transfer_20261117/selection_before_locked_test.json` before the test was run.

At n=3 the selected model also has lower validation means (0.0861/0.6106 versus 0.1046/0.8509), but its maxima are worse (L² 0.2423 versus 0.1958; H¹ 1.4393 versus 1.3061). Selection prioritized transfer-resolution mean H¹ and did not conceal this worst-case regression.

## 3. Fresh locked qualification

The test protocol was checksummed before selection and is separate from training and validation physical identities. It contains seven cases: new square parameters, graded square mesh, new annulus radius, mixed annulus boundary, new cylinder parameter, airfoil family, and mixed square boundary. All refinements of an identity remain together. The protocol was run once with the selected five frozen checkpoints; no training or selection used these test results.

Protocol SHA-256: `61d8a4ca9c057f598c62a9837b4ec231b542b2343732d7a6b1a93b1b010c433c`.  
Evaluation source SHA-256: `843141d9b67f955a911b6d8eac1fb170900045b3ea6aa57fc0f647cd07375510`.  
Evaluation source archive SHA-256: `91713b33cf7f320b3ac6186e5f8fcfc2af1d2a38f8922e2e9f5093b69aaa73be`.  
Locked result: `outputs/pignn_mesh_transfer_20261117/final_locked_geometry/manifest.json` (70 rows, 124.06 seconds, peak RSS 408,690,688 bytes).

The earlier recovery source archives remain unchanged: `initial_source.zip`
SHA-256 `e06f8bcd70b4a9ff3067779c655dd313ba2d3ef2acd5c2479a260d7a418fcd48`,
`final_source.zip` SHA-256
`569b8bbd93e2abbb3a392c0c3e9e6e8074a325cf9e686f31dbd5ee48f2e82834`, and
the historical final-snapshot source fingerprint is
`937a7168f5e960cb5eb62bf6f1811034d98e291383a8b2ac58dad7069981538a`.

`relative_fem_*` below is the raw neural output; the selected checkpoint has zero internal correction steps, so the reported PIGNN output is the same field. Corrected numerical controls are reported separately in the next section.

| Resolution | L² mean | median | std | max | H¹ mean | median | std | max | Boundary max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=5 | 0.3704 | 0.3173 | 0.2791 | 0.9117 | 1.7416 | 1.1733 | 1.2477 | 5.0484 | 0 |
| n=7 | 0.4111 | 0.3750 | 0.3069 | 1.0127 | 2.2090 | 1.5859 | 1.5641 | 6.2261 | 0 |

**All five seeds fail both resolution gates.** Across all 70 fields, mean/max L² is 0.3907/1.0127 and H¹ is 1.9753/6.2261. Boundary enforcement passes exactly. Per-seed means and maxima (averaged over the seven cases at each resolution) are:

| Seed | n=5 L² mean / max | n=5 H¹ mean / max | n=7 L² mean / max | n=7 H¹ mean / max |
|---:|---:|---:|---:|---:|
| 0 | 0.3298 / 0.6459 | 1.8248 / 3.3886 | 0.3571 / 0.6968 | 2.3284 / 3.9942 |
| 1 | 0.3746 / 0.7020 | 1.6385 / 3.8705 | 0.4146 / 0.7755 | 2.0472 / 4.7304 |
| 2 | 0.3705 / 0.7147 | 1.7113 / 4.0197 | 0.4099 / 0.7989 | 2.1834 / 5.0329 |
| 3 | 0.4257 / 0.9117 | 1.9173 / 5.0484 | 0.4829 / 1.0127 | 2.4429 / 6.2261 |
| 4 | 0.3514 / 0.6733 | 1.6163 / 3.8059 | 0.3909 / 0.7487 | 2.0430 / 4.7370 |

Pre-registered category means/maxima across seeds and resolutions are:

| Category | L² mean / max | H¹ mean / max |
|---|---:|---:|
| Unseen parameter | 0.7218 / 1.0127 | 3.5616 / 6.2261 |
| Mesh quality and parameter | 0.1287 / 0.2147 | 1.6468 / 3.9845 |
| Geometry parameter shift | 0.0689 / 0.0955 | 0.3519 / 0.4405 |
| Boundary shift | 0.3749 / 0.9019 | 1.6960 / 3.7568 |
| Held-out geometry family (airfoil) | 0.3440 / 0.4343 | 1.3133 / 1.5859 |

Per-family means show where pooled metrics conceal error: square 0.5142 L² / 2.9679 H¹; annulus 0.0776 / 0.4861; cylinder 0.6934 / 2.6378; airfoil 0.3440 / 1.3133. The “geometry parameter shift” category alone is not evidence of arbitrary-geometry generalization.

The complete per-row fields, analytical-versus-FEM metrics, weak/equation residuals, flux/conservation diagnostics, solver controls, timing, and worst-case error maps are in the locked output directory. The FEM-versus-analytical means are much smaller than the neural errors: at n=5, 0.0154 L² / 0.1807 H¹; at n=7, 0.0083 / 0.1319.

## 4. Scalable solver comparison

The fixed eight-DOF correction has been supplemented by sparse, recursively coarsened geometric Galerkin operators, a residual-controlled V-cycle, and PCG using the V-cycle as a preconditioner. Dirichlet values remain constrained exactly. The hierarchy expands with the free-DOF count instead of holding the coarsest space fixed.

| Family / n | Free DOFs | Galerkin sizes | Plain CG iterations | Multilevel-PCG iterations | PCG convergence factor |
|---|---:|---|---:|---:|---:|
| Cylinder / 3 | 192 | 192, 96, 48, 24 | 86 | 11 | 0.148 |
| Cylinder / 4 | 384 | 384, 192, 96, 48, 24 | 129 | 12 | 0.167 |
| Cylinder / 5 | 640 | 640, 320, 160, 80, 40, 24 | 171 | 14 | 0.225 |
| Cylinder / 7 | 1344 | 1344, 672, 336, 168, 84, 42, 24 | 245 | 15 | 0.236 |

All cylinder cases reached the 1e-9 relative residual target and matched the FEM solution to roughly 1e-9 or better in relative H¹. This is a successful bounded solver result, not a universally qualified multigrid method. On annulus cases, the plain CG solve was already cheap and the hierarchy did not consistently reduce iterations. Square cases at these sizes frequently fit in the coarsest solve.

### Learned versus zero initialization

At equal four-step Jacobi budget, a neural start reduced mean relative L²/H¹ from 0.632/2.492 to 0.282/1.040 at n=5 and from 0.742/3.145 to 0.341/1.381 at n=7. These fields remain far outside the gates, so this is only evidence of a better fixed-budget intermediate iterate.

At matched 1e-9 CG tolerance, PIGNN initialization did not help plain CG: mean iterations increased from 53.9 to 63.9 at n=5 and 81.1 to 94.2 at n=7. Multilevel-PCG reduced mean iterations by only 0.49 at n=5 and 0.63 at n=7, with identical converged FEM accuracy. Its median solver time was 4.49/5.10 ms from zero and 3.89/4.63 ms from PIGNN at n=5/7; adding measured neural inference raises the neural-start median to 6.68/8.22 ms. The paired timing wins were not consistent across cases. Therefore no matched-accuracy or end-to-end benefit from neural initialization is established.

The residual-controlled solver scaling manifest and plot are under `outputs/pignn_mesh_transfer_20261117/solver_scaling_after_metric_fix/`. The locked-test cost plots are `solver_cost_convergence.png` and `amortized_cost.png`. PIGNN preparation (including weak-operator features), model initialization, inference, training, FEM solve time, and peak RSS are recorded separately. At 100 repeated solves the median amortized PIGNN/FEM cost ratio was 5.69 at n=5 and 4.46 at n=7, but the neural output does not meet comparable accuracy and is not a valid speedup. The study is CPU-only and does not measure VRAM.

## 5. Regression and convergence

After the tolerance-scaled residual diagnostic fix:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  .fenicsx-env/bin/python -m pytest -q
```

Result: **566 passed, 10 skipped in 117.95 seconds**. One skip exercises the missing-FEniCSx path; nine require an explicit real-GPU run. Focused solver tests: **10 passed in 5.33 seconds**.

The requested FEM mesh demo was rerun to a new output directory to preserve the earlier result:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  .fenicsx-env/bin/python scripts/mesh_convergence.py --sizes 8 16 32 \
  --output outputs/pignn_mesh_transfer_20261117/convergence_after_metric_fix
```

It retained the original n=8/16/32 sine-case errors: relative L² 0.04221, 0.01075, 0.002701; relative H¹ 0.19438, 0.09793, 0.04906; assembled residuals 1.52e-15, 6.78e-15, 3.07e-14.

## 6. Reproduction

Run the clean five-seed validation study:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/pignn-mpl-cache PYTHONPATH=src \
  .fenicsx-env/bin/python scripts/run_pignn_study.py \
  --config configs/experiments/pignn_mesh_transfer_qualification_20261117.json \
  --output outputs/pignn_mesh_transfer_20261117/validation_100ep_clean
```

The validation-only selection record contains the exact candidate and checkpoint hashes. Reproduce the one-time locked evaluation with:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/pignn-mpl-cache PYTHONPATH=src \
  .fenicsx-env/bin/python scripts/evaluate_pignn_holdout.py \
  --study outputs/pignn_mesh_transfer_20261117/validation_100ep_clean \
  --variant multires_geometry_normalized \
  --protocol configs/experiments/pignn_transfer_locked_20261117.json \
  --protocol-sha256 61d8a4ca9c057f598c62a9837b4ec231b542b2343732d7a6b1a93b1b010c433c \
  --output outputs/pignn_mesh_transfer_20261117/final_locked_geometry
```

The evaluator refuses a nonempty output directory, verifies the protocol hash and physical-identity disjointness, records source provenance, and rejects source changes during execution. The invalid interrupted `validation_100ep/` study and all historical recovery outputs remain preserved. Generated outputs are ignored by Git as required; their manifests, checkpoints, source archives, maps and plots remain in the working tree.

## 7. Remaining limits and next cycle

The scalar PIGNN has not demonstrated the requested unseen-resolution accuracy or a solver-level advantage. Do not tune on `final_locked_geometry`; it is now spent. The next model-selection cycle must use new training/validation identities and checksum another untouched test protocol before training. Priority investigations are physics-loss conditioning on the observed high test residuals, broader forcing/coefficient distributions, train-to-test feature diagnostics by physical identity, and a more statistically powered matched-cost study of multilevel-PCG initialization. Any new test should report the raw network separately from its corrected numerical solve.

The original transient-cylinder reference failure, learned-fluid work, GPU execution, clean install/release infrastructure, viewer and publication claims are outside this scalar transfer run and remain at their existing statuses.
