# Scalar development validation with a boundary-conforming trial basis

**Development passed all 20 seed–resolution cells and all family and boundary-category cells.** The raw label-free model was tested on 20 distinct development identities at n=3, 5, 7 and 9 for seeds 0–4. The original mean/max relative FEM L² limits were 0.05/0.10, mean/max H¹ limits were 0.20/0.40, and prescribed-node tolerance was 1e-12. The locked protocol remains sealed.

## Mechanism and controls

The boundary lift fixed constant-shift equivariance but a short local graph decoder still had to learn a global smooth solution. The replacement experimental head uses fixed Legendre and sine trial functions, with the prescribed-trace extension subtracted from each trial function. It outputs coefficients of the resulting zero-trace basis. On each mesh the code accumulates the small stiffness and load moments from the independent P1 weak form. A shared network maps those moments to a coefficient vector. It trains with the projected weak potential normalized by the existing physical scale. The validation selection rule for this new experiment minimizes the same label-free potential over the fixed development grid. The historical mass-selected checkpoints, thresholds and evaluator logic were preserved.

The geometry and boundary-specific whitening transforms are fitted on training stiffness matrices only. Predictions apply the stored transforms and evaluate the trial functions. They do not solve a current-instance system, use a FEM solution as an input, or iterate a correction. A separate numerical least-squares control measures the capacity of the trial space as class C. No casewise projected solves from that control feed training, selection or predictions. In the wide basis its n=9 mean/worst H¹ errors were 0.00143/0.01184. This verifies that limited representation capacity did not explain the wide model's square refinement failures. [Research sources and distinctions](../research/variational_basis_literature.md)

The 36-mode dictionary passed all six trained-resolution cells at the original three seeds and failed the six fine cells. On a uniform all-Dirichlet square there are only four free values at n=3 and sixteen at n=5. Modes poorly determined by these graphs can become visible and amplify error at finer levels. Reducing only the square dictionaries to nine quadratic and low-frequency sine columns gave a pooled 20/20 pass across five seeds. However, the square and graded-square groups still missed the mean H¹ limit at n=9 in every seed. Their projected input moments changed with refinement.

In the final replay we hold the square observation mesh at n=5 and evaluate the reconstructed field on the query mesh. This gives repeatable moment inputs across query refinements and still uses each case's supplied geometry, coefficients and data. Curved families continue to use their query mesh. Both square groups changed; the rest of the predictions and the five compact-model checkpoints are the same. No weights were refit and no checkpoints were reselected. The policy uses an n=5 observation for square queries at n=3 as well, so the n=3 query is finer in its input observations than the native n=3 comparison. Inference must have access to the problem data on that observation mesh.

## Measured validation

Means below are averaged over five seed means, and each worst value is the largest case error across all seeds. Passed cells also count the unchanged maximum errors. Every prescribed node had error zero in every run.

| Query n | Mean L² | Worst L² | Mean H¹ | Worst H¹ | Seed cells passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | .006581 | .022176 | .048724 | .153415 | 5/5 |
| 5 | .003781 | .023009 | .027953 | .069825 | 5/5 |
| 7 | .005696 | .018803 | .040628 | .084342 | 5/5 |
| 9 | .007475 | .027902 | .054318 | .114861 | 5/5 |

| Seed | Selected Adam epoch | Fit seconds | H¹ n=3 | n=5 | n=7 | n=9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 900 | 32.44 | .049162 | .030455 | .040968 | .053263 |
| 1 | 1350 | 33.36 | .049407 | .027801 | .039989 | .053810 |
| 2 | 950 | 33.23 | .048602 | .029155 | .042181 | .055635 |
| 3 | 1850 | 34.16 | .048244 | .025388 | .039624 | .054427 |
| 4 | 1300 | 33.10 | .048204 | .026967 | .040379 | .054455 |

| Variant | Pooled seed cells | Family cells | Boundary-category cells |
| --- | ---: | ---: | ---: |
| Wide dictionary, three seeds | 6/12 | 48/60 | 72/84 |
| Compact square dictionary, five seeds | 20/20 | 90/100 | 135/140 |
| Compact basis with fixed square observation, same five checkpoints | 20/20 | 100/100 | 140/140 |

The boundary-lift baseline at n=7 had mean H¹ .518718 across seeds 0–2. Using those same three seeds the final raw model averaged .041046. The all-five mean is .040628. The result supports development generalization across the tested identities and resolutions. The architecture needs a known training family and boundary category for its stored transforms. The development set was inspected while designing both interventions, so this experiment establishes no locked transfer or acceleration claim.

## Reproduce and verify

The clean wide fit was at `a11b6df`. The two clean compact cohorts were at `554e2c1`. The fixed-grid replay ran from a separate clean clone at `8ed29b2`. An earlier replay that ran concurrently with the test suite was rejected at its source-integrity check and supplied no result. The second replay is the evidence reported here. CPU Python 3.12.13 and Torch 2.10.0+cpu used float64. All compact fits used the 2,600 Adam update budget and the configured 80-step polish budget under 100 seconds per seed. The 3/2-seed cohorts elapsed 160.72/112.82 s with peak RSS 496,807,936/674,119,680 bytes. The five-checkpoint replay elapsed 43.14 s with peak RSS 436,666,368 bytes. All times are from the particular CPU runs.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
python scripts/run_pignn_ritz.py --config experiments/scalar_variational_basis.json \
  --archive "$ARCHIVE" --output "$RUN/first"
python scripts/run_pignn_ritz.py --config experiments/scalar_variational_basis_square.json \
  --archive "$ARCHIVE" --output "$RUN/compact_square"
python scripts/run_pignn_ritz.py --config "$RUN/confirm_seeds_3_4.json" \
  --archive "$ARCHIVE" --output "$RUN/confirm"
python scripts/run_pignn_ritz.py --config experiments/scalar_variational_basis_observation.json \
  --archive "$ARCHIVE" --checkpoints "$RUN/compact_square/manifest.json" "$RUN/confirm/manifest.json" \
  --output "$RUN/fixed_grid_clean"
python -m pytest -q -rs
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/convergence"
(cd "$RUN" && sha256sum -c SHA256SUMS)
```

`ARCHIVE` is the prior scalar showcase archive. The confirmation JSON duplicates the compact configuration with seeds 3 and 4. `RUN` held the manifests, exact config checksums, Torch checkpoints, case and subgroup tables, and the comparison figure in `outputs/scalar_variational_basis_20261125.Ij4bt0`. The replay manifest SHA-256 is `7db6a1f843ae089d3b66141c6d8680df6061912b652e6935de0dc0fc16be9c29`. The published locked protocol checksum and evaluator are unchanged.

The full suite at the replay revision returned **598 passed and 10 expected skips** in 177.84 s. One skip exercised the missing-FEniCSx path and nine require an explicitly enabled real GPU. The no-Torch CPU checks returned **36 passed**, covering positive CCW triangles, exact nonzero Dirichlet values and mixed conormal sign. The sine FEM L² errors remained .04221224/.01075142/.00270066 and H¹ errors .19437753/.09792576/.04905618. These verify approximately second-order L² and first-order H¹ convergence.
