# Round 3 integrity and error anatomy

Integrity commit `f9c4923` ran on CPU float64 before new ceiling fits. Its manifest SHA-256 is `93877fe973cf04abf8c705533ad0ad27fa631d7956398b10e1e6e7d1706fc519`. Scope is development and historical solver definitions. The locked set was not evaluated.

```bash
python scripts/audit_pignn_round3.py --config experiments/scalar_round3.json --archive "$ARCHIVE" --output "$RUN/integrity"
```

## A1 and E5 checkpoint selection

The score is the mean normalized weak mass residual over the same development cases at n=3/5/7/9. Lower is better, ties go to the earlier checkpoint. Each reference trajectory matches its longer counterpart exactly through epoch 100. The override did apply, and all three longer runs completed epoch 250. The seed-1 minimum was at epoch 40 and neither run beat it. All 28 serialized model tensors from the two seed-1 selected checkpoints were also exactly equal under torch.equal.

| Run | Seed | Completed epoch | Selected epoch | Score at 1 | Selected score | Final score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0 | 100 | 50 | 4148.536 | 276.275 | 278.038 |
| Reference | 1 | 100 | 40 | 2512.696 | 236.036 | 261.419 |
| Reference | 2 | 100 | 100 | 3494.237 | 265.882 | 265.882 |
| Longer Adam | 0 | 250 | 150 | 4148.536 | 240.476 | 252.809 |
| Longer Adam | 1 | 250 | 40 | 2512.696 | 236.036 | 325.855 |
| Longer Adam | 2 | 250 | 150 | 3494.237 | 235.546 | 250.835 |

Selected and terminal epochs differ in five of six runs, including all three longer runs. One of those three retained a checkpoint at or before 100. This qualifies the earlier E5 correlation of 0.917 with mean H¹ across nine sampled checkpoints. That cross-check shows the score tended to rank those samples correctly. It does not establish that terminal training progress translated into the selected checkpoint. All observed scores, including intermediate increases, are in `checkpoint_trajectories.csv` and the integrity manifest. The selection rule is unchanged.

## A2 Galerkin preconditioner diagnosis

| Randomized cylinder | Free stiffness λ min / max | Sampled conductivity range | Reaction | First negative rᵀPr in actual recurrence | Maximum scaled coarse-level λ |
| --- | --- | --- | ---: | --- | ---: |
| n=7 | 0.033079 / 71.3854 | 0.97452–1.16545 | 0.40520927 | −139.868 at index 0 | 14.603 |
| n=9 | 0.020047 / 77.7418 | 0.97445–1.16557 | 0.40520927 | −65.347 at index 1 | 19.742 |

The free FEM matrices are SPD and the PCG curvature remained positive at breakdown. Random bilinear symmetry defects were at most 4.49e-14 and 1.77e-12 respectively. The smallest random Rayleigh quotient for the V-cycle was −0.20608 at n=7. At n=9 the 16 random probes were positive, with minimum 0.18203, yet the actual residual hit a negative direction. Targeted top-mode probes on affected intermediate levels also gave negative quotients.

The defect is **coarse-level smoother instability in the Galerkin preconditioner**. With damping 0.5, the weighted-Jacobi error factor is 1−0.5λ for eigenvalues of the diagonally scaled level matrix. Its magnitude exceeds one for λ>4. The early levels stayed near λ≈2, while deep Galerkin transfer and its scaling produced λ up to 14.6 or 19.7. The coarsest matrices were themselves SPD, although their largest eigenvalues were 1.08e7 and 8.57e7. The historical constant-coefficient all-Dirichlet cylinders reproduced 11, 12, 14 and 15 iterations at n=3/4/5/7. The historical n=7 hierarchy already contained unstable deeper directions, but that right-hand side did not produce non-positive preconditioner products. Those successful runs did not establish SPD of the hierarchy. The operator does not require MINRES/GMRES for this defect. PCG comparisons are withheld until the smoother is repaired and the replacement preconditioner verified. The plain-CG observations remain separate class C evidence.

## A3 Error spectrum and class C smoothing

For each of 240 selected fixed-weight L0 development predictions (3 seeds × 20 cases × 4 levels), the error has zero prescribed nodal values. The audit diagonalizes the free unweighted P1 Laplace stiffness against the lumped mass. For a mode coefficient a, its nodal power is a² and its exact contribution to squared discrete H¹ is λa². The middle band is the exact remainder after the two spectral tails. Each row below gives median fractions separately.

| n | Bottom 10% nodal power | Bottom 10% H¹² | Top 10% nodal power | Top 10% H¹² |
| --- | ---: | ---: | ---: | ---: |
| 3 | 94.18% | 79.86% | 0.0026% | 0.0939% |
| 5 | 93.96% | 71.28% | 0.0004% | 0.0364% |
| 7 | 94.49% | 64.92% | 0.0007% | 0.0517% |
| 9 | 97.15% | 71.76% | 0.0003% | 0.0167% |

At n=7 the mean L² / H¹ after zero, one, two, five and ten damping-0.5 Jacobi sweeps was 0.18693/1.67879, 0.17907/1.48451, 0.17265/1.36234, 0.15798/1.15293 and 0.14106/0.97664. Zero sweeps are raw L0. Every positive count is a class C probe. It keeps prescribed nodes fixed and uses only the assembled problem, without FEM labels for the updates. Individual results at all levels are in `jacobi_cells.csv`. These probes quantify a removable error component while leaving most of the gap to the original H¹ limit.

## A4 Matched roughness

Median free-node lumped norm of the discrete unweighted Laplacian, over the five archived matched development cases at each level. The conventional PINN fields were recovered by replaying the archived deterministic training recipe and checking the recorded L² and H¹ values. FEM is the independent reference.

| Method | n=3 | n=5 | n=7 | n=9 |
| --- | ---: | ---: | ---: | ---: |
| Archived shared PIGNN (L0) | 6.94 | 15.06 | 25.23 | 37.32 |
| Replayed per-instance PINN (L0) | 0.80 | 0.92 | 0.97 | 1.00 |
| Independent FEM (C) | 2.15 | 2.35 | 2.43 | 2.48 |

The PIGNN is substantially rougher by this measure. The strong-residual PINN uses soft boundary constraints and can be smoother than, and still differ from, FEM. A discrete Laplacian norm weights short-wavelength content more strongly than H¹ does. The roughness and spectral results can coexist, and the highest-frequency tail does not account for the measured H¹ gap.
