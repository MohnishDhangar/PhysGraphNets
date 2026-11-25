# Scalar PIGNN diagnostic ladder

Completed on CPU float64 at `639d592`. Eleven fitted configurations completed, totaling 359.38 seconds and 469,024,768 bytes peak process RSS, including sparse diagnostics. Run with the frozen [protocol](../../experiments/scalar_showcase_protocol.json). The run manifest SHA-256 is `024b8cf24309b319e5618cba4fc211b032a6206a38d25096c8539e389c97cabd`.

```bash
python scripts/run_pignn_research.py diagnostics --config experiments/scalar_showcase_protocol.json --history "$ARCHIVE" --output "$RUN/diagnostics"
```

## E0 and E1 numerical controls

All five mixed-boundary affine patch tests passed. Residual maxima ranged from 6.66e-16 to 1.67e-14. Float32 relative gradient discrepancies against float64 were 1.45e-7 to 5.13e-7. The reduced systems were positive definite, the unreduced affine diffusion stiffness was symmetric with the constant null mode, the potential energy gap agreed with the dense dual control, and finite-difference and boundary checks passed.

E1 gives first iteration reaching relative FEM L² ≤0.05. A dash denotes a capped miss. L-BFGS counts outer calls, with closure counts in the manifest. CG on the mass residual uses the sparse normal-equation operator without materializing its square. These are class C numerical optimizer controls.

| Case | n | Mass Adam / L-BFGS / CG | Potential Adam / L-BFGS / CG |
| --- | ---: | --- | --- |
| Graded square | 3 | 35 / — / 3 | 35 / 2 / 1 |
| Graded square | 5 | 95 / 9 / 9 | 35 / 5 / 3 |
| Graded square | 7 | 195 / — / 18 | 34 / 5 / 5 |
| Annulus | 3 | 205 / 21 / 17 | 45 / — / 4 |
| Annulus | 5 | — / — / 43 | 49 / — / 7 |
| Annulus | 7 | — / — / 81 | 51 / 12 / 9 |

## E2 through E6 development and historical diagnostics

| L0 fitting ladder, seed 0 | Training H¹ at epoch 100 | Development H¹ at n=3 at epoch 100 |
| --- | ---: | ---: |
| 1 instance | 0.131 | 1.642 |
| 2 | 0.120 | 1.800 |
| 4 | 0.710 | 1.531 |
| 8 | 0.761 | 1.367 |
| 100 | 1.055 | 0.905 |

The isolated run completed 4,096 epochs and selected epoch 200 by the fixed development score. Its selected training H¹ was 0.021. The n=3/5 eight-instance run completed 250 epochs, with selected training H¹ 1.037. Both the enlarged pool and the isolated fit expose a trade-off between fitting sampled cases and sharing parameters across diverse new cases. The samples and families represented also change across these nested subsets. Every seed, 44 evaluated seed–resolution cells, and case-level spectrum, loss, timing and gradient records are retained. All 44 cells failed.

E3 rechecked the FEM field and both error norms for 180 historical raw development fields across both objectives. The median lowest-mode fraction of lumped-mass nodal error power was 90.8%, and the median highest-mode fraction was 1.34e-9. These are projections onto up to eight modes at each end of the grounded, lumped-mass graph Laplacian. The remaining modes and their gradient contributions are unassigned by this diagnostic. Median mixed-case Neumann-neighbor/interior error RMS ratios were 1.58, 1.25 and 1.17 at n=3, 5 and 7. The manifest records the distance-from-Dirichlet profile for each case.

E4 measured exact undirected graph diameters of 6–49, 10–82 and 14–115 edges at n=3, 5 and 7. Relative H¹ and diameter had Spearman 0.441 over historical fields. The model uses two local passes and a graph mean at each pass. A global mean exposes graph-wide summary information. The diameter comparison cannot isolate how much detailed information traverses the graph.

E5 pooled nine development checkpoints across the three comparison seeds. The held-fold mass residual score ranked mean FEM L² and H¹ with Spearman 0.733 and 0.917. This small diagnostic supports retaining it for the next two rounds. It does not establish that the rule selects the best checkpoint per case or resolution.

E6 found max/min gradient magnitude ratios of 519×, 271× and 81× over the 20 training graphs for seeds 0–2. Respectively 8, 10 and 9 graph gradients had negative dot product with the joint gradient. Absolute signed potential loss ratios were 23.6×, 19.6× and 10.7×. A signed loss magnitude depends on its additive reference, so the gradient statistics are the stronger evidence of imbalance.

## Hypotheses before intervention

| Hypothesis | Assessment before interventions |
| --- | --- |
| H1 Budget/optimizer | Supported for isolated fitting. Shared-model benefit remains untested until the longer matched run. |
| H2 Multi-case imbalance | Supported by gradient disparities and opposing gradients. Fixed scaling remains an empirical test. |
| H3 Conditioning | Supported by E1. Sparse potential CG reaches the annulus gate 9× earlier than mass CG at n=7. Neural conditioning remains an open question. |
| H4 Geometry and communication | Suggestive association in E3/E4. Global pooling and family differences prevent a causal attribution. |
| H5 Initialization/correction | Previous residual-controlled comparisons did not establish benefit from a learned start. Evaluate zero and learned starts separately as controls. |
| H6 Diversity | The 100-case run lowers new dev error and leaves substantial training error. One seed and changing subset mix prevent a data-volume scaling claim. |
| H7 Capacity | Inconclusive. The same network fits one instance, while the experiment has not isolated multi-case capacity from optimization. |

The two committed screening rounds change Adam updates and fixed case weights independently. The existing L0 comparison makes no locked claim. There is no outstanding user decision before those rounds.

### Round 3 E5 addendum

The three 250-epoch trajectories matched their reference trajectories exactly through epoch 100. The unchanged selection score chose epoch 40 for seed 1 in both runs, and selected and terminal epochs differed in five of six runs. The [integrity report](03_round3_integrity.md) gives every selected and terminal score and the archived trajectory table.
