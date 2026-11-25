# Scalar PIGNN validation and showcase results

**Tier 1 reached.** Independent FEM and the diagnostic controls reproduced. Neither label-free intervention met the advancement rule. The two-round stop applies. The 25 November locked evaluation remains sealed and unevaluated.

## Screening results

Reference and both interventions use the same ten training identities at n=3/5 and the same 20 development identities at n=3/5/7/9 across five geometry categories. The first intervention changed 100 to 250 Adam epochs. The second used 100 Adam epochs with positive, fixed, inverse-initial-residual weights. Positive constant weights preserve the unconstrained FEM minimizer of each individual sample. The weights can change the compromise reached by one shared model. Every result in this table is raw L0.

| Variant | Seed | n=3 mean L² / H¹ | n=5 | n=7 | n=9 | Cells passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0 | 0.1921 / 1.2569 | 0.2053 / 1.5597 | 0.2134 / 1.8267 | 0.2177 / 2.0615 | 0/4 |
| Reference | 1 | 0.1593 / 1.1132 | 0.1916 / 1.4975 | 0.2063 / 1.7927 | 0.2136 / 2.0406 | 0/4 |
| Reference | 2 | 0.1711 / 1.1359 | 0.2057 / 1.5123 | 0.2244 / 1.8450 | 0.2358 / 2.1490 | 0/4 |
| Longer Adam | 0 | 0.1755 / 1.1456 | 0.2029 / 1.4822 | 0.2167 / 1.7732 | 0.2241 / 2.0273 | 0/4 |
| Longer Adam | 1 | 0.1593 / 1.1132 | 0.1916 / 1.4975 | 0.2063 / 1.7927 | 0.2136 / 2.0406 | 0/4 |
| Longer Adam | 2 | 0.1823 / 1.1517 | 0.2016 / 1.4561 | 0.2091 / 1.7298 | 0.2126 / 1.9757 | 0/4 |
| Fixed case weighting | 0 | 0.1439 / 1.0381 | 0.1701 / 1.4042 | 0.1835 / 1.6967 | 0.1917 / 1.9495 | 0/4 |
| Fixed case weighting | 1 | 0.1466 / 1.0099 | 0.1793 / 1.3876 | 0.1969 / 1.7149 | 0.2083 / 2.0131 | 0/4 |
| Fixed case weighting | 2 | 0.1397 / 0.9717 | 0.1654 / 1.3112 | 0.1804 / 1.6247 | 0.1900 / 1.9021 | 0/4 |

At n=7, mean H¹ across seeds was 1.82145, 1.76522 and 1.67879 respectively. The gains of 3.1% and 7.8% fell short of the predeclared 50% requirement. All six intervention runs completed their target epochs. Exact nodal Dirichlet values were preserved. The unchanged means and maxima apply to every cell. The showcase CSVs also report these metrics and criteria by family and boundary shift, and retain all 68 E2 and screening cells.

## Matched controls

Seed 0, first development identity per family, four resolutions, 20 problems. This subset is shared by the conventional per-instance PINN, L0 shared PIGNN, L1 hybrid, L2 graph controls, independent FEM and numerical correction. The fixed-square model is evaluated only on the two compatible square categories. The conventional baseline uses 100 Adam updates, a 2×16 tanh MLP, interior collocation and soft boundary losses. This compares accuracy on identical cases. Per-instance training has a different cost model from a shared fit.

| Method | Class | n=7 mean L² / H¹ | Coverage at n=7 |
| --- | --- | --- | --- |
| Shared scalar PIGNN | L0 | 0.16550 / 1.58092 | Five cases |
| Strong-residual conventional PINN | L0 | 0.11043 / 0.48322 | Five cases |
| Shared hybrid, Sobolev weight 0.001 | L1 | 0.16551 / 1.58104 | Five cases |
| Shared supervised general GNN | L2 | 0.13256 / 1.29564 | Five cases |
| Local supervised GNN | L2 | 0.13086 / 1.36712 | Five cases |
| Supervised fixed-square GNN | L2 | 0.02314 / 0.18821 | Two square cases |
| Sparse independent FEM | C | Independent discrete reference | Five cases |

Plain CG reached the same stopping tolerance on all 20 problems from each start. Median relative FEM H¹ error was 1.91e-11 from zero and 2.62e-11 from the learned start. Median iteration count was 37.5 for each. Median field time including neural inference was 7.76 ms with the learned start and 6.00 ms from zero. Galerkin-PCG recorded non-positive-definiteness failures for both starts on the n=7 and n=9 cylinder. The 18 jointly converged pairs had median field times of 4.76 and 4.82 ms and median iteration count of 8 for both starts. The first comparator attempt stopped at the first breakdown. The retry retained the failures and added paired plain CG controls. Setup and analytical error, flux and conservation data are reported per case. These are development timings on one CPU with overlapping local work. They do not establish acceleration.

The tagged JSON n=11 annulus demo used a separate generated identity with 1,056 nodes and 1,936 triangles. The raw L0 checkpoint printed FEM-relative L² 0.11863, H¹ 2.36778, reconstructed conservation defect 7.33898 and zero Dirichlet deviation. It is a worked failure case.

## Diagnosis after screening

| Hypothesis | Evidence and disposition |
| --- | --- |
| H1 Budget and optimizer | Supported as a modest effect in the tested range. 250 Adam epochs improved n=7 by 3.1%. The budget change fell short. Schedules, case-wise updates and neural L-BFGS remain untested. |
| H2 Shared case imbalance | Supported by per-case gradients and a 7.8% n=7 response to fixed weighting. Scaling did not remove shared underfitting. |
| H3 Objective conditioning | Supported in free nodal optimization. Learned preconditioning and alternate score rules remain untested. |
| H4 Receptive field | Diameter and error are associated, and low nodal modes dominate historical error. Causality is inconclusive. No architecture intervention was run. |
| H5 Correction and initialization | Plain CG is a robust matched accuracy control. The tested initialization did not reduce median plain CG iterations or field time. Galerkin breakdowns limit the corrected comparison. |
| H6 Data diversity | Supported as a screening effect at n=3. The full 100-case ladder improved development error while fitting its training cases poorly. The ladder varies the case mixture as well as size. |
| H7 Capacity | Inconclusive. Successful isolated fits establish capacity for individual examples only. |

## Reproduction and verification

- Base audit `be07419` after the exact fresh-clone replay from `3162520`. Diagnostic implementation `c2a6163` and budget freeze `639d592`. E0–E6 ran at `639d592`. Screening ran at `c72d662`, and the matched control retry, mesh demo and final numerical regression ran at `00c2291`.
- Full verification at `00c2291` returned **589 passed, 10 skipped in 131.82 s**. The expected skip reasons were one missing-FEniCSx-path test and nine explicitly enabled GPU tests. The no-Torch subset returned **36 passed in 7.06 s**. The FEM convergence demo reproduced the preceding L² and H¹ series. The diagnostic checkpoint resume test compared uninterrupted and resumed parameters exactly.
- Diagnostic manifest SHA-256 `024b8cf24309b319e5618cba4fc211b032a6206a38d25096c8539e389c97cabd`. Hypothesis manifest `b62948ef9576477e546255ed44bbef46696729c4f03d7db3a9821ece00a01862`. Matched-control manifest `e7c723d6aa0c15bbe3a420ad2579b0dd052b12c503e4c56bb25c0e907e955fe2`. The renderer verifies all three manifests and selected field archives using the input receipt.

Set `RUN` to the research run root and `ARCHIVE` to the original ignored `outputs/pignn_potential_20261125.3kIIpj` directory. Use the respective clean committed revisions above for numerical reproduction. Use fresh output directories. The archived replay, budget and diagnosis commands are recorded in the preceding phase reports.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg UCX_TLS=self
python scripts/run_pignn_research.py hypotheses --config experiments/scalar_showcase_protocol.json --diagnosis "$RUN/diagnostics/manifest.json" --output "$RUN/hypotheses_replay"
python scripts/compare_pignn_research.py --diagnosis "$RUN/diagnostics/manifest.json" --sha256 024b8cf24309b319e5618cba4fc211b032a6206a38d25096c8539e389c97cabd --output "$RUN/controls_replay"
python scripts/render_pignn_showcase.py --receipt "$RUN/showcase_receipt.json" --output "$RUN/showcase_replay"
checkpoint="$RUN/diagnostics/matched_baseline_seed_0/checkpoint.pt"
python scripts/demo_scalar_pignn.py --checkpoint "$checkpoint" --sha256 "$(sha256sum "$checkpoint" | cut -d ' ' -f1)" --mesh "$RUN/demo_mesh.json" --case "$RUN/demo_case.json" --resolution 11 --output "$RUN/demo_replay"
python -m pytest -q
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/final_convergence_replay"
```

## Tiers and remaining decisions

| Tier | Status |
| --- | --- |
| 1 | Reached. Verified FEM, reproducible failure anatomy, scoped matched baselines, checksum-verified plots and tables. |
| 2 | Unreached. Raw L0 fails at both trained resolutions. |
| 3 | Unreached. Raw L0 fails at the finer development resolutions. Existing locked run remains sealed. Because this new dev design includes airfoils, the old protocol can test disjoint physical identities but its airfoil cases would no longer represent an unseen family for this cohort. |
| 4 | Unreached. No qualified locked accuracy or matched acceleration claim. |

Scope differences from the full ladder brief are explicit. Timing was possible on the local CPU only. E1 used two representative cases. The broad E2 ladder and all matched baselines use seed 0, with three seeds for the two screening rounds. Longest fitting was on isolated cases. Existing maximum-error gates took precedence over the conflicting diagnostic-only wording. The full checkerboard of architectures, controls and five-seed training was not run after the two-round stop. No Track B, C or D switch was made. The next decision is whether to authorize further raw L0 conditioning/architecture trials or select a fallback track.
