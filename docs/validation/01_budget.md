# Scalar PIGNN protocol and compute budget

25 November 2026. Budget from a local one-thread pilot on AMD Ryzen 5 5600H, Python 3.12.13 and CPU Torch 2.10.0, float64. The pilot averages 12 full-batch Adam updates over one problem from each family at each resolution, including two development-score evaluations. Peak process RSS was 404,328,448 bytes. Linux process RSS includes the interpreter and evaluation.

| Hardware | n=3 seconds / epoch | n=5 | n=7 | Scope |
| --- | ---: | ---: | ---: | --- |
| Local Ryzen 5 5600H CPU | 0.01635 | 0.02838 | 0.05547 | Five cases, one thread |
| RX 6500M / ROCm | — | — | — | Current reference environment is CPU Torch |
| RTX 3050 machine | — | — | — | Access unavailable from this checkout |
| 28-core lab machine | — | — | — | Access unavailable from this checkout |
| Paid cloud | — | — | — | No spend or run |

```bash
python scripts/run_pignn_research.py budget --config experiments/scalar_showcase_protocol.json --output "$RUN/budget"
```

## Pools and acceptance

The generator makes 100 training and 20 development identities, respectively 20 and 4 per square, graded square, annulus, cylinder-section and airfoil-exterior family. Grading is a mesh category and is excluded from physical identity. Each problem keeps one split at every level. The development grid uses 3, 5, 7 and 9. Square cases sample affine, sinusoidal and heterogeneous scalar coefficients. The other geometries use a quadratic plus smooth wave manufactured solution, positive quadratic conductivity, positive reaction, and diversified Dirichlet and conormal data. Manufacturing uses the analytic product rule and the exact boundary normal on each actual facet. Numerical or analytical solution values are unavailable to the L0 optimizer and selection score.

The generated pool SHA-256 is `70cc41985883661e9428d0c409c128e7146cbe840f92e121290d816646bc0660`. The experiment protocol SHA-256 is `5e41d874f68e37e6385e50c685e22dedd0307cf8778ff61f895ec5d6f646a876`. The 25 November locked protocol SHA-256 remains `b1921e865f5ff99b9919954fd669626f3e227c5b8e6eee12d3b29877e59878ad`. Overlap checks use only case specifications and canonical physical hashes. The distinct randomized train/dev distributions and resolution grid differ from the hand-selected locked protocol. There are no locked predictions or labels in this workflow.

All five final development seeds must pass every trained and unseen resolution before the locked evaluation. Limits are mean/max relative FEM L² 0.05/0.10, H¹ seminorm 0.20/0.40, and 1e-12 maximum Dirichlet deviation. In practice exact-prescription masks yield zero. Selection uses minimum mean normalized mass-residual loss across the fixed development grid, choosing the earliest tie. FEM-reference rankings and error anatomy remain diagnostics. Tier 1 is verified FEM and failure characterization. Tiers 2 and 3 require separate raw L0 qualification at trained and finer resolutions. Tier 4 adds matched-accuracy, inference-inclusive hardware timing.

## Bounded rounds

E1 allows 300 Adam, 120 outer L-BFGS and 1,500 CG iterations. E2 uses nested subsets and a fixed n=3 anchor, with a separate 3/5 comparison and a 100-instance run. Its per-run fitting caps are 36–100 seconds. The 4,096-epoch ceiling is for the isolated case only. Every interrupted budget retains its completed epochs. Three replicated comparison seeds use ten interleaved cases at two resolutions. They are a bounded hypothesis cohort from the 100-instance pool. This cohort provides a screening experiment before any full-pool five-seed qualification.

| Hypothesis | First test | Fit cap |
| --- | --- | --- |
| H1 | 100 vs 250 Adam epochs, same setup | 100 s per seed × 3 |
| H2 | Fixed weights proportional to inverse initial mass residual, clipped to [0.1, 10] and rescaled to mean one | 100 s per seed × 3 |
| H3 | Sparse nodal conditioning comparison in E1 before any network preconditioner ablation | E1 limits above |
| H4 | Spectral and diameter audit before changing the architecture | No architecture run until after E0–E6 |
| H5 | Existing correction controls only until the primary-track decision | No training allocation |
| H6 | E2 nested sizes and resolution comparison | E2 caps above |
| H7 | Capacity only after checking H1–H4 | No initial sweep allocation |

A candidate must halve n=7 mean H¹ without worsening n=3 against the matched three-seed reference. Two consecutive unpromising rounds end further hypothesis work pending a user decision. The extra resolution and label-class diagnostics never relax eligibility.
