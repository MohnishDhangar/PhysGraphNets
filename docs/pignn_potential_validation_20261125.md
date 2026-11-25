# Scalar PIGNN Potential Validation

25 November 2026 · CPU float64 · base revision `6f41d5c` with local source changes

## Software verification

The new regressions exposed 10 failures before the qualification fixes. The runner now requires the complete validation grid for each variant, checks holdout identity overlap against every resolved variant, and rejects empty criteria, duplicate case names, and incomplete or invalid results.

The signed elementwise potential reuses the weak-form element matrices and the volume and Neumann loads. Tests matched its free gradient to the independent assembled residual and matched its energy gap to the exact dense dual norm. They covered nonzero Dirichlet constraints, a mixed-boundary diffusion–reaction case, finite-difference gradients, checkpoint resume, label-free training, and evaluation above 1,024 free degrees of freedom with Cholesky disabled. [Derivation and training contract](technical_decisions.md)

The focused suite passed **51 tests**. The full FEniCSx and CPU-Torch suite passed **581 tests with 10 skips** in 135.22 seconds. One skip covers the missing-FEniCSx path and nine require an explicit GPU run. The optional-ML-free CPU environment passed **36 targeted tests**. The potential CLI smoke passed with zero boundary error and reduced its signed training objective from 0.172278 to −0.100234. The archived source replay reproduced the saved smoke prediction arrays exactly. The committed tree includes only the workflow among the 14 PIGNN source, configuration, test, and workflow files checked. The source archive contains all 14. Clean-checkout release and hosted CI validation remain outstanding. [Full pytest log](../outputs/pignn_potential_20261125.3kIIpj/pytest.log) · [Base CPU log](../outputs/pignn_potential_20261125.3kIIpj/base_cpu_pytest.log) · [Smoke manifest](../outputs/pignn_potential_20261125.3kIIpj/smoke/manifest.json) · [Archive replay manifest](../outputs/pignn_potential_20261125.3kIIpj/snapshot_smoke/manifest.json)

| Sine case `n` | Triangles | Relative L² | Relative H¹ seminorm |
| ---: | ---: | ---: | ---: |
| 8 | 128 | 0.042212 | 0.194378 |
| 16 | 512 | 0.010751 | 0.097926 |
| 32 | 2,048 | 0.002701 | 0.049056 |

The FEM rates remained approximately second order in L² and first order in H¹. [Convergence manifest](../outputs/pignn_potential_20261125.3kIIpj/convergence/convergence_manifest.json)

## Controlled validation design

Both variants used the same geometry-normalized `general_global` network, identity-balanced input normalization, width 16, depth 2, Adam at 0.003, 100 epochs, five seeds, and zero inference correction steps. Training used nine physical identities at `n=3,5`. Validation used six disjoint square, annulus and cylinder identities at `n=3,5,7`, giving 90 validation fields per variant. `n=3,5` test physical-instance shifts at seen resolutions. `n=7` adds resolution extrapolation. The category labels describe representative shifts in these manufactured cases, several of which vary more than one factor.

Both selected checkpoints by the mean normalized mass-residual loss on validation samples. The two training objectives were the mass residual and the signed elementwise potential. The mass-residual selection criterion was common to both and can favor checkpoints with lower mass-residual scores. Independent FEM and analytical errors were computed after checkpoint selection. Each run records the common per-case residual as the square root of its mass loss, together with flux, conservation, timings, physical identity, mesh counts and peak RSS. The numerical-only comparison uses four Jacobi steps from a constrained zero start. [Validation config](../configs/experiments/pignn_potential_validation_20261125.json) · [Protocol and provenance preflight](../outputs/pignn_potential_20261125.3kIIpj/protocol_preflight.json)

## Validation failed for both objectives

| Resolution | Mass residual L² mean / max | Potential L² mean / max | Mass residual H¹ mean / max | Potential H¹ mean / max |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.16723 / 0.48421 | 0.15598 / 0.48116 | 0.64983 / 1.45182 | 0.59148 / 1.49016 |
| 5 | 0.21909 / 0.51411 | 0.20078 / 0.56689 | 0.94619 / 1.70217 | 0.95469 / 2.17358 |
| 7 | 0.25438 / 0.50331 | 0.22744 / 0.61396 | 1.32394 / 3.05226 | 1.31245 / 3.06276 |

Each variant passed **0 of 15** seed–resolution cells under the original relative FEM L² mean/max limits of 0.05/0.10 and H¹-seminorm limits of 0.20/0.40. Every field satisfied its prescribed Dirichlet values exactly. The potential lowered mean L² at all resolutions. At `n=7`, its mean L² improved by 10.6% and its mean H¹ improved by 0.9%. Its worst L² error increased at `n=5,7`. Both objectives had their worst `n=7` H¹ result on the graded mixed-boundary square. Across resolutions, mean H¹ improved from 1.0693 to 0.7177 in the forcing/coefficient category and deteriorated from 1.3075 to 1.4177 in the graded mixed-boundary category. Cylinder had the highest across-resolution mean H¹ for the potential variant at 1.3272. [All seed–resolution cells](../outputs/pignn_potential_20261125.3kIIpj/validation_by_seed_resolution.csv) · [Category results by resolution](../outputs/pignn_potential_20261125.3kIIpj/validation_by_category_resolution.csv)

The validation meshes reached 1,568 free degrees of freedom. At `n=7`, the independent FEM mean H¹ error against the analytical cases was 0.1058. The four-step numerical-only control had mean relative FEM H¹ of 3.2106. These are separate references for interpretation of the raw outputs. The study took 321.04 seconds end to end and peaked at 502,452,224 bytes of process RSS (479 MiB). The wall time includes source snapshots, diagnostics and plotting, and other verification commands ran during part of the study. These are run costs. [Main validation manifest](../outputs/pignn_potential_20261125.3kIIpj/validation/manifest.json)

The final holdout was **NOT RUN**. Its protocol was checksummed before training and preflight verified disjointness from current development and 20 historical locked PIGNN identities. The decision record includes the study source and manifest hashes and all ten checkpoint hashes. [Conditional holdout protocol](../configs/experiments/pignn_potential_locked_20261125.json) · [Qualification decision](../outputs/pignn_potential_20261125.3kIIpj/qualification_decision.json)

## Bounded fitting diagnostic

Cylinder was the most difficult family on average for the potential variant. The diagnostic used seed 0, the same network, and one `n=5` affine cylinder with radius 0.28 and Neumann conditions at the hole. The nearby validation identity changed diffusivity from 1.18 to 1.197. The supervised control used the existing Sobolev loss and FEM labels.

| Objective | 100-epoch train H¹ | 100-epoch nearby validation H¹ | 250-epoch train H¹ | 250-epoch nearby validation H¹ |
| --- | ---: | ---: | ---: | ---: |
| Mass residual | 0.2568 | 0.2594 | 0.0379 | 0.0389 |
| Elementwise potential | 0.2411 | 0.2412 | 0.0576 | 0.0579 |
| Supervised Sobolev | 0.2479 | 0.2479 | 0.0599 | 0.0602 |

For that exact training identity and seed, the 100-epoch shared models had relative FEM H¹ errors of 1.6092 (mass) and 2.1719 (potential). At the same budget, single-instance training reduced both errors substantially. Extending the isolated runs to 250 epochs reduced them further, and the supervised control followed the same pattern. The network can represent this example. The evidence points to the shared fitting problem and optimization budget as immediate constraints. A single nearby cylinder pair cannot establish the capacity needed for the whole distribution or identify a cause of mesh-transfer failure. [100-epoch mass](../outputs/pignn_potential_20261125.3kIIpj/fit_100_mass/manifest.json) · [100-epoch potential](../outputs/pignn_potential_20261125.3kIIpj/fit_100_potential/manifest.json) · [100-epoch supervised](../outputs/pignn_potential_20261125.3kIIpj/fit_100_supervised/manifest.json) · [250-epoch mass](../outputs/pignn_potential_20261125.3kIIpj/fit_mass/manifest.json) · [250-epoch potential](../outputs/pignn_potential_20261125.3kIIpj/fit_potential/manifest.json) · [250-epoch supervised](../outputs/pignn_potential_20261125.3kIIpj/fit_supervised/manifest.json)

## Reproduction commands

The run used Python 3.12.13 on an AMD Ryzen 5 5600H with one Torch and BLAS thread. Use a fresh output directory for each run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg PYTHONPATH=src
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-pignn-mpl.XXXXXX)"
run_dir="$(mktemp -d outputs/pignn_potential_replay.XXXXXX)"
.fenicsx-env/bin/python -m pytest -q
.fenicsx-env/bin/python scripts/mesh_convergence.py --sizes 8 16 32 --output "$run_dir/convergence"
.fenicsx-env/bin/python scripts/run_pignn.py --config configs/experiments/pignn_potential_smoke_20261125.json --output "$run_dir/smoke"
.fenicsx-env/bin/python scripts/run_pignn_study.py --config configs/experiments/pignn_potential_validation_20261125.json --output "$run_dir/validation"
```
