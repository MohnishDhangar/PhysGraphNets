# Flow PIGNN M1 on 28 November 2026

## Scope and source

The local feature branch `feature/flow-pignn-m1-contract-rollout` starts at
`33383548f9f40d33450273c3d997a8783dd6e16c`, verified against GitHub. The smoke
and tests ran at implementation commit
`b5abfc75c80891237ff87a1a49e2d3fdd65af00c` with source fingerprint
`35fbd4125ede77a1deffdcd67f39aca0eaf8d60c7d2d47abeecaa497c941c18f`.
The M1 config SHA-256 is
`fc9216fbbb05eeda91eb4bed8135bb7fe84f879425e225ee82f72a80ee02e15e`.
The historical screen and prepared Oseen qualification checksums also verified.
The requested `19_independent_pignn_audit_20261128.md` was absent from the
pinned checkout and workspace. Reports 17 and 18 and the pinned archive
manifests supplied the prior evidence.

The graph uses native P2 velocity and a vertex-only P1 absolute pressure
head. It evolves velocity by its learned derivative times the physical
step size and assigns exact essential velocity from the requested endpoint.
Inputs include relative edge displacements, a local length from element areas,
tag masks, live inlet data, time step, inverse Reynolds number, native state,
and pressure availability. Training-only RMS scales follow nondimensionalization
with case speed and length. The graph has no learned vertex IDs. On the
smoke setting it has width 24 and depth 3. The recorded development setting
is width 96 and depth 12.

Oseen training data and graph outputs use the zero outlet pressure trace.
The BDF2 archive uses the natural zero Laplacian conormal convention. A
seeded wake receives the raw BDF2 initial pressure. Native BDF2 values remain
unchanged for evaluation. Pressure differences cancel an additive gauge,
while the FE pressure metric compares raw values exactly as in the prior
screen. A natural outlet trace and a zero Dirichlet trace are different
discrete conditions. The contract also supports a pressure-mass-weighted
mean-zero field. Initial pressure is unavailable at cold startup.

The supervised objective is the consistent FE squared mass error divided
by area, after scaling velocity error by inlet reference speed and pressure
error by its square. The third arm adds weight 0.1 times
`sum_i (Bu)_i² / m_i * (L/U)² / area`, with the existing native FE
divergence matrix and lumped P1 pressure mass. A SciPy comparison and
directional finite difference check verify the value and gradient. Force
and momentum residual are pending as training losses. All comparisons
use the existing force and flux diagnostics.

Each fit had two epochs, seed 12, Adam learning rate 0.002, one training
identity and one distinct validation identity. Each contributed six
contiguous 0.02 s samples in startup and wake. The two-step variants use
their own first predictions as the next state. The same-geometry remesh
split and graph path are covered in tests. No native independently archived
remesh trajectory of either smoke-training identity was available for
scientific scoring. The DFG case was excluded from fit and checkpoint
selection. Its geometry is a distinct identity in the same cylinder family.
The historical checkpoint comparator was fit previously on both smoke
geometries, as recorded in report 17.

## Reproduce

The tested host was an AMD Ryzen 5 5600H, one MPI rank and one configured
BLAS, OpenMP and Torch thread, float64, Python 3.12.13, Torch 2.10.0+cpu,
DOLFINx 0.10.0 and PETSc 3.25.6. The CPU affinity exposed 12 logical CPUs.
The test cases use the same level-8 mesh with 17,256 velocity and 2,240
pressure DOFs. The archived BDF2 timestep is 0.005 s. Eight solved outputs
per window are spaced 0.02 s apart. Startup ran from 0 to 0.16 s. Wake ran
from an archived state at 6 s through 6.16 s. Each cold arm ran twice in
alternating order. Reused-model timings cover one in-memory replay per new
arm and window. Two cold repeats are insufficient for a meaningful p95.

From the feature checkout with the verified inputs already staged locally:

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-m1-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
mkdir -p outputs
run="$(mktemp -d outputs/flow_pignn_m1.XXXXXX)"
"$py" -m pytest -q tests/test_flow_model_screen.py
"$py" -m pytest -q tests/test_flow_pignn_contract.py tests/test_flow_pignn_model.py tests/test_flow_pignn_training.py
timeout 240s "$py" scripts/run_flow_pignn_dev.py \
  --config configs/experiments/flow_pignn_dev_v1.json --smoke \
  --archive-root ../../outputs/cylinder_full_qualification_20261112 \
  --fixture-root ../../outputs/flow_acceleration_cpu_20261128/model_screen.j0xyWa/benchmark \
  --output "$run/screen"
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

Observed artifacts are in ignored `outputs/flow_pignn_m1.3i9ifj` in the
feature checkout. `screen/manifest.json` has solver versions, timings,
attempt status, per-time fields and diagnostics, peak process RSS, input
and checkpoint checksums and archive sizes. `screen/split.json` has
identity and ordering hashes, pressure availability and exact physical
times. The split digest is
`b3f0adbac90749cdf72b289f6fabae4d9f96b6db1bde93fede43824e2b6b49a8`.
Offline label generation reused the historical artifacts, with original
generation times and file sizes listed in the manifest. The online timer
starts from a prepared archive input packet on an in-memory mesh. It
includes packet read, arm setup, native rollout or solve, checks and
archive output. Independent reference extraction and relative error
scoring are offline. Numerical controls retain their historical aggregate
setup and advance/check stage timers. The new arms separate checkpoint
load, graph and monitor construction, forward rollout, checks and output.
Recovery was absent, with failures recorded explicitly.

## Bounded results

The limits are 5% for both FE fields and all three observables,
`1e-12` for prescribed nodal traces, `0.00205` for absolute flux,
and `0.02` for weak divergence. Only arms passing all checks can
enter the speed comparison. Advancement requires a 2× median speedup
in both windows. The manifest retains all raw rows with sample counts.

Smoke status `bounded_screen_complete`. Wall time 214.74 s, 36 cold attempts, 6 reused-graph repeats. Manifest SHA-256 `2e4281b6d2176d9ad8b0dda8e8c7a6bebd9560984906bb327cc7a6bfef79f924`.

| Arm | Startup median s | Wake median s | Worst velocity / pressure FE error | Worst lift error | Both windows accurate |
| --- | ---: | ---: | ---: | ---: | --- |
| persistence | 0.561 | 0.544 | 99.90% / 100.00% | 89.10% | No |
| meshgraph | 0.847 | 0.832 | 47.98% / 96.86% | 91.10% | No |
| coarse_native | 1.351 | 0.948 | 37.75% / 32.19% | 52.63% | No |
| fine_oseen | 1.614 | 2.112 | 0.08% / 0.16% | 0.34% | No |
| fine_oseen_projected | 1.933 | 2.356 | 0.08% / 0.16% | 0.33% | Yes |
| fine_bdf2 | 10.832 | 24.266 | 0.00% / 0.00% | 0.00% | Yes |
| teacher | 2.619 | 2.136 | 32.99% / 96.40% | 41.74% | No |
| unrolled | 2.210 | 2.139 | 91.55% / 125.30% | 44.15% | No |
| unrolled_divergence | 2.258 | 2.176 | 87.55% / 125.05% | 45.48% | No |

Fastest accuracy-qualified numerical arms by window fine_oseen_projected, fine_oseen_projected.

| Fit | Parameters | Fit s | Best epoch | Validation FE objective | Checkpoint SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| teacher | 15819 | 17.76 | 2 | 0.00772117 | `12933555170b82a419dbcb424d84b57a8f6f4667d502628a02e504a696f78338` |
| unrolled | 15819 | 27.03 | 2 | 0.0200185 | `c946dc74a03a55fd240e3818b354251633f2a447b09a75f16d6f9a45957fdedd` |
| unrolled_divergence | 15819 | 27.97 | 2 | 0.020238 | `a3d23e21ed590deac9a05c92fc70422abeeefd96045db68250715d9fd31e05cf` |

### Raw cold requests

Errors are percentages except absolute flux and weak divergence. Failed checks are reported individually. Window 0 is startup. Window 1 is the seeded wake.

| Window | Repeat | Arm | Seconds | P2 u | P1 p | Drag | Lift | Signed Δp | Flux | Weak div | Failed checks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | persistence | 0.622 | 99.90% | 100.00% | 7.03% | 0.05% | 100.53% | 2.57e-02 | 3.75e-01 | fields, observables, flux, divergence |
| 0 | 0 | meshgraph | 0.853 | 47.98% | 96.86% | 5.03% | 2.73% | 100.21% | 2.03e-02 | 3.75e-01 | fields, observables, flux, divergence |
| 0 | 0 | coarse_native | 1.825 | 2.75% | 1.74% | 0.36% | 0.03% | 5.79% | 9.16e-05 | 4.81e-02 | observables, divergence |
| 0 | 0 | fine_oseen | 1.650 | 0.06% | 0.01% | 0.00% | 0.00% | 0.28% | 1.76e-05 | 1.01e-03 | None |
| 0 | 0 | fine_oseen_projected | 1.949 | 0.05% | 0.01% | 0.00% | 0.00% | 0.28% | 1.39e-17 | 4.06e-16 | None |
| 0 | 0 | fine_bdf2 | 10.628 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 4.56e-15 | 3.72e-12 | None |
| 0 | 0 | teacher | 3.075 | 32.99% | 72.46% | 5.40% | 2.90% | 100.58% | 1.61e-02 | 4.11e-01 | fields, observables, flux, divergence |
| 0 | 0 | unrolled | 2.113 | 91.55% | 58.53% | 7.18% | 2.63% | 101.80% | 1.17e-02 | 3.95e-01 | fields, observables, flux, divergence |
| 0 | 0 | unrolled_divergence | 2.225 | 87.55% | 58.98% | 6.97% | 5.32% | 101.67% | 1.57e-02 | 4.85e-01 | fields, observables, flux, divergence |
| 0 | 1 | unrolled_divergence | 2.290 | 87.55% | 58.98% | 6.97% | 5.32% | 101.67% | 1.57e-02 | 4.85e-01 | fields, observables, flux, divergence |
| 0 | 1 | unrolled | 2.308 | 91.55% | 58.53% | 7.18% | 2.63% | 101.80% | 1.17e-02 | 3.95e-01 | fields, observables, flux, divergence |
| 0 | 1 | teacher | 2.164 | 32.99% | 72.46% | 5.40% | 2.90% | 100.58% | 1.61e-02 | 4.11e-01 | fields, observables, flux, divergence |
| 0 | 1 | fine_bdf2 | 11.037 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 4.56e-15 | 3.72e-12 | None |
| 0 | 1 | fine_oseen_projected | 1.917 | 0.05% | 0.01% | 0.00% | 0.00% | 0.28% | 1.39e-17 | 4.06e-16 | None |
| 0 | 1 | fine_oseen | 1.577 | 0.06% | 0.01% | 0.00% | 0.00% | 0.28% | 1.76e-05 | 1.01e-03 | None |
| 0 | 1 | coarse_native | 0.877 | 2.75% | 1.74% | 0.36% | 0.03% | 5.79% | 9.16e-05 | 4.81e-02 | observables, divergence |
| 0 | 1 | meshgraph | 0.842 | 47.98% | 96.86% | 5.03% | 2.73% | 100.21% | 2.03e-02 | 3.75e-01 | fields, observables, flux, divergence |
| 0 | 1 | persistence | 0.501 | 99.90% | 100.00% | 7.03% | 0.05% | 100.53% | 2.57e-02 | 3.75e-01 | fields, observables, flux, divergence |
| 1 | 0 | persistence | 0.549 | 32.76% | 25.05% | 4.31% | 89.10% | 99.11% | 1.88e-02 | 2.73e-01 | fields, observables, flux, divergence |
| 1 | 0 | meshgraph | 0.833 | 30.82% | 24.79% | 2.78% | 91.10% | 106.71% | 5.86e-03 | 5.32e-01 | fields, observables, flux, divergence |
| 1 | 0 | coarse_native | 0.983 | 37.75% | 32.19% | 7.46% | 52.63% | 13.85% | 1.07e-04 | 4.02e-01 | fields, observables, divergence |
| 1 | 0 | fine_oseen | 2.137 | 0.08% | 0.16% | 0.01% | 0.34% | 0.24% | 2.30e-04 | 2.39e-02 | divergence |
| 1 | 0 | fine_oseen_projected | 2.301 | 0.08% | 0.16% | 0.01% | 0.33% | 0.24% | 1.67e-16 | 5.45e-15 | None |
| 1 | 0 | fine_bdf2 | 23.995 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.94e-16 | 4.77e-12 | None |
| 1 | 0 | teacher | 2.168 | 32.59% | 96.40% | 25.38% | 41.74% | 738.63% | 4.13e-02 | 6.14e-01 | fields, observables, flux, divergence |
| 1 | 0 | unrolled | 2.141 | 32.45% | 125.30% | 35.75% | 44.15% | 944.49% | 1.88e-02 | 3.84e-01 | fields, observables, flux, divergence |
| 1 | 0 | unrolled_divergence | 2.192 | 32.53% | 125.05% | 35.50% | 45.48% | 945.30% | 1.74e-02 | 4.59e-01 | fields, observables, flux, divergence |
| 1 | 1 | unrolled_divergence | 2.160 | 32.53% | 125.05% | 35.50% | 45.48% | 945.30% | 1.74e-02 | 4.59e-01 | fields, observables, flux, divergence |
| 1 | 1 | unrolled | 2.136 | 32.45% | 125.30% | 35.75% | 44.15% | 944.49% | 1.88e-02 | 3.84e-01 | fields, observables, flux, divergence |
| 1 | 1 | teacher | 2.105 | 32.59% | 96.40% | 25.38% | 41.74% | 738.63% | 4.13e-02 | 6.14e-01 | fields, observables, flux, divergence |
| 1 | 1 | fine_bdf2 | 24.536 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.94e-16 | 4.77e-12 | None |
| 1 | 1 | fine_oseen_projected | 2.410 | 0.08% | 0.16% | 0.01% | 0.33% | 0.24% | 1.67e-16 | 5.45e-15 | None |
| 1 | 1 | fine_oseen | 2.088 | 0.08% | 0.16% | 0.01% | 0.34% | 0.24% | 2.30e-04 | 2.39e-02 | divergence |
| 1 | 1 | coarse_native | 0.914 | 37.75% | 32.19% | 7.46% | 52.63% | 13.85% | 1.07e-04 | 4.02e-01 | fields, observables, divergence |
| 1 | 1 | meshgraph | 0.831 | 30.82% | 24.79% | 2.78% | 91.10% | 106.71% | 5.86e-03 | 5.32e-01 | fields, observables, flux, divergence |
| 1 | 1 | persistence | 0.538 | 32.76% | 25.05% | 4.31% | 89.10% | 99.11% | 1.88e-02 | 2.73e-01 | fields, observables, flux, divergence |

| Window | Reusable graph arm | Seconds | Passed accuracy |
| --- | --- | ---: | --- |
| 0 | teacher | 1.677 | No |
| 0 | unrolled | 1.680 | No |
| 0 | unrolled_divergence | 1.759 | No |
| 1 | teacher | 1.700 | No |
| 1 | unrolled | 1.613 | No |
| 1 | unrolled_divergence | 1.615 | No |

## Interpretation and next gate

**No PIGNN qualified.** All new graph arms imposed exact essential velocity
but failed fields, force or signed pressure observables, flux and weak
divergence. The divergence-weighted run reached 0.485 startup and 0.459 wake
weak divergence. The equally unrolled supervised run reached 0.395 and
0.384. This ablation did not show a continuity improvement. It used one
weight, one seed and a two-epoch budget. The loss value and derivative passed
the FE checks independently of the rollout result.

The teacher-forced arm's worst P2 field error was 32.99%. The two-step arm's
startup error rose to 91.55%. In wake, pressure error exceeded 125% in both
new unrolled arms while the teacher arm had 96.40%. The new models saw
pressure-available training inputs only. The cold request exercised the
absent-pressure input, and the seeded wake presented natural-traction
pressure to a model trained on zero-outlet pressure. The archived wake
seed outlet values ranged from `−1.99e-3` to `2.02e-3` m²/s². Those are concrete
training and evaluation differences. This run does not isolate their share
of the errors. The held-out reference has 4,148 cells. Peak process RSS
across requests was 1.72 GB. Process RSS includes the earlier training and
can retain its high-water mark.

Fine Oseen with projection supplied the passing baseline in both windows.
Its median times imply speed limits of about 0.97 and 1.18 s for advancement.
Even retained graph workers took 1.61–1.76 s at current accuracy. Forward
processing dominates those runs. The tested graph should not advance to
a larger capacity or a full rollout on this evidence.

1. **Next test, coarse solver-in-loop closure.** Use the existing native
   coarse Oseen control, train through short free wake evolution, and score
   pressure, force and conservation on a disjoint cohort. Measure the coarse
   solve and reconstruction before training to see whether sufficient online
   time remains for the closure. Prior wake evidence identifies coarse
   evolution as a source of error. [Wake diagnosis](17_common_mesh_model_screen.md)
2. **Direct-model diagnostic.** If there is a viable latency budget, add
   independent examples with a real missing-pressure initial frame and test
   a single pressure-convention-aligned training and scoring contract.
   Compare one- and two-step training at the same validation horizon before
   increasing either budget. Include an archived native remesh and a
   geometry outside the existing cylinder variations.
3. **Multiscale model.** Reconsider BSMS if a direct model reaches the
   accuracy requirements and profiling identifies graph resolution or
   message depth as the latency limit. Level-16 and level-32 graph
   scalability and general-mesh runtime remain unmeasured.

The 8 s numerical qualification remains separate and pending. No full
trajectory was launched in M1. For budgeting only, the three level-32
Oseen trajectories total 5,600 steps. Scaling the measured 41.43 min and
6.11 GB finest trajectory by that step count gives about 1.21 single-core
elapsed hours and 10.7 GB for those three. Adding two smaller trajectories
is roughly 1.6–2.2 CPU-hours and 13 GB for Oseen alone, assuming the measured
level-16 rate and proportional native field size. The independent fine
BDF2 trajectory is additional. Its historical startup extrapolation was
17.5 hours, and its developed-wake cost is unverified at level 32. A
3,200-frame float64 archive of velocity, pressure and velocity reactions
would contain about 12.2 GB of raw arrays before compression, metadata
and restart history. Reserve roughly 30 GB for both sets of work with
headroom if keeping that independent archive. A reviewed run needs pinned separate workers and output
directories, all native velocity and pressure times, history needed
for restart, forces, mass and momentum checks, and reference comparison
at all 3,200 solved times. The frozen Oseen config SHA-256 is
`8f77907d1fadd605b258a8f47efafae3ed3bc144b0aa0a42b430b5cab84c3390`.
[Separate Oseen schedule](../../configs/qualification/cylinder_oseen_refinement_01.json)

## Verification

| Check | Result |
| --- | --- |
| Historical flow screen tests | 6 passed |
| M1 contract, model and training tests | 8 passed |
| Full CPU/FEniCSx test suite | 675 passed, 10 skipped |
| M1 suite with Torch import blocked | 4 passed, 4 Torch-only tests skipped |
| Scalar sine convergence at sizes 8, 16 and 32 | Exit 0. L² slopes 1.97 and 1.99. H¹ slopes 0.99 and 1.00. |
| Bounded CPU smoke, 240 s cap | Exit 0. All 36 cold requests and six reusable graph requests completed. Every learned arm failed the accuracy gate. |

Full-suite skips cover nine explicit real GPU tests and the deliberately
missing-FEniCSx test in a configured FEniCSx environment. The focused tests
verify positive oriented cells, nonzero essential traces at two times,
pressure availability and datum, vertex permutation equivariance, verified
weak divergence gradients, deterministic fitted weights and disjoint
splits. Native force parity and exact output projection traces remain
covered by the historical focused suite.
