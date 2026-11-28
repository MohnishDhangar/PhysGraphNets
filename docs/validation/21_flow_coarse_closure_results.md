# Coarse Oseen graph closure rollout experiment

This increment tests the next action from the [M1 results](20_flow_pignn_m1_results.md). A paired latency preflight measured the coarse numerical path before fitting a three-parameter graph closure through the actual coarse Oseen integrator. All timings here cover short level-8 requests on the published DFG cylinder. The outputs are eight native P2/P1 frames at 0.02 s intervals in each window. Startup begins at zero and the wake is seeded from the archives at 6 s. The full 8 s run remains outside this experiment.

## Latency preflight

The runtime was the Ryzen 5 5600H with one CPU thread requested and one float64 MPI rank, Python 3.12.13, DOLFINx 0.10.0 and PETSc 3.25.6. The measured timer starts at prepared request-packet read and includes solver and map setup, output checks and serialization. Independent archive preparation and comparison are outside the timer.

The fine target space puts P1 vertices first in the P2 point array. The shared transfer locates each P2 point once and uses the vertex subset for P1 weights. Both fields retain their native shape functions. The separate and shared output arrays were bitwise equal in all eight pairs. Median map setup declined from 0.274 to 0.215 s at startup and 0.281 to 0.218 s in the wake. Fine monitoring setup alone took about 0.45 s in the coarse arm. This includes reusable native FE geometry and force, flux and continuity operators.

| Window | Fine Oseen + projection | Coarse separate maps | Coarse shared map | 2× deadline | Remaining headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup | 1.951 s | 0.897 s | 0.844 s | 0.975 s | 0.131 s |
| Seeded wake | 2.456 s | 0.918 s | 0.862 s | 1.228 s | 0.366 s |

Four repeats per arm and window yielded 24 cold requests. Fine Oseen with projection passed every accuracy gate. At least 0.040 s headroom was required in each window before fitting. Both passed that latency precondition. This is evidence of a latency opportunity. Coarse numerical fields still failed physical accuracy.

The preflight ran at `77452d0e339e96d7c603ab22fddbbd97c5a87cbd`, source fingerprint `b4a95525a93360a6f321f09b660fafde270748dff92b958fe38351e36b2ca2ae`, config SHA-256 `173025699ad4cd0ea3f180eac95dd57afc43d1dce99436815fa0a7f1f838dfe3`. The local manifest is `outputs/flow_coarse_headroom.PR9lhT/manifest.json`.

## Fitted correction

For each unoriented pair of native coarse P2 DOFs in an element, construct the velocity jump, the magnitude of the mean velocity along the edge and the velocity jump along the edge. The three edge fluxes are the jump, the jump weighted by the mean normal speed magnitude and the along-edge component of the latter flux. All velocity inputs use the case speed scale. Metric edge weights are proportional to edge length. Opposite edge contributions are added at the two ends. This makes the correction's action on a constant test velocity zero. Each basis load is normalized in Euclidean DOF norm. Their learned linear combination is scaled by the coarse explicit advective load norm, then capped at 0.35 times that norm. The existing SplitFlow hook subtracts the correction from the momentum right-hand side using its BE or BDF2 step factor. The solver still applies its velocity trace and pressure correction.

A bounded Powell fit scores the numerical solution after each sequence of six steps using the sum of squared relative FE velocity and pressure errors and fixed-scale drag, lift and signed pressure-difference RMS errors, averaged across startup and wake. It searches three coefficients in `[-0.5, 0.5]`, with at most 32 objective evaluations. Targets remain outside the numerical update. The first two P2/P1 frames of each fit window provide the seed and history; the solver then advances its own states. The archived source for fitting and validation is the same prepared Oseen scheme and zero outlet pressure convention as the coarse rollout. Each role uses a distinct cylinder center, radius and peak speed. The published DFG geometry is excluded from fitting and validation. In the held-out replay both coarse arms start from the same independent coarse BDF2 history, using the existing outlet conversion, and are scored against independent fine BDF2.

The first shell invocation exited 1 at the fresh-output check because stdout was redirected into the requested experiment directory. It performed no fit or timed requests. Its error log is preserved at `outputs/flow_coarse_closure.uNGXqV/closure.log`. The valid invocation below uses a separate subdirectory.

## Reproduce

Run from the branch checkout with the historical archives in the recorded root paths. Use the tested commits above and below to reproduce the two pinned runs.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-closure-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/flow_coarse_replay.XXXXXX)"
timeout 90s "$py" scripts/run_flow_coarse_headroom.py \
  --config configs/experiments/flow_coarse_headroom_v1.json \
  --archive-root ../../outputs/cylinder_full_qualification_20261112 \
  --output "$run/preflight"
timeout 120s "$py" scripts/run_flow_coarse_closure.py \
  --config configs/experiments/flow_coarse_closure_v1.json \
  --preflight "$run/preflight/manifest.json" \
  --archive-root ../../outputs/cylinder_full_qualification_20261112 \
  --fixture-root ../../outputs/flow_acceleration_cpu_20261128/model_screen.j0xyWa/benchmark \
  --output "$run/closure"
```

## Results

The bounded run completed in 47.56 s and recorded 24 cold requests. The 6.08 s fit used 32 objective evaluations and retained the best measured weights before the evaluation cap. The optimizer reported `Maximum number of function evaluations has been exceeded.`.

The fitted weights were `0.01723162, 0.02635285, -0.08633749`. The objective fell from 0.04082 to 0.01922 in training and from 0.04118 to 0.02419 on the distinct validation identity. The training and validation windows start from restricted fine history.

| Window | Arm | Median s | Velocity FE | Pressure FE | Lift RMS | Signed Δp RMS | Weak divergence | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Startup | fine_oseen_projected | 1.951 | 0.05% | 0.01% | 0.00% | 0.28% | 0.00000 | Yes |
| Startup | coarse_native | 0.848 | 2.75% | 1.74% | 0.03% | 5.79% | 0.04806 | No |
| Startup | coarse_closure | 0.885 | 2.75% | 1.74% | 0.03% | 5.78% | 0.04806 | No |
| Wake | fine_oseen_projected | 2.399 | 0.08% | 0.16% | 0.33% | 0.24% | 0.00000 | Yes |
| Wake | coarse_native | 0.843 | 37.75% | 32.19% | 52.63% | 13.85% | 0.40172 | No |
| Wake | coarse_closure | 0.869 | 37.70% | 32.36% | 52.64% | 15.04% | 0.41920 | No |

Startup closure runtime ratio before applying the accuracy gate was 2.20×. The correction callback took 10.05 ms median summed across all eight output steps. Across repeats it capped 0 steps. Failed checks were observables, divergence.
Wake closure runtime ratio before applying the accuracy gate was 2.76×. The correction callback took 10.23 ms median summed across all eight output steps. Across repeats it capped 0 steps. Failed checks were fields, observables, divergence.

The run used commit `c5f24a923f109f89c53826e1a57d93a9a725a70a`, source fingerprint `2a8b8df80901b042531927724bfd4a6eb0d1e1c089d024e66a56ea6b0844cf4f` and config SHA-256 `4df29c4b7c0be7aa6df0a262a1a16450fee35db3d3ee4f9b9a9c60a3b4c18ad9`. Checkpoint SHA-256 is `02cb8918f31941341ac3f604f7a9459531a2b49a9e155359336a708b73d0a330`. Manifest SHA-256 is `ac5d58c9cca47d8490434b09ec4653a7c807b3d1d7d60d0826b8c04119696ff6`.

The local manifest is `outputs/flow_coarse_closure.z03VF1/screen/manifest.json`. It retains all raw rows, physical output times, per-frame errors and all 32 optimization trials. Peak request process RSS was 0.69 GB, including the process high-water mark from setup and fitting.

## Fine-history diagnostic

A separate, non-ranking replay supplies both coarse arms with a one-time
restriction of the fine BDF2 history at 5.98 s and 6 s. Relifting the archived
coarse velocity at 6 s gives 36.72% FE error. Relifting the restricted fine
velocity instead gives 1.00%. Both arms then evolve their own states for the
eight requested outputs. Fine history is deliberately unavailable in the
ordinary coarse request.

| Wake arm with fine history | Velocity FE | Pressure FE | Lift RMS | Signed Δp RMS | Weak divergence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse native | 2.82% | 3.11% | 5.04% | 25.74% | 0.87659 |
| Coarse closure | 3.22% | 3.81% | 3.70% | 27.22% | 0.93115 |

Better initial history recovers the velocity accuracy in this short window.
With that seed the learned correction improves lift, while signed pressure
difference and continuity get worse. The initial diagnostic invocation
stopped at the archive level check because the level-8 input was passed
through the level-4 validation branch. The corrected replay verifies the
level-8 archive as fine data, then requests a coarse-step history interval
from it. The manifest, script and log are saved locally under
`outputs/flow_coarse_seed_diagnostic.9lu2Bg`. Replay with the same CPU
environment via
`"$py" outputs/flow_coarse_seed_diagnostic.9lu2Bg/replay.py "$run/seed_diagnostic"`
after creating that destination.

## Decision and verification

**The coarse graph closure did not qualify.** Its wall times fit within the
2× deadlines, but signed pressure difference and weak divergence missed
their gates at startup. Wake velocity, pressure, lift and divergence
remained outside tolerance. The reported wall-time ratios are latency
observations from failed requests. The paired fine Oseen with projection
remains the accepted numerical control for these two windows. Four repeats
per arm support a bounded median comparison. Deployment p95, accuracy on
other geometries, mesh scaling and full-horizon qualification remain open.

Hold the three-coefficient model at this budget. The fine-history diagnostic
separates two issues worth testing next. A candidate needs an inexpensive
way to carry a more accurate wake from its own coarse evolution. It also needs
a pressure and continuity strategy that addresses the remaining errors even
when velocity history is accurate. Measure the setup and application cost
of any such correction against the 0.13 s startup headroom before starting
a longer fit. The 6 s seeded replay does not establish a cold-start route
to the developed wake.

Focused closure, flow screen and prepared solver tests passed **21/21**.
The full CPU/FEniCSx suite passed **679** with **10 skips**. Nine skips require
real GPU hardware and one deliberately exercises missing FEniCSx. The
scalar convergence run at sizes 8, 16 and 32 exited 0 with observed L²
slopes 1.97 and 1.99 and H¹ slopes 0.99 and 1.00. The bounded preflight,
closure screen and corrected seed diagnostic each exited 0. The numerical
qualification protocols and previous reports are preserved.
