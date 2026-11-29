# M3 continuation. Level-16 memory replay and transfer decision

## 1. Decision

The level-16 reference preflight passed at the sealed measurement
revision. The first N1 startup profiling worker crossed the controller's
RSS ceiling **2.447 s into the timed request**. The exact application
ceiling was **880.86 MiB**. The external observer recorded an **874.24 MiB**
worker high-water sample before exit. The controller and observer poll
independently, so the external high-water sample is a lower bound on
the peak. All visible cgroup OOM counters were unchanged.

The resource stop left **zero of eight** complete profiles and **1,795.558 s**
of the authorized 1,800 s measured allocation. The full pair remains
unadmitted. Level-16 accuracy and comparative runtime remain unmeasured
for both N1 and Nstar.
[Sealed controller manifest](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/study/manifest.json) ·
[External observation](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/observer/profile.5wweo_4c/observation.json)

## 2. Scientific and input identities

The detached scientific worktree was clean at
`fbbf1d46f1e4c4304a107aed283ac4b06fde5b94`. The source fingerprint was
`40c2cb6c4321df0bf3d6261a97a4572800d2a6218d3fbd29442f7b7d3ae6cd24`.
The checks below passed. The preflight used the same level-16 reference
and the six accuracy-qualified level-8 requests through their sealed
gate. Level 8 stayed closed.

| Pinned input | SHA-256 |
| --- | --- |
| Level-8 advancement record | `7845b1cdad3f1177d23a6ab8cc8151c7dd1ea6f05fa8060887c7cbe0844eb6fe` |
| Native level-16 BDF2 trajectory | `18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2` |
| Level-16 replay protocol | `7b91b2fca2340f5bbef64e974406469497680d112641b158de8aa198d4ee2802` |
| Frozen scoring screen | `ef849b7273843c287fd5f84a06f26b6017e42bead2707e000952bee271b43725` |
| Historical solver manifest | `e452a17e8dc6ac1f09e1d7e4988623aa1f7252918c047e88961f5c443b39fa68` |
| Historical reference artifact audit | `b401815c1be5ddbe3afc67455a12c09945cb8b7cc5079ab3474d979cda449bff` |

The 14,642-triangle native mesh hash was
`0f794a76dd693b0d90b47057e584006534708a63af13e305af56e8e85d006f01`.
It has 59,888 velocity and 7,651 pressure DOFs, or 67,539 combined.
The minimum signed triangle area was 3.068e-6 m². Reference checks
covered boundary tags, native layout, pressure availability from 5 ms,
the natural outlet and independently archived force reactions. The
historical independent comparison covered all 1,600 solved steps
and found maximum native velocity and pressure differences of
1.554e-10 and 1.213e-10 within its 1e-9 tolerance.
[M3 record](26_flow_n1_m3_timing_and_transfer.md) ·
[Preflight log](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/preflight.log)

## 3. Measurement method and memory evidence

The original AMD Ryzen 5 5600H ran the sealed worker in affinity
0–11. The job used float64, one MPICH 5.0.1 rank, one thread each
for OpenBLAS, OpenMP and MKL, and the shared pre-warmed
DOLFINx JIT cache at `/tmp/physgraph-split-fenicsx-cache`. The
environment probe confirmed Python 3.12.13, DOLFINx 0.10.0,
PETSc 3.25.6, NumPy 2.5.4, SciPy 1.18.1, OpenBLAS 0.3.34,
and MUMPS support. The existing solver code configures MUMPS LU.

The external launcher observed the controller's exact cutoff and
timeout through a one-shot CPython call hook in the controller only.
The sampling process read Linux procfs and cgroup files at 100 ms
intervals. The solver was a fresh subprocess of the sealed scientific
CLI. It inherited no hook or instrumentation. The observer source
used in the replay was committed at `ceaeba0`, with SHA-256
`1947a4440a3994518dae34d337ba503c914c983492719f5545478c15c7735390`.
The follow-up observer revision `a44cfa6` carries stopped attempts into
a new run directory under the same allocation.
[Environment log](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/environment.log) ·
[Exact launch and budget record](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/observer/profile.5wweo_4c/launch.json) ·
[Raw memory samples](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/observer/profile.5wweo_4c/samples.jsonl)

| Quantity | Observed MiB |
| --- | ---: |
| Host total physical memory | 7,258.62 |
| Host available at external launch snapshot | 1,393.08 |
| Exact application worker RSS ceiling | 880.86 |
| Required physical reserve | 512.00 |
| Controller RSS at launch | 279.93 |
| Highest sampled worker RSS before the measured marker | 672.78 |
| Highest sampled worker RSS during timed work | 874.24 |
| Largest worker high-water mark observed | 874.24 |
| Minimum sampled host available memory | 1,005.71 |
| Maximum sampled shared leaf cgroup current memory | 1,769.31 |
| Shared leaf cgroup kernel lifetime peak | 1,917.88 |

The worker exited with signal 9 and the sealed controller recorded
`memory_cap`. Visible cgroup ancestors had `memory.max = max`, with
no increase in `oom` or `oom_kill`. Root cgroup limit and peak
files were unavailable. The shared scope readings include the
controller and other processes. They cannot be attributed to the
worker alone. The controller threshold and the observer's host
snapshot were taken at slightly different times.

The original attempt also recorded `memory_cap`, which identifies
the same application policy as its stop mechanism. Its exact cutoff
and worker peak remain unavailable. Neither attempt locates the
particular allocation that triggered the cutoff.

The pre-measurement phase includes process bootstrap and loading
reference data. The selected frame reader streams the compressed
members and retains 501 velocity and 500 pressure frames
(270,635,104 bytes, **258.10 MiB**, before seed copies and other
objects). The full archive contains 1,601 velocity and 1,600 pressure
frames. The selected subset stays available during integration for
later scoring. The timed samples
cover solver initialization/evolution and any interleaved field
reconstruction and projection. The stop occurred before a completed
setup/stage record, a serialized field or checkpoint, or the offline
scoring marker. These samples cannot isolate a reconstruction,
projection, matrix or factorization-specific peak. A matrix
nonzero count, storage and fill metrics, and Nstar memory are
unavailable from this attempt.

## 4. Profiles, resource ledger and admission

The execution order was frozen before the attempt. The plan uses N1
then Nstar at each start, with exactly 24 steps per profile. The
same N1-then-Nstar order is reserved for the cold pair if admitted.
[Predeclared continuation plan](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/continuation_plan.json)

| Profile start | Represented step band | Step count | Weight |
| --- | --- | ---: | ---: |
| 0.0 s, rest | 1–312 | 312 | 312/1232 |
| 3.0 s, diagnostic history | 313–712 | 400 | 400/1232 |
| 4.0 s, diagnostic history | 713–962 | 250 | 250/1232 |
| 5.5 s, diagnostic history | 963–1232 | 270 | 270/1232 |

The four bands partition the 1,232-step physical trajectory.
Weights sum to one and are shared by both arms. The sealed
central model sums phase-weighted advance and scheduled output
cost, setup and serialization. Its upper model uses the slowest
measured phase and a 15% margin. The historical level-8 wake-only
estimates exceeded complete-request measurements by 32.4% for N1
and 46.9% for Nstar. Those values are calibration context only.
The incomplete first profile leaves the stage timing breakdown,
KSP and nonlinear iteration history, and cold memory/time forecast
unmeasured.

| Charge | Measured seconds |
| --- | ---: |
| Original incomplete N1 startup profile | 1.994602 |
| Replay preflight, outside measured requests | 0 |
| Second incomplete N1 startup profile | 2.447427 |
| Total consumed | 4.442029 |
| Remaining from 1,800 s | 1,795.557971 |

The first replay request had a fixed 150 s timeout and retained
the 512 MiB reserve. Its controller CLI exited 1. The independent
preflight exited 0 with no measured request. The other seven profile
workers and the cold pair were held at the resource gate.
[N1 worker log](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/study/profile_0_N1_attempt_1/worker.log) ·
[Artifact SHA-256 index](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/artifact_hashes.json)

## 5. Accuracy, performance and next experiment

| Level-16 question | Verdict |
| --- | --- |
| Eight short diagnostic profiles complete | 0 of 8 |
| Full matched pair authorized by the resource gate | Gate closed on memory evidence |
| N1 locked accuracy | Unmeasured |
| Nstar agreement for this run | Unmeasured |
| Complete CPU time and Nstar/N1 ratio | Unmeasured |
| Observed 2× speedup | Unmeasured |

N1 remains the accuracy-qualified level-8 baseline. The smallest
next experiment is one 24-step N1 startup profile on the same CPU
with a measured effective RSS allowance above the failed 880.86 MiB
ceiling, while retaining the 512 MiB reserve. The failed observations
only establish that the previous ceiling was too low. A sufficient
allocation for a complete startup profile or the cold pair requires
new measured evidence. If the startup profile completes, finish the
seven remaining profiles and apply the combined time and independent
per-worker memory gates before starting either cold request.

The evidence carries no level-16 qualification, finer-mesh or
timestep transfer, unseen-geometry result, full eight-second
FEATFLOW result, or PIGNN acceleration result. PIGNN training
remained paused.

## 6. Verification

The observer-only pre-run selection passed 10 tests. The extended
focused suite at `a44cfa6` exited 0 with **62 passed**. The full suite
at that revision exited 0 with **727 passed and 10 skipped** in
170.42 s. Nine skips cover explicit GPU runs and one covers the
missing-FEniCSx path. The scalar mesh-convergence demo exited 0,
with relative L² errors 0.04221, 0.01072 and 0.002701. These tests
cover simulated failure and event handling, source and gate binding,
phase attribution, budget checks and memory guard logic.

A separate read-only history contract probe at `fbbf1d4` exited 0.
It verified that startup at rest accessed neither archive velocity
nor pressure and that the 3 s diagnostic seed used velocity steps
600 and 599 and physical pressure step 600.
[Focused log](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/focused.log) ·
[Full suite log](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/full.log) ·
[Convergence manifest](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/convergence/convergence_manifest.json) ·
[History probe](../../../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/history_contract.log)

The verification commands ran from the continuation worktree.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-m316-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
"$py" -m pytest -q tests/test_flow_m3_level16_observer.py tests/test_flow_n1_m3.py \
  tests/test_flow_nonlinear_wake.py tests/test_flow_outlet_consistency.py \
  tests/test_flow_pressure_lift_modes.py tests/test_flow_pressure_correction.py \
  tests/test_prepared_cylinder_flow.py tests/test_flow_model_screen.py \
  tests/test_flow_wake_phase.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

## 7. Exact bounded replay

Use the continuation branch for the observer and the detached pinned
worktree for scientific commands. The original evidence and the
first instrumented attempt both count toward the 1,800 s total.
The observer's `--prior` binder validates the earlier continuation
manifest and includes its charge before committing another launch.

```bash
# From the feature/flow-n1-m3-level16-continuation worktree.
records="$PWD"
sealed="$(realpath ../flow-n1-m3-resource-replay)"
repo="$(realpath ../..)"
py="$repo/.fenicsx-env/bin/python"
ref="$repo/outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz"
gate="$records/outputs/n1_m3_level8.HCBch9/level8_gate.json"
old="$records/outputs/n1_m3_level16.XitwLf/study/manifest.json"
replay_stop="$(realpath ../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/study/manifest.json)"
replay_stop_sha=5703a8f12a1f54c493ffc4c21ad028fef4addb0b268cc5da66747875b22b9a5a
run="$(mktemp -d "$sealed/outputs/n1_m3_level16_continuation.XXXXXX")"
obs="$records/scripts/observe_flow_m3_level16.py"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
(
  cd "$sealed"
  PYTHONPATH=src "$py" scripts/run_flow_n1_m3.py run --level 16 \
    --config configs/experiments/flow_n1_m3_level16.json \
    --archive "$ref" --level8 "$gate" --output "$run/study" --phase preflight
)

args=(--run "$run/observer" --root "$sealed" --study "$run/study"
      --gate "$gate" --old "$old" --archive "$ref"
      --prior "$replay_stop_sha" "$replay_stop")

# Smallest next experiment after restoring memory headroom.
"$py" "$obs" profile "${args[@]}"
# Advance only after the preceding invocation exits 0 and records one completion.
for profile in 2 3 4 5 6 7 8; do
  "$py" "$obs" profile "${args[@]}" || break
done

# Run the forecast only after all eight profiles have completed.
forecast="$("$py" "$obs" forecast "${args[@]}")"
"$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p); sys.exit(not p["admitted"])' \
  "$forecast/admission.json"

# Invoke these only with an admitted forecast. Each invocation starts one arm.
"$py" "$obs" cold "${args[@]}" --admission "$forecast/admission.json"
"$py" "$obs" cold "${args[@]}" --admission "$forecast/admission.json"
```

The sealed observer stops between launch attempts on a failed profile.
The `forecast` subcommand produces results from the existing controller's
resource model. It launches no scientific worker. The `cold` launcher
revalidates the admission and budget, then observes the pinned
controller's actual timeout and memory allowance before permitting
each worker. If the initial startup profile fails, preserve its
manifest and end the replay at that point.
