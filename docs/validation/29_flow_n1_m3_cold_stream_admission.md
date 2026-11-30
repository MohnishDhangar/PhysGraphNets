# M3 continuation. Bounded native output and level-16 cold admission

## 1. Decision

**Memory passed the admission check. The time allocation did not.** The
rounded conservative caps total **1,921 s**. The confirmed balance is
**1,653.734 s**, leaving a **267.266 s** shortfall. Neither cold solver
started. The two fresh 24-step startup checks completed and matched the
established outputs. Level-16 cold accuracy, Nstar reference agreement,
the runtime ratio, and a possible 2× speedup remain unmeasured.

The sealed level-8 campaign still supplies the level-8 conclusion.
All six requests passed, the median paired Nstar/N1 ratio was 1.762×,
and no pair reached 2×. Both saved arms of the first pair reproduced
their independent locked scores without new level-8 integration.
[Sealed level-8 gate](../../../flow-n1-m3/outputs/n1_m3_level8.HCBch9/level8_gate.json) ·
[Saved score parity](../../outputs/level16_cold_stream.yasmGa/study/saved_level8_parity.json)

## 2. Source and scientific provenance

The original scientific checkout is clean at
`fbbf1d46f1e4c4304a107aed283ac4b06fde5b94`, source SHA-256
`40c2cb6c4321df0bf3d6261a97a4572800d2a6218d3fbd29442f7b7d3ae6cd24`.
Bounded output and scoring ran at `cc33ce66139bfc228078164a5251f290f7773a0f`,
source SHA-256 `7f8510db640aa49f25fd06616826c868a4f1ade0dd346be690ad6eaf3da0e54b`.
The FEM, physics, and evaluation modules match the sealed checkout.

| Verified input | SHA-256 |
| --- | --- |
| Level-8 gate | `7845b1cdad3f1177d23a6ab8cc8151c7dd1ea6f05fa8060887c7cbe0844eb6fe` |
| Independent native level-16 archive | `18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2` |
| Frozen level-16 protocol | `7b91b2fca2340f5bbef64e974406469497680d112641b158de8aa198d4ee2802` |
| Frozen score screen | `ef849b7273843c287fd5f84a06f26b6017e42bead2707e000952bee271b43725` |
| Bounded continuation protocol | `2d8376a07a88bea0a8009bfbb0e5cd25f69aef7ac499eca982e8ac9ac236d635` |
| Earlier eight-profile manifest | `3e601911f6685b40881913fa488fc1909933128409129a74697b2d0a309c61bf` |

The preflight confirmed 14,642 positively oriented triangles, 59,888
velocity and 7,651 pressure DOFs, and mesh SHA-256
`0f794a76dd693b0d90b47057e584006534708a63af13e305af56e8e85d006f01`.
It verified the independent reference, native layout, rest state,
boundary tags, natural outlet, pressure availability from 5 ms and
force convention against seven surface and archived reaction samples.
The checksums of the three resource-stop manifests and all 24 artifacts
from the eight completed profiles matched their original records.
[Reference preflight](../../outputs/level16_cold_stream.yasmGa/study/reference_preflight.json) ·
[Prior resource stops](27_flow_n1_m3_level16_resource_continuation.md) ·
[Eight phase profiles](28_flow_n1_m3_memory_diagnostic.md)

## 3. Output and scoring parity

The fresh evolving worker receives no archive path and constructs the
verified DFG geometry from the benchmark definition. It writes each
native scoring pair into a fixed-width disk spool. The official archive
retains the original field and timestamp format, 16 locked P2/P1 field
pairs and all 441 cylinder-pressure traces. The same checkpoint records
the final two velocity histories and current pressure. Projection applies
only to emitted fields. The clock includes mesh, solver, evaluator and
projection setup, advance and residual checks, diagnostics, spool writes,
and final field archive and checkpoint serialization.

Offline scoring runs separately. It walks each compressed archive member
once in increasing order. It matches physical index `i` with archive
pressure index `i−1`. Native truth and candidate arrays remain bounded
by the current pairs and the fixed locked windows. Scalar diagnostic
histories, pressure traces and per-step records remain in memory.

The full output replay used archived representative level-16 frames with
a small deterministic pressure perturbation to exercise nonzero errors.
It verified exact equality between streamed and eager per-frame FE and
observable errors and between their independently computed locked scores.
It exercised 441 dense and locked emissions and final checkpoint
serialization. This replay provides output and scoring evidence.

| Full output replay stage | Measured result |
| --- | ---: |
| Native disk spool | 238,277,592 bytes (227.24 MiB) |
| Spool writes | 0.171 s |
| Final field archive and checkpoint writes | 0.436 s |
| Writer process peak RSS | 256.47 MiB |
| Streamed offline score | 6.982 s |
| Candidate and reference frame reads within scoring | 2.681 s |
| Independent locked score within scoring | 1.548 s |
| Streamed scoring peak RSS | 364.89 MiB |
| Whole scoring parity process peak, including eager baseline | 715.29 MiB sampled high water |

The two real from-rest replays each completed 24 steps. They reproduced
their earlier startup observables, cylinder traces, and the final native
velocity, predecessor velocity and pressure checkpoint arrays exactly.
All accepted step and pressure timestamps matched. Physical pressure
was unavailable at rest. All six new worker artifact hashes matched.

| New startup check | N1 | Nstar |
| --- | ---: | ---: |
| Complete measured request (s) | 11.250 | 14.497 |
| Setup (s) | 4.676 | 4.827 |
| Advance (s) | 5.665 | 8.754 |
| Assembly within advance (s) | 1.577 | 3.164 |
| Preconditioner setup (s) | 1.419 | 1.469 |
| KSP solve (s) | 2.351 | 3.637 |
| Current-system linear residual checks (s) | 0.037 | 0.062 |
| Nonlinear residual work (s) | 0.253 | 0.390 |
| KSP iterations | 92 | 133 |
| Factor refreshes | 3 | 3 |
| Newton corrections | 24 | 48 |
| Rejected linear and line-search trials | 0 | 0 |
| Native reconstruction, projection and diagnostics (s) | 0.817 | 0.821 |
| Spool writes (s) | 0.045 | 0.046 |
| Final serialization (s) | 0.047 | 0.049 |
| External worker high-water mark (MiB) | 829.36 | 852.10 |

The original Ryzen 5 5600H ran both workers with affinity 0–11, one
MPI rank, one thread each for OpenBLAS, OpenMP and MKL, and float64.
Python 3.12.13, DOLFINx 0.10.0, PETSc 3.25.6, NumPy 2.5.4, and SciPy
1.18.1 used the existing shared pre-warmed JIT disk cache. The external
observer records worker and parent RSS, host available memory, launch
cutoffs, and available cgroup memory limits, peaks and events. The
512 MiB physical reserve was active. Parent sampled high water across
the two startup workers was at most 155.32 MiB. Worker cutoffs were
2,045.05 MiB for N1 and 2,075.39 MiB for Nstar. The shared leaf cgroup
reported a lifetime peak of 2,039.34 MiB, `memory.max = max`, and no
increase in `oom` or `oom_kill` during either worker. The shared cgroup
peak includes processes other than the benchmark worker.
[Output replay](../../outputs/level16_cold_stream.yasmGa/study/stress_write.json) ·
[Streamed and eager parity](../../outputs/level16_cold_stream.yasmGa/study/stress_score.json) ·
[N1 request](../../outputs/level16_cold_stream.yasmGa/study/profile_N1/request.json) ·
[Nstar request](../../outputs/level16_cold_stream.yasmGa/study/profile_Nstar/request.json) ·
[External memory samples](../../outputs/level16_cold_stream.yasmGa/study/memory.jsonl)

## 4. Resource forecast and ledger

The predeclared phase counts are 312, 400, 250, and 270, representing
rest, 3.0, 4.0, and 5.5 s profiles. They partition the 1,232 steps.
The central estimate uses phase-weighted advance, matched setup, median
FE output work for 441 emissions, and measured spool and serialization
cost. The conservative envelope uses the slowest measured advance phase
over the full request, the largest measured setup and emission rates,
and the original 15% margin. The previous level-8 wake-only forecast
overestimates of 32.4% and 46.9% are context for the central estimate.

The conservative memory allowance applies the same margin to the sum
of the largest observed solver RSS from the earlier and new profiles
and the full write replay RSS. This upper allowance can count shared
scientific workspace twice. The available worker allowance at the
admission check was **2,042.13 MiB** after the physical reserve.
The preregistered order is N1 then Nstar.

| From-rest request forecast | N1 | Nstar |
| --- | ---: | ---: |
| Central estimate (s) | 389.96 | 621.97 |
| Conservative estimate (s) | 719.48 | 1,200.15 |
| Rounded required timeout (s) | 720 | 1,201 |
| Conservative worker RSS (MiB) | 1,309.60 | 1,305.27 |

| Level-16 ledger | Seconds |
| --- | ---: |
| Total allocation | 1,800.000 |
| Three historical stops plus eight earlier profiles | 120.519 |
| Two new startup worker charges | 25.747 |
| Total charge | 146.266 |
| Remaining | 1,653.734 |
| Required paired caps | 1,921.000 |
| Shortfall | 267.266 |

The offline preflight, saved rescoring and replay elapsed times are
in their own exit records and outside the measured allocation.
The controller exited 0 with an explicit `resources_blocked` decision.
Its manifest SHA-256 is
`15e71e3428697f011ba61d70798957bbb486b592c1ce826efa6899da857a6f6b`.
[Admission and budget ledger](../../outputs/level16_cold_stream.yasmGa/study/manifest.json)

## 5. Scientific conclusions and next experiment

- **Accuracy.** Level-16 N1 cold gate status and Nstar cold reference
  agreement remain unmeasured. Archived reference preflight and startup
  output parity passed.
- **Resource feasibility.** The bounded path passed the memory forecast
  on the observed host. The conservative combined request time exceeded
  the remaining authorized allocation. The earliest historical resource
  stop was an application RSS cutoff. Its exact peak and the allocation
  that triggered it remain unknown.
- **Complete CPU runtime.** Neither cold request ran. The central and
  conservative estimates are planning values. A speed ratio and 2× status
  are unknown at level 16.

The smallest next experiment is one N1/Nstar cold pair on the same host
and pinned software after separate authorization for at least **268 s**
of additional measured allocation, assuming no further chargeable work.
Bind this manifest and its charges into the next versioned admission
record. Recheck memory headroom and fix the 720 s and 1,201 s caps
before starting either worker. Preserve the 512 MiB reserve.
Keep PIGNN training paused. Finer meshes, different timesteps, unseen
geometries, the full eight-second FEATFLOW benchmark and learned
acceleration remain outside the evidence.

## 6. Verification and exact replay

At `cc33ce6`, the focused flow and formulation suite exited 0 with
**69 passed**. The full suite exited 0 with **734 passed and 10 skipped**
in 161.76 seconds. Nine skips require explicit GPU runs and one
exercises missing FEniCSx. Scalar mesh convergence exited 0 and produced
relative L² errors 0.04221, 0.01072, and 0.002701 for grids 8, 16,
and 32. A preliminary focused command had incorrect file names and
exited 4 before running tests. The corrected commands follow.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/level16_cold_stream.XXXXXX)"
"$py" -m pytest -q tests/test_flow_m3_cold_stream.py \
  tests/test_flow_m3_memory_diagnostic.py tests/test_flow_m3_level16_observer.py \
  tests/test_flow_n1_m3.py tests/test_flow_nonlinear_wake.py \
  tests/test_flow_outlet_consistency.py tests/test_flow_pressure_lift_modes.py \
  tests/test_flow_pressure_correction.py tests/test_prepared_cylinder_flow.py \
  tests/test_flow_model_screen.py tests/test_flow_wake_phase.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"

old=../flow-n1-m3/outputs
sealed=../flow-n1-m3-resource-replay
reference=../../outputs/cylinder_full_qualification_20261112
"$py" scripts/run_flow_m3_cold_stream.py study --sealed "$sealed" \
  --gate "$old/n1_m3_level8.HCBch9/level8_gate.json" \
  --level8-study "$old/n1_m3_level8.HCBch9/study" \
  --archive "$reference/level16_dt0.005/trajectory.npz" \
  --level8-archive "$reference/level8_dt0.005/trajectory.npz" \
  --profiles "$old/level16_memory_diagnostic.nGwWbG/study/manifest.json" \
  --stopped "$old/n1_m3_level16.XitwLf/study/manifest.json" \
    "$sealed/outputs/n1_m3_level16_continuation.nBSACR/study/manifest.json" \
    "$old/level16_memory_diagnostic.24OLbl/study/manifest.json" \
  --output "$run/study"
```

These commands reproduce this historical attempt from its starting ledger.
Any further measured replay must include the charges now recorded in this
continuation before launching new workers.

[Focused verification](../../outputs/level16_cold_stream.yasmGa/focused.log) ·
[Full verification](../../outputs/level16_cold_stream.yasmGa/full.log) ·
[Scalar convergence manifest](../../outputs/level16_cold_stream.yasmGa/convergence/convergence_manifest.json) ·
[Artifact SHA-256 index](../../outputs/level16_cold_stream.yasmGa/artifact_hashes.json)
