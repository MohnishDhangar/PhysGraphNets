# M3 memory diagnostic. Level-16 profiles on the existing CPU

## 1. Outcome

All eight 24-step level-16 profiles completed on the Ryzen 5 5600H
with the diagnostic memory path. N1 and Nstar each completed the
rest profile and the three archived-history wake profiles. The
largest worker high-water observation was **883.51 MiB**. The
512 MiB reserve remained in force. The run used its own versioned
diagnostic protocol. The sealed scientific worktree remained at
`fbbf1d4`.
[Completed diagnostic manifest](../../outputs/level16_memory_diagnostic.nGwWbG/study/manifest.json) ·
[Prior resource investigation](27_flow_n1_m3_level16_resource_continuation.md)

This resolves the short-profile memory blocker under the measured
conditions. A full from-rest request has a larger retention envelope.
Its accuracy qualification and comparative cold timing remain open.

## 2. What consumed memory and what changed

A fresh CPU-only M3 import pulled in PyTorch through archive readers
and the historical model-screen module. The import-only RSS probe
fell from 279.34 to 98.98 MiB in fresh processes. The reference object also
retained 501 velocity and 500 pressure frames, about 258.10 MiB of native
arrays before seed copies, for a 24-step profile. The request built
a second field evaluator on the same mesh. The native-pressure
profile did not use the outlet-pressure restriction factor.

The diagnostic makes three changes.

1. Shared native archive validation, seed readers and numerical
   helpers now live in a CPU-only module. Existing learned entry
   points still use the same helpers.
2. A profile loads only its 24 scoring frames plus the exact
   predecessor history. This uses 12.82 MiB of native arrays from
   rest and 13.40 MiB for a seeded window. Physical pressure remains
   absent at time zero.
3. The profile shares its already assembled field evaluator with
   output projection and skips constructing the unused pressure
   restriction. The mass-orthogonal projection, the nonlinear
   method, factor-refresh policy and independent score definitions
   are the same as in the original path.

The first lean attempt at `db880ba` still hit its 968.22 MiB
application cap 5.331 s into startup. Its controller sampled
968.35 MiB. That attempt preceded evaluator reuse. The successful
`7397cbc` run added evaluator reuse and phase RSS readings, and
also ran with more measured host headroom. The improvement therefore
combines lower retained memory with greater available memory.
All failed attempts remain in the ledger.
[First lean-attempt manifest](../../outputs/level16_memory_diagnostic.24OLbl/study/manifest.json)

## 3. Measured profiles

All rows use the checksummed original level-16 mesh and 5 ms
timestep, a fresh process per arm and the same warmed JIT cache.
Each row contains 24 solved native steps. Worker high water is the
maximum of the controller's sampled RSS, the worker process result
and its recorded Linux VmHWM phase samples. These times include
diagnostic sampling and apply to short profiles.

| Start (s) | Arm | Diagnostic time (s) | Worker peak (MiB) | Effective RSS cap (MiB) | KSP iterations |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.0 | N1 | 9.998 | 852.71 | 1261.24 | 92 |
| 0.0 | Nstar | 13.219 | 852.26 | 1283.07 | 133 |
| 3.0 | N1 | 9.380 | 875.87 | 1166.90 | 84 |
| 3.0 | Nstar | 12.393 | 876.00 | 1209.06 | 130 |
| 4.0 | N1 | 10.584 | 883.51 | 1279.53 | 142 |
| 4.0 | Nstar | 15.038 | 879.91 | 1775.69 | 244 |
| 5.5 | N1 | 15.857 | 876.78 | 1874.86 | 273 |
| 5.5 | Nstar | 24.278 | 876.64 | 1970.75 | 530 |

For the 0.0 s N1 profile, RSS was about 328 MiB after
constructing the solver, 681 MiB after preparing the output
projection, and 844 MiB after the first accepted step. Recorded
high water was about 730 MiB at projection setup and 853 MiB over
the complete request. These phase samples locate major memory growth
in projection setup and measured advancement. They do not identify
an individual native allocation in the earlier failures.

The complete ledger charged **120.519 s**, including three stopped
attempts. It leaves **1,679.481 s** of the original 1,800 s budget.
Execution used Python 3.12.13, PETSc 3.25.6, DOLFINx 0.10.0,
float64, one MPI rank, one OpenBLAS, OpenMP and MKL thread each,
and affinity 0–11. The diagnostic source SHA-256 was
`0d52610292c721d3c8a4baabe8215ffb02566afe0da4d920b9b2ca957fceb493`.
Output files, checkpoints, per-step residual
histories and the RSS samples are indexed by the diagnostic
manifest.
[Startup log](../../outputs/level16_memory_diagnostic.nGwWbG/startup.log) ·
[Wake profile log](../../outputs/level16_memory_diagnostic.nGwWbG/wake.log)

## 4. Implications for the full request

A cold request currently keeps the full 258 MiB reference subset
and retains candidate arrays for deferred scoring of 441 output
frames. The latter arrays alone can reach about 227 MiB. The
diagnostic cap and observed high water apply to a 24-step window.
Do not use them as a cold-request memory envelope.

The durable full-request extension is to write the unshifted
scoring frames to a temporary disk-backed stream and compare them
to a bounded stream of reference data outside the evolving
solver. Share the evaluator wherever both paths require the
same mesh, quadrature and trace. Validate the modified output
and scoring path against a known complete run before admitting
a level-16 cold pair under a new protocol and measured envelope.
The original sealed timing route still requires sufficient
physical memory for its original request shape.

## 5. Verification

The sealed eager reader and diagnostic scoped reader produced
identical SHA-256 hashes over all needed native velocity and
pressure arrays, cylinder traces and reference rows for the four
profile windows. All eight workers recorded 24 accepted steps at
the required physical timestamps and kept the declared rest or
archived diagnostic initialization. The artifact audit verified
all 24 request, field and checkpoint file hashes. These checks
cover the short diagnostics and their reference inputs.

The focused suite exited 0 with **60 passed**. The full suite
exited 0 with **729 passed and 10 skipped**. Nine skips cover
explicit GPU tests and one covers the missing-FEniCSx path. The
scalar mesh-convergence demo exited 0 at the same diagnostic
revision, with relative L² errors 0.04221, 0.01072 and 0.002701 on
the 8, 16 and 32 grids.
[Import footprint](../../outputs/level16_memory_diagnostic.nGwWbG/import_memory.log) ·
[Sealed reference hashes](../../outputs/level16_memory_diagnostic.nGwWbG/sealed_reference_frames.json) ·
[Diagnostic reference hashes](../../outputs/level16_memory_diagnostic.nGwWbG/diagnostic_reference_frames.json) ·
[Artifact audit](../../outputs/level16_memory_diagnostic.nGwWbG/artifact_audit.json) ·
[Focused tests](../../outputs/level16_memory_diagnostic.nGwWbG/focused.log) ·
[Full suite](../../outputs/level16_memory_diagnostic.nGwWbG/full.log) ·
[Scalar convergence](../../outputs/level16_memory_diagnostic.nGwWbG/convergence/convergence_manifest.json)

## 6. Replay

Use the diagnostic source revision `7397cbc` or its report-only
descendant. Each invocation below launches at most four profile
workers in sequence. Reuse the same fresh run directory. Continue
only when the requested worker batch exits 0. The exact earlier
stops are checked by SHA-256 and charged before the first worker.
The driver exposes profile work only.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/level16_memory_diagnostic.XXXXXX)"
ref=../../outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz
old=../flow-n1-m3-resource-replay/outputs/n1_m3_level16_continuation.nBSACR/study/manifest.json
args=(--plan configs/experiments/flow_n1_m3_level16_memory_diagnostic.json
      --config configs/experiments/flow_n1_m3_level16.json
      --archive "$ref" --output "$run/study"
      --prior outputs/n1_m3_level16.XitwLf/study/manifest.json --prior "$old"
      --prior outputs/level16_memory_diagnostic.24OLbl/study/manifest.json)
"$py" scripts/run_flow_m3_memory_diagnostic.py "${args[@]}" --max-requests 4
"$py" scripts/run_flow_m3_memory_diagnostic.py "${args[@]}" --max-requests 4
```
