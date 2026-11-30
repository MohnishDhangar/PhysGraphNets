# M3 result. One matched level-16 cold pair

## 1. Result

**N1 qualified on the level-16 same-cylinder mesh at `dt=0.005 s`.**
N1 and Nstar each completed 1,232 steps from rest through 6.16 s and
passed every locked startup and wake gate against the independently
generated native BDF2 reference. N1 took **374.104 s** and Nstar
**600.147 s**, a saving of **226.043 s** and an observed **1.604×** ratio
(37.7% lower request time). This pair did not reach 2×. The previous
level-8 result remains three matched pairs with median 1.762×.

One level-16 pair gives one performance observation. The smallest
follow-up for a replicated level-16 performance claim is another
matched pair in reverse order on the same idle host, with separate
authorization. The pressure, lift and phase evidence here applies to
one geometry, level 16, the 5 ms grid, and the specified 6.16 s request.
Finer meshes, timestep transfer, unseen geometries, the complete 8 s
FEATFLOW benchmark, and PIGNN acceleration remain unmeasured. PIGNN
training remains paused.

[Matched pair manifest](../../outputs/level16_cold_pair.kvduC6/study/manifest.json) ·
[Verified result summary](../../outputs/level16_cold_pair.kvduC6/summary.json) ·
[Prior memory and timing admission](29_flow_n1_m3_cold_stream_admission.md)

## 2. Accuracy and original-time wake diagnostics

Each solver started at physical rest and used only its own accepted
history. Physical pressure first became available at 0.005 s. The
worker job did not receive an archive path. Output-only projection
preserved the internal trajectory. Both runs passed exact native
timestamp checks over all 1,232 steps. The output includes 16 locked
P2/P1 field pairs and 441 diagnostic frames.

Scores below are percentages. Startup spans 0.02–0.16 s and wake
spans 6.02–6.16 s, each at 20 ms intervals. Field errors are relative
FE errors. Drag, lift, and signed pressure difference use the frozen
history RMS definitions and scales. The limit is 5% in every column.

| Arm | Window | Velocity | Pressure | Drag | Lift | Signed Δp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| N1 | Startup | 2.355e-5 | 7.343e-7 | 3.475e-7 | 7.523e-8 | 4.624e-6 |
| N1 | Wake | 0.009511 | 0.010016 | 0.0002221 | 0.020194 | 0.006219 |
| Nstar | Startup | 6.995e-11 | 2.486e-12 | 2.490e-12 | 5.639e-13 | 3.760e-11 |
| Nstar | Wake | 3.366e-9 | 2.689e-9 | 8.954e-11 | 9.234e-9 | 2.717e-9 |

Essential trace error was zero in both arms. Maximum absolute net flux
over the locked windows was 1.67e-16 for N1 and 1.39e-16 for Nstar.
Maximum output weak divergence was 8.38e-15 and 8.32e-15 respectively.
Maximum internal weak divergence over all steps was 7.35e-15 and
7.38e-15 respectively. Maximum true nonlinear residual was 3.67e-6
for N1 and 1.00e-12 for Nstar. N1 accepted one Newton correction per
step. Nstar satisfied the existing `1e-12 + 1e-11*R0` criterion.

The dense wake comparison uses the original physical time grid at 5 ms
from 4.00 s through 6.16 s. N1 same-time total, pressure-only and viscous
lift RMS errors were 9.260e-5, 8.236e-5 and 1.155e-5 in coefficient
units. Each arm matched all 11 reference lift crossings. N1's
interpolated crossing RMS offset was 9.09 µs on the 5 ms grid. The last
crossing shared the raw [6.045, 6.050] s bracket and was 21.01 µs later
under linear interpolation. The Nstar interpolated RMS offset was
6.47e-12 s. The interpolation summarizes sampled histories.
All accuracy decisions use the unshifted physical samples. The score
artifacts preserve raw brackets, signed amplitude errors, and
per-frame transverse pressure and cylinder trace errors.

[N1 independent scores](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/offline_scores.json) ·
[Nstar independent scores](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/offline_scores.json)

| Original-time and diagnostic figures | N1 | Nstar |
| --- | --- | --- |
| Total lift | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/lift_history.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/lift_history.png) |
| Pressure lift | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/pressure_lift_history.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/pressure_lift_history.png) |
| Viscous lift | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/viscous_lift_history.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/viscous_lift_history.png) |
| Transverse cylinder pressure mode | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/transverse_mode_history.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/transverse_mode_history.png) |
| Cylinder pressure traces | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/cylinder_pressure.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/cylinder_pressure.png) |
| Crossing offsets | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/phase_offsets.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/phase_offsets.png) |
| Amplitude errors | [N1](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/plots/amplitude_errors.png) | [Nstar](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/plots/amplitude_errors.png) |

## 3. Complete CPU time and memory

Both fresh workers used the original Ryzen 5 5600H, affinity 0–11,
one MPI rank, one thread each for OpenBLAS, OpenMP and MKL, float64,
and the shared pre-warmed DOLFINx cache. Python was 3.12.13, DOLFINx
0.10.0, PETSc 3.25.6, NumPy 2.5.4 and SciPy 1.18.1. The cold clock
included mesh, solver and evaluator setup, integration, output-only
projection, diagnostics, spool and final fields and checkpoint.
Reference loading and independent scoring were offline.

| Measurement | N1 | Nstar |
| --- | ---: | ---: |
| Complete request (s) | 374.104 | 600.147 |
| Setup (s) | 4.859 | 4.997 |
| Advance (s) | 350.470 | 578.256 |
| Assembly within advance (s) | 83.344 | 163.060 |
| Preconditioner setup (s) | 38.564 | 37.458 |
| KSP solve (s) | 211.529 | 352.958 |
| Linear residual checks (s) | 1.786 | 3.357 |
| Nonlinear residual work (s) | 13.712 | 19.703 |
| Accepted Newton corrections | 1,232 | 2,464 |
| KSP iterations | 8,437 | 14,632 |
| Factor refreshes | 78 | 78 |
| Rejected linear and line-search trials | 0 | 0 |
| Reconstruction, projection, diagnostics (s) | 17.246 | 15.588 |
| Spool writes (s) | 1.036 | 0.862 |
| Final serialization (s) | 0.488 | 0.439 |
| Peak worker RSS (MiB) | 837.79 | 856.71 |
| Effective worker cutoff at launch (MiB) | 1,751.05 | 1,529.02 |
| Offline scoring (s) | 7.230 | 7.147 |
| Offline scoring peak RSS (MiB) | 363.18 | 368.20 |

Assembly and KSP account for about 221 s of the observed saving.
Each spool was 238,277,592 bytes. There was no `oom` or `oom_kill`
increment in visible cgroups. The shared lifetime cgroup peak
includes other processes and does not measure a worker peak.

The supplemental plan added exactly 268 s to the original 1,800 s
allocation. The verified prior charge was 146.266 s. Admission
preserved the 512 MiB reserve and required 720 s and 1,201 s caps
against 1,921.734 s remaining. Runtime headroom was rechecked for
each arm. The pair charged 974.251 s. The closing charge is
1,120.517 s with **947.483 s remaining**. Execution stopped after the
one pair.

[N1 request and per-step work](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/request.json) ·
[Nstar request and per-step work](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/request.json) ·
[External memory telemetry](../../outputs/level16_cold_pair.kvduC6/study/memory.jsonl)

## 4. Provenance, verification and replay

Measurement revision `e074e7d763f3e4ab8d6a551ff7dcc5f4a355946e` had source
SHA-256 `7130548ce6cafba93164029707394342134bb2fced2cbf01aceb4a5aeb609d08`.
The continuation protocol SHA-256 is
`016a61d8d70c1f6559615eae7b26a6dc95ee65f5cd2d3034c8b036beffb047a3`.
The controller verified the prior admission manifest and all 53 indexed
artifacts and preserved its existing charges. It verified the detached
scientific source, frozen protocols, archived reference, and level-8 gate.
The changes since output parity were limited to admission orchestration.
Both workers, scoring processes and the pair controller exited 0.
The new artifact audit checked the requests, field archives, checkpoints,
all figures, the two rest policies and all 2,464 step timestamps.

At `e074e7d`, the prelaunch tests exited 0 with **15 passed**. The
focused flow and formulation suite exited 0 with **69 passed**. The
full suite exited 0 with **734 passed and 10 skipped** in 149.63 s.
Nine skips require explicit GPU execution and one covers missing
FEniCSx. Scalar mesh convergence exited 0 with relative L² errors
0.04221, 0.01075, and 0.002701 on grids 8, 16, and 32. A separate
checksum and authorization check verified the retained charge and
rejected an altered prior ledger before launch.

The focused, full and scalar commands match the previous report. The
prelaunch selection ran `python -m pytest -q tests/test_flow_m3_cold_stream.py
tests/test_flow_n1_m3.py`.

[Prelaunch tests](../../outputs/level16_cold_pair.kvduC6/prelaunch_tests.log) ·
[Focused verification](../../outputs/level16_cold_pair.kvduC6/focused.log) ·
[Full suite](../../outputs/level16_cold_pair.kvduC6/full.log) ·
[Scalar convergence](../../outputs/level16_cold_pair.kvduC6/convergence/convergence_manifest.json) ·
[Authorization checks](../../outputs/level16_cold_pair.kvduC6/extension_checks.log)

The exact launch command below carries the preceding checksummed ledger
forward. The checked-in claim guard prevents a second pair from consuming
this authorization in the same worktree.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-m3-pair-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/level16_cold_pair.XXXXXX)"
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
  --admission outputs/level16_cold_stream.yasmGa/study/manifest.json \
  --output "$run/study"
```

[N1 fields](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/fields.npz) ·
[N1 checkpoint](../../outputs/level16_cold_pair.kvduC6/study/cold_N1/fields_history.npz) ·
[Nstar fields](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/fields.npz) ·
[Nstar checkpoint](../../outputs/level16_cold_pair.kvduC6/study/cold_Nstar/fields_history.npz) ·
[Artifact checksums](../../outputs/level16_cold_pair.kvduC6/artifact_hashes.json)
