# M3. DFG N1 cold timing and same-geometry refinement

## 1. Outcome

N1 passed all locked level-8 startup and wake gates in three fresh
requests. Converged Newton (Nstar) also passed in all three. N1 was
faster in every matched pair. The median speedup was **1.762×**, with
a descriptive range of **1.586×–1.782×**. No pair reached 2×.

The level-16 reference passed its provenance and formulation checks.
The first startup profiling worker hit the memory ceiling before it
completed the profile. Level-16 cold qualification and runtime comparison remain pending. Graph training remained paused.
[Level-8 controller and plots](../../outputs/n1_m3_level8.HCBch9/study/manifest.json) ·
[Sealed advancement evidence](../../outputs/n1_m3_level8.HCBch9/level8_gate.json) ·
[Level-16 controller](../../outputs/n1_m3_level16.XitwLf/study/manifest.json)

## 2. Level-8 accuracy reproduction

The historical level-8 trajectory, frozen screen and original
nonlinear-wake protocol matched their pinned SHA-256 identities.
The reference contains 4,148 positively oriented triangles, 17,256
velocity DOFs and 2,240 pressure DOFs. Seven force checks reused
independent archived reactions and validated the natural outlet and
the original surface force convention. The historical N1 and Nstar
records passed fresh offline rescoring. The two short fresh-worker
smokes reproduced all eight startup field outputs and pressure
traces exactly.

Every measured request integrated 1,232 steps from rest through
6.16 s on the 5 ms grid. Pressure timestamps matched the solved
velocity step in every record. The solver kept its own internal
history. Velocity projection was applied to the output only.
Reference comparisons took place after integration and serialization.
The independent screen rescored the saved native P2/P1 fields for
each request using the original two windows. The table is in percent
and gives the same results for all three repeats of each arm.

| Arm | Window | Velocity FE | Pressure FE | Drag RMS | Lift RMS | Signed Δp RMS | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| N1 | Startup | 0.00003872 | 0.0000007055 | 2.003e-7 | 1.006e-7 | 3.597e-6 | Pass |
| N1 | Wake | 0.007520 | 0.007006 | 0.00008679 | 0.01381 | 0.002275 | Pass |
| Nstar | Startup | 6.113e-11 | 2.090e-12 | 1.639e-12 | 4.234e-13 | 3.092e-11 | Pass |
| Nstar | Wake | 8.123e-10 | 7.470e-10 | 7.557e-12 | 8.502e-10 | 1.237e-10 | Pass |

The largest trace defect was zero. The largest absolute locked flux
was below 1.7e-16 and the largest projected weak divergence below
5.1e-15. Internal weak divergence was at most 4.52e-15 for N1
and 4.56e-15 for Nstar. The maximum true nonlinear residual was
5.93e-6 for N1 and 1.11e-12 for Nstar. N1 accepted exactly one
Newton correction at every step. Its dense pressure-only lift RMS
was 0.005255% of the locked lift scale. Its last crossing near
6.10 s shares the reference sampled bracket [6.100, 6.105] s.
The plots retain original-time total, pressure-only and viscous lift,
the transverse cylinder pressure mode, full pressure traces,
crossing offsets and peak amplitude errors.
[Pair 1 lift](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/lift_history.png) ·
[Pressure lift](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/pressure_lift_history.png) ·
[Viscous lift](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/viscous_lift_history.png) ·
[Transverse pressure mode](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/transverse_mode_history.png) ·
[Cylinder pressure](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/cylinder_pressure.png) ·
[Crossing offsets](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/phase_offsets.png) ·
[Amplitude errors](../../outputs/n1_m3_level8.HCBch9/study/pair_1_plots/amplitude_errors.png)

## 3. Level-8 timing replication

All six requests used separate sequential worker processes on the
AMD Ryzen 5 5600H, with the same CPU affinity, one MPI rank, float64
and one thread each for OpenBLAS, OpenMP and MKL. Both arms created
fresh solver and evaluator objects with the shared pre-warmed
DOLFINx JIT disk cache. First-time JIT compilation is excluded from
the interpretation. Timing included physical evolution, projection,
diagnostics and field and checkpoint serialization. Archive
preloading, offline scoring and the independent reread were outside
the measured request. Peak RSS is process-wide.

Measurements used revision `fbbf1d46f1e4c4304a107aed283ac4b06fde5b94`,
source SHA-256 `40c2cb6c4321df0bf3d6261a97a4572800d2a6218d3fbd29442f7b7d3ae6cd24`,
Python 3.12.13, DOLFINx 0.10.0, PETSc 3.25.6, NumPy 2.5.4 and
SciPy 1.18.1. [Level-8 protocol](../../configs/experiments/flow_n1_m3_level8.json)

| Pair | Order | Nstar (s) | N1 (s) | Saved (s) | Nstar/N1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Nstar → N1 | 159.059 | 89.257 | 69.802 | 1.782× | Both pass |
| 2 | N1 → Nstar | 150.918 | 85.650 | 65.268 | 1.762× | Both pass |
| 3 | Nstar → N1 | 152.406 | 96.085 | 56.321 | 1.586× | Both pass |
| Historical, separate revision | N1 → Nstar | 158.324 | 91.326 | 66.998 | 1.734× | Both pass |

N1's median was 89.257 s, range 85.650–96.085 s. Nstar's median
was 152.406 s, range 150.918–159.059 s. The six measured requests
used 733.377 s of the 1,800 s cap. The reversed-order ratio differed
from the mean of pairs 1 and 3 by 4.42% of the median ratio.
Within-arm spreads were 11.69% and 5.34% of median time, below
the 15% stop threshold in the protocol. The slowest and fastest
ratios occurred with the same order. Endpoint temperature and
frequency snapshots are retained in the manifest. Three pairs
support a repeatable advantage in the observed runs and give limited
evidence about order and temperature effects.

| Median stage | N1 | Nstar |
| --- | ---: | ---: |
| Setup (s) | 0.959 | 0.958 |
| Advance (s) | 84.652 | 147.767 |
| Assembly within advance (s) | 24.589 | 49.676 |
| Preconditioner setup (s) | 8.132 | 7.911 |
| KSP solve (s) | 46.623 | 81.896 |
| Current-system linear residual (s) | 0.603 | 1.164 |
| Nonlinear residual (s) | 4.006 | 6.057 |
| Native field reconstruction (s) | 0.050 | 0.050 |
| Projection (s) | 3.163 | 3.186 |
| Physical diagnostics (s) | 0.161 | 0.173 |
| Payload and checkpoint serialization (s) | 0.164 | 0.263 |
| Offline score plus reread, separate medians (s) | 0.275 + 0.462 | 0.828 + 0.594 |
| KSP iterations | 7,545 | 13,460 |
| Factor refreshes | 78 | 78 |
| Newton corrections | 1,232 | 2,560 |
| Peak process RSS range (MiB) | 614–688 | 614–617 |

Per-step work, line-search trials, failure records, request
configuration, and output and checkpoint digests are in the raw
manifests. The figure generator uses the saved trajectories.

## 4. Level-16 reference provenance

The independently checked historical monolithic level-16 trajectory
runs from rest through 8 s at 5 ms. Its SHA-256 is
`18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2`.
The native mesh hash is
`0f794a76dd693b0d90b47057e584006534708a63af13e305af56e8e85d006f01`.
The mesh contains 14,642 positive triangles, 59,888 velocity DOFs and
7,651 pressure DOFs. The minimum signed area was 3.068e-6 m².

The reference validates the exact DFG mesh and boundary tags, the
native layouts, rest velocity, pressure availability starting at
0.005 s, uniform timestamps, prescribed trace, zero Laplacian conormal
and the native force convention. The historical code revision was
`fdf0d8476456e5340a71d7c0fef02a5ddf568273`. Its manifest marked
the worktree dirty and verified an unchanged launch source fingerprint.
The independent DOLFINx comparison covered the initial projection and
all 1,600 time steps, with maximum native velocity and pressure
differences of 1.554e-10 and 1.213e-10 against a 1e-9 tolerance.
The artifact audit and historical solver manifest were also verified
by their pinned hashes. [Level-16 protocol](../../configs/experiments/flow_n1_m3_level16.json)

## 5. Level-16 resource gate, accuracy and timing

The controller stopped the first N1 startup profile at its RSS
ceiling. Its timing marker confirms that archive loading finished
and the timed request began. The controller recorded 1.995 s in
the measured phase, 13.616 s of worker process wall time and exit
status `-9`. The attempt ended before a complete 24-step
profile, field archive or checkpoint could be written. This was a resource stop
before acceptance scoring.

The profiling ceiling was Linux available physical memory at worker
launch less the predeclared 512 MiB reserve. The measurement revision
recorded the stop reason and charged time. The exact ceiling and
sampled RSS are unavailable for that failed attempt. The subsequent
reporting revision records both values in new attempts. No central
or conservative cold estimate is available without the matched phase
profiles. The experiment stopped at the first profile. N1 level-16
accuracy, Nstar level-16 agreement for the new implementation, and
the relative cold runtime all remain unmeasured.
[Stopped worker timing](../../outputs/n1_m3_level16.XitwLf/study/profile_0_N1_attempt_1/timing.json) ·
[Worker log](../../outputs/n1_m3_level16.XitwLf/study/profile_0_N1_attempt_1/worker.log)

The planned resource forecast weights startup and developed phases
using measured step costs at 0, 3, 4 and 5.5 s, then adds setup,
output and serialization. Its conservative envelope uses the maximum
measured phase rate and a 15% margin. The earlier level-8 wake-only
forecasts exceeded actual cold times by 32.4% for N1 and 46.9% for
Nstar. That discrepancy is preserved in the resource model as
calibration context. It supplies no level-16 timing data.

## 6. Recommendation and external scope

Use N1 as the qualified CPU baseline for the tested level-8 request.
Complete the level-16 profiles on an allocation with more available
physical memory under the same numerical and wall-time contracts.
Reuse the sealed level-8 gate with the pinned measurement revision.
Run one cold pair only if the matched phase profiles support it
within the remaining budget. Keep PIGNN training paused.

This milestone covers same-geometry resolution transfer only.
The earlier benchmark study passed its finest published summary
and independently checked the discrete trajectory. Its separate
spatial and temporal refinement gates failed. M3 adds no new
evidence for an 8 s published benchmark claim or for unseen geometry.

## 7. Verification and artifact provenance

The initial pre-run focused selection passed 25 tests. After the
postprocessing fix, the extended focused suite exited 0 with
**48 passed**. The full suite exited 0 with **713 passed and
10 skipped** in 211.72 s. Nine skips require explicit GPU runs.
One exercises the missing-FEniCSx path. The scalar sine-case
mesh demo exited 0 on the 8, 16 and 32 grids, with relative L²
errors 0.04221, 0.01072 and 0.002701. The final verification used
revision `4e7e34b`. [Focused log](../../outputs/n1_m3_level8.HCBch9/focused.log) ·
[Full-suite log](../../outputs/n1_m3_level8.HCBch9/full.log) ·
[Convergence manifest](../../outputs/n1_m3_level8.HCBch9/convergence/convergence_manifest.json)

The first figure invocation exited 1 because a relative archive path
was joined twice. The fix uses verified absolute payload paths and
publishes figures from staging while preserving an incomplete plot
attempt. The retry exited 0 at `4e7e34b`. An independent artifact
audit verified 24 request files and all 21 figures. All six fresh
cold payloads reproduced historical native field arrays and cylinder
pressure traces bit for bit. The original timing and result
manifests retain their measured source identity.
[Original plotting log](../../outputs/n1_m3_level8.HCBch9/plots.log) ·
[Plotting retry](../../outputs/n1_m3_level8.HCBch9/plots_retry.log) ·
[Artifact audit](../../outputs/n1_m3_level8.HCBch9/artifact_audit.json)

## 8. Replay commands

Run from the isolated M3 worktree after verifying the path variables.
Keep each output path for one study. Each invocation with a request
limit resumes the controller manifest and skips completed requests.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-m3-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
runner=scripts/run_flow_n1_m3.py
ref=../../outputs/cylinder_full_qualification_20261112
historical=../flow-nonlinear-wake/outputs/nonlinear_wake.ltHMBv/science/manifest.json
run8="$(mktemp -d outputs/n1_m3_level8.XXXXXX)"
run16="$(mktemp -d outputs/n1_m3_level16.XXXXXX)"

(cd configs/experiments && sha256sum -c flow_n1_m3_level8.sha256 -c flow_n1_m3_level16.sha256)

level8() {
  "$py" "$runner" run --level 8 --config configs/experiments/flow_n1_m3_level8.json \
    --archive "$ref/level8_dt0.005/trajectory.npz" --historical "$historical" \
    --output "$run8/study" "$@"
}
level16() {
  "$py" "$runner" run --level 16 --config configs/experiments/flow_n1_m3_level16.json \
    --archive "$ref/level16_dt0.005/trajectory.npz" --level8 "$run8/study/manifest.json" \
    --output "$run16/study" "$@"
}

level8 --phase preflight
level8 --max-requests 2
level8 --max-requests 2
level8 --max-requests 2
level8 --phase plots
# Advance only when the level-8 manifest reports level8_gate_passed.
level16 --phase preflight
# Repeat this bounded invocation while the manifest reports a pause.
level16 --max-requests 4

# Generate level-16 plots after the cold pair has completed.
level16 --phase plots

"$py" -m pytest -q tests/test_flow_n1_m3.py tests/test_flow_nonlinear_wake.py \
  tests/test_flow_outlet_consistency.py tests/test_flow_pressure_lift_modes.py \
  tests/test_flow_pressure_correction.py tests/test_prepared_cylinder_flow.py \
  tests/test_flow_model_screen.py tests/test_flow_wake_phase.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run8/convergence"
```

The archived level-16 qualification uses the native historical
trajectory. Its study-level spatial and temporal acceptance is a
separate question, as are mesh convergence, other timesteps, the
published 8 s DFG benchmark, and unseen geometries.

To continue from the existing level-8 gate on a host with a larger
available-memory allocation, run the following from the M3
worktree. Use a new level-16 output directory to retain the failed
attempt. The detached worktree pins the same source as the
sealed level-8 gate. Retain the existing 1,800 s upper bound.

```bash
git worktree add --detach ../flow-n1-m3-resource-replay fbbf1d46f1e4c4304a107aed283ac4b06fde5b94
cd ../flow-n1-m3-resource-replay
original_level8=../flow-n1-m3/outputs/n1_m3_level8.HCBch9/level8_gate.json
run16="$(mktemp -d outputs/n1_m3_level16.XXXXXX)"
py=../../.fenicsx-env/bin/python
ref=../../outputs/cylinder_full_qualification_20261112
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg

level16_saved_gate() {
  "$py" scripts/run_flow_n1_m3.py run --level 16 \
    --config configs/experiments/flow_n1_m3_level16.json \
    --archive "$ref/level16_dt0.005/trajectory.npz" --level8 "$original_level8" \
    --output "$run16/study" "$@"
}
level16_saved_gate --phase preflight
# Use the same output path in subsequent invocations.
level16_saved_gate --max-requests 4
```
