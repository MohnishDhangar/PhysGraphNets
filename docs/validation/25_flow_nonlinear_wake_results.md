# DFG wake phase under one Picard or Newton correction

**N1 passed all locked startup and wake gates from rest in 91.33 s.
Converged Newton passed the same gates in 158.32 s.**
The observed complete-request ratio was 1.734×. This is one measured
request per arm on the archived level-8 mesh at 5 ms.

## 1. Formulation and experiment

This study isolates how convection is handled in Taylor–Hood P2/P1,
backward Euler startup and 5 ms BDF2 on the archived level-8 mesh.
Every arm uses the new-time essential trace, Laplacian viscosity,
identical quadrature and forcing, and the natural zero conormal at the
outlet. The mixed pressure has the traction datum. Pressure at rest is
unavailable. The DFG case is the fixed-interval benchmark, while the
gate in this report uses the independent discrete level-8 trajectory
through 6.16 s. The published 8 s and mesh-refinement claims require
separate evidence.
[Formulation audit](24_flow_formulation_consistency.md) ·
[FEATFLOW DFG 2D-3](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark3_re100.html)

The prior same-history probe found a local consistency defect from
extrapolated convection. This experiment tests whether correcting that
defect also reduces accumulated from-rest wake error at lower cost
than converged Newton. The single-step, autonomous-segment and
from-rest comparisons address those questions in sequence.
[Prior phase audit](24_flow_pressure_lift_phase_audit.md)

On free velocity rows and all pressure rows, the implicit residual is

$$
R_m=M(\alpha u/\Delta t-\bar u)+\nu K u+C(u)u+B^T p-f,
\qquad R_c=Bu .
$$

Here $B$ is negative weak divergence, $\alpha=1$ at startup and $3/2$
thereafter. The history derivative term $\bar u$ is $u_n/\Delta t$
for BE and $(2u_n-u_{n-1}/2)/\Delta t$ for BDF2. The Newton block adds
both $C(u)\,\delta u$ and $C(\delta u)\,u$ to the linear velocity
operator. The fully implicit residual is assembled independently of
the current-system KSP residual. Its combined norm is Euclidean after
zeroing the prescribed-velocity rows, with unweighted momentum and
continuity blocks and the pressure-lumped weak-divergence norm reported
separately. The strongly imposed reactions remain available to the
offline verification. [Prepared experiment](../../src/physgraph/fem/nonlinear_wake.py)

| Arm | Per-step work |
| --- | --- |
| O0 | One coupled Oseen solve with explicit extrapolation of advecting velocity |
| P1 | O0 followed by one Oseen resolve with the predicted advecting field and unchanged history RHS |
| N1 | Exactly one residual-decreasing Newton correction from the velocity extrapolation with the new trace |
| Nstar | Newton to the existing tolerance from the same predictor as N1 |
| P1_to_Nstar | P1 followed by Newton to the same tolerance as Nstar on the same history |

The Newton predictor uses the previous solved pressure and a zero
algebraic guess at startup. Its velocity predictor is the previous
velocity at BE and $2u_n-u_{n-1}$ at BDF2. The converged arms use
$10^{-12}+10^{-11}R_0$ with the same declared base predictor for $R_0$.
N1 accepts one Armijo-decreasing correction or one that already
satisfies the strict residual threshold. O0, P1 and N1 accept a finite
state with the prescribed trace and weak-continuity defect at most
0.02. The latter three arms remain approximate even when they pass the
physical gate. Each step commits both history levels and physical
pressure once. The factor is refreshed at BE/BDF2 transition, cold
restart and every 16 steps, and there is one refresh/retry on linear
failure. The current operator, current residual and accepted or
rejected attempts are recorded.

García-Archilla and Novo analyze a semi-implicit BDF2 scheme with
inf-sup stable elements and grad-div stabilization. Pollock and
colleagues study Picard–Newton for stationary equations. PETSc documents
adaptive inner tolerances as a separate possible optimization.
[García-Archilla and Novo](https://arxiv.org/abs/2112.12446) ·
[Pollock et al.](https://arxiv.org/abs/2402.12304) ·
[PETSc inner tolerances](https://petsc.org/release/manualpages/SNES/SNESKSPSetUseEW/)

## 2. Acceptance protocol

The supplied SciPy probe independently checks four solved times and
the native surface integration is checked against independently
archived reactions. Two profiles of 24 contiguous wake steps per arm
run on identical starting history with alternating arm order.
Their cost model is setup plus 1,232 times mean measured advance cost,
plus 441 times mean output-frame cost, plus the measured short-request
serialization. It uses wake steps as a proxy for the whole trajectory.
Full payload serialization is measured in the actual cold requests.

The segment stage starts once from archived history at 4 s and once
at 5 s. Every later state is self-generated. Both segments must improve
unshifted normalized pressure-lift RMS and RMS lift zero-crossing
offset by at least 10 percent against O0. The same zero crossings must
match, with no missing crossing and no continuity, trace or flux
failure. Both profile estimates must be at least 2 percent below
the paired Nstar estimate. The qualifying arm with lowest median
estimated cold time gets the single fixed-cost from-rest slot.
The budget is 300 s for the fixed-cost request and 420 s for Nstar
if the selected arm passes both locked physical windows first.
All output times stay on the verified archive grid.

The from-rest screen uses the same eight samples per startup and wake
window at 20 ms spacing. The dense stage additionally samples the lift
and pressure trace every 5 ms from 4.0 through 6.16 s. The locked FE and
normalized drag, lift and signed pressure-difference limits are 5%
per quantity. The exact trace limit is $10^{-12}$, the net flux limit
is 0.00205 and the weak-divergence limit is 0.02. Phase and amplitude
diagnostics use raw crossing brackets and unshifted physical samples.
An offset fit is reported only for interpretation.

## 3. One-step causal probes

These are evaluations of one solved endpoint with both predecessor
velocities supplied from the independent archive. Pressure at the
immediately preceding endpoint is also available to the Newton guess.
The native surface-force and volume-reaction checks passed before any
profiles or segments. The four SciPy coefficient-error comparisons
match within the declared $10^{-8}$ absolute and $10^{-3}$ relative
limits. The exact controls match the archived native FE norms to the
predeclared relative $10^{-8}$ bound.

| Solved time | O0 pressure-lift error | P1 | N1 | Nstar | P1_to_Nstar |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4.0 s | 5.0520e-5 | 4.3642e-6 | 8.9239e-10 | 2.6888e-15 | 3.2203e-13 |
| 5.0 s | 6.4122e-4 | 7.8011e-6 | 9.1755e-7 | 4.9877e-14 | 1.5266e-15 |
| 5.5 s | 7.9034e-4 | 3.0990e-5 | 2.0489e-6 | 3.8303e-15 | 5.8287e-15 |
| 6.0 s | 7.2722e-4 | 5.4665e-6 | 2.3984e-7 | 1.8707e-14 | 9.2482e-14 |

The table uses absolute force coefficient units. Each per-frame
manifest also includes percentages of the locked scales, absolute and
relative FE errors, the transverse pressure coefficient, and the
pressure trace error. For example at 5.5 s the pressure-lift errors for
O0, P1 and N1 are about 0.1655%, 0.00649% and 0.000429% of the
published lift scale. The N1 free momentum residual there is
$5.07\times10^{-6}$, consistent with an approximate method despite a
large reduction in the observable.

## 4. Wake timing profiles

The table reports means of per-step advance within each repeat,
the two 1,232-step projections, and actual counts per 24 steps.
Cold profile requests rebuild solver and monitor state with a shared
JIT disk cache. There were three numeric factor refreshes per repeat.

| Arm | Warm advance (ms/step) | 1,232-step estimate (s) | Oseen / Picard / Newton solves | Krylov iterations |
| --- | ---: | ---: | ---: | ---: |
| O0 | 81.16 / 82.58 | 104.15 / 106.02 | 24 / 0 / 0 | 192 |
| P1 | 153.00 / 151.13 | 192.77 / 190.25 | 24 / 24 / 0 | 390 |
| N1 | 95.24 / 93.84 | 121.67 / 120.18 | 0 / 0 / 24 | 235 |
| Nstar | 184.80 / 185.53 | 232.00 / 233.15 | 0 / 0 / 56 | 480 |
| P1_to_Nstar | 251.84 / 263.61 | 314.47 / 329.20 | 24 / 24 / 36 | 657 |

Picard initialization saved 20 Newton corrections per profile. Total
mixed solves rose from 56 to 84 and total Krylov work from 480 to 657.
The measured 24-step complete requests rose from 5.48–5.57 s to
7.09–7.38 s. Retain the direct Newton predictor in the exact solver.
The fixed-cost N1 and P1 arms both pass the projection-based cost
test. The estimates do not establish a complete-request ratio.

## 5. Contiguous wake segments

| Start | Arm | Steps | Request (s) | Unshifted pressure-lift RMS | Lift crossing RMS offset (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4.0 s | O0 | 432 | 39.87 | 5.4237% | 6.0753 |
| 4.0 s | P1 | 432 | 73.23 | 0.2024% | 0.2502 |
| 4.0 s | N1 | 432 | 43.52 | 0.00520% | 0.00630 |
| 5.0 s | O0 | 232 | 23.60 | 2.6690% | 3.0501 |
| 5.0 s | P1 | 232 | 43.26 | 0.09650% | 0.11566 |
| 5.0 s | N1 | 232 | 25.26 | 0.00581% | 0.00699 |

All arms finished with eligible trace, flux and weak continuity.
Eleven crossings at 4 s and six at 5 s all matched. O0's last
crossing led the archive by 11.75 and 5.31 ms after the two starts.
P1 reduced those leads to 0.461 and 0.195 ms. N1's interpolation
estimates are below 0.02 ms and share the archived 5 ms crossing
brackets. They establish agreement at the sampled resolution. The
small offsets within those brackets do not resolve sub-millisecond
physical phase. The manifests retain brackets, peaks, amplitudes and
signed errors for each quantity without time-shifting the scored
samples.

After the 4 s seed, O0's first confirmed four-sample exceedance
above the 5% lift scale was detected at 5.085 s. It was detected
at 5.870 s after the 5 s seed. No such exceedance was sustained for
P1 or N1 in either segment. These timestamps are the fourth samples
of their streaks. Both candidates pass the predeclared two-segment
and projected-cost gates. N1 wins the sole from-rest slot with a
120.92 s median estimate versus 191.51 s for P1.

## 6. From-rest accuracy and latency

N1 independently generated all 1,232 native velocity and pressure
states. It passed the startup and wake screen. Its largest true
implicit momentum residual was $5.93\times10^{-6}$ and its largest
evolved weak-divergence norm was $4.52\times10^{-15}$. All N1 Newton
line searches accepted fraction 1. The solver used one Newton
correction at every step with zero linear retries.

Dense from-rest pressure-only lift RMS was 0.00526% and viscous-only
lift RMS was 0.000651% of the fixed lift scale. Total lift RMS over that
dense support was 0.00582%. At the final measured crossing the
reference and N1 both have the same [6.100, 6.105] s bracket, with the
interpolated N1 time about 0.015 ms later. The historical natural-outlet
O0 was about 24.1 ms early at the same crossing. The matched segments
and the from-rest N1 run isolate the use of the nonlinear correction,
with geometry, timestep, outlet and observable evaluator fixed.

| Arm | Window | Velocity FE | Pressure FE | Drag RMS | Lift RMS | Signed Δp RMS | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| N1 | Startup | 3.87156e-05% | 7.05534e-07% | 2.00326e-07% | 1.00562e-07% | 3.59675e-06% | Pass |
| N1 | Wake | 0.00751962% | 0.00700612% | 8.6795e-05% | 0.0138086% | 0.00227485% | Pass |
| Nstar | Startup | 6.11252e-11% | 2.08986e-12% | 1.639e-12% | 4.23414e-13% | 3.09229e-11% | Pass |
| Nstar | Wake | 8.12261e-10% | 7.47018e-10% | 7.55663e-12% | 8.50208e-10% | 1.23656e-10% | Pass |

The exact boundary maximum was zero and the largest locked flux and
projected divergence were below $2\mathbin{\times}10^{-16}$ and
$6\mathbin{\times}10^{-15}$, respectively.

| Arm | Cold request (s) | Setup (s) | Advance (s) | Assembly (s) | Factor setup (s) | KSP solve (s) | Nonlinear residual (s) | Projection (s) | Output and checkpoint write (s) | Newton corrections | KSP iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N1 | 91.33 | 0.83 | 86.78 | 25.20 | 8.08 | 47.92 | 4.24 | 3.34 | 0.16 | 1232 | 7545 |
| Nstar | 158.32 | 0.91 | 153.60 | 51.23 | 8.00 | 85.83 | 6.37 | 3.35 | 0.22 | 2560 | 13460 |

Advance includes assembly, factor setup, linear solves and the nonlinear
residual. Independent archive comparisons are offline. N1 used
675 MiB and Nstar used 706 MiB peak process RSS in their respective
batches. Their serialized output payloads were about 3.92 MB each. Cold request time includes all 1,232 steps, setup,
projection, diagnostics and serialization.

## 7. Decision and scope

N1 is the preferred fixed-cost method for the tested DFG request.
It saved 42.3% cold wall time versus matched Nstar.
The observed ratio was below 2×. The fixed extra Picard resolve is
useful for attributing the convection error. Keeping it as a warm
start for the exact solver increased wall time in both profiles.
Preserve Nstar as the numerical control. Replicate the complete-request
timing and validate mesh and timestep scope before promoting N1 beyond
this bounded request. A timing replication on the existing case is the
next bounded experiment. Graph training remained paused.

For future learned approaches, use the qualified N1 request as the
measured numerical comparator on this mesh and timestep. A direct model
would need to enforce trace and weak continuity on the velocity fed
into its next step, with pressure and lift assessed independently.
A coarse closure would need to demonstrate viable wake history from
its own rollout. Training with solver feedback motivates evaluating
such self-generated states. [Prior closure audit](flow_m1_closure_failure_audit.md) ·
[Solver-in-the-Loop](https://proceedings.neurips.cc/paper/2020/hash/43e4e6a6f341e00671e123714de019a8-Abstract.html)

## 8. Tests, plots and provenance

The focused flow suite exited 0 with 38 passing tests. The first full
suite attempt stopped before reporting totals. The completed retry
exited 0 with 702 passed and 10 skipped in 158.30 s. Nine skips require
an explicit GPU run and one exercises the missing-FEniCSx path. Both
completed suites used source revision `2feb10d`.
[Focused log](../../outputs/nonlinear_wake_closeout.5wQ91C/focused.log) ·
[Full-suite log](../../outputs/nonlinear_wake.ltHMBv/full_retry.log)

The scalar sine-case convergence demo exited 0 at the same revision.
On the 8, 16 and 32 grids, relative L² errors were 0.04221, 0.01072 and
0.002701. Relative H¹ seminorm errors were 0.1944, 0.09777 and 0.04906.
[Convergence manifest](../../outputs/nonlinear_wake_closeout.5wQ91C/convergence/convergence_manifest.json)

The original science manifest and all 36 request archives and
checkpoints passed SHA-256 verification. All 21 figures were regenerated
from these results at `2feb10d`. The cylinder pressure figures now
include both planned trace times, 5.69 and 6.10 s, selected by integer
timestep index. Figure generation used the saved trajectories.
[Science manifest](../../outputs/nonlinear_wake.ltHMBv/science/manifest.json) ·
[Figure manifest](../../outputs/nonlinear_wake_closeout.5wQ91C/plots_manifest.json) ·
[Cylinder pressure](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/cylinder_pressure.png) ·
[From-rest lift](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/lift_history.png) ·
[Pressure lift](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/pressure_lift_history.png) ·
[Viscous lift](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/viscous_lift_history.png) ·
[Transverse pressure mode](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/transverse_mode_history.png) ·
[Lift amplitude](../../outputs/nonlinear_wake_closeout.5wQ91C/from_rest_plots/amplitude_errors.png) ·
[4 s segment phase](../../outputs/nonlinear_wake_closeout.5wQ91C/segment_800_plots/phase_offsets.png) ·
[5 s segment phase](../../outputs/nonlinear_wake_closeout.5wQ91C/segment_1000_plots/phase_offsets.png)

A fresh preflight-only replay exited 0 at `f57888e`, reproducing four
archive-seeded probes and seven force checks. In a separate offline
check, the original locked screen recomputed the startup and wake
scores from the saved P2/P1 fields and fresh force and flux evaluations.
All four windows passed, with aggregate scores and maxima within
`3.74e-17` of the recorded values. The saved pressure timestamps
matched the physical step times for all 1,232 steps of each arm.
[Preflight manifest](../../outputs/nonlinear_wake_preflight.qlwyDL/science/manifest.json) ·
[Locked rescore manifest](../../outputs/nonlinear_wake_preflight.qlwyDL/locked_rescore_manifest.json)

### Reproduction

Run from this experiment worktree with the pinned CPU environment.
The archive is in the root checkout. The prior independently computed
probe manifest is in the earlier clean audit checkout, or can be
provided at another location with the identical hash. The checks
intentionally reject a different archive, screen or prior probe.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-nonlinear-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
mkdir -p outputs
run="$(mktemp -d outputs/nonlinear_wake.XXXXXX)"
cfg=configs/experiments/flow_nonlinear_wake_v1.json
archive=../../outputs/cylinder_full_qualification_20261112/level8_dt0.005/trajectory.npz
prior=../flow-pignn-m1/outputs/flow_gate_root_cause.vdFKXE/manifest.json

(cd configs/experiments && sha256sum -c flow_nonlinear_wake_v1.sha256)
sha256sum "$archive" configs/experiments/flow_model_screen.json "$prior"
timeout 1100s "$py" scripts/run_flow_nonlinear_wake.py \
  --config "$cfg" --archive "$archive" --prior-probe "$prior" --output "$run/science"

"$py" -m pytest -q tests/test_flow_nonlinear_wake.py tests/test_flow_pressure_correction.py \
  tests/test_flow_outlet_consistency.py tests/test_flow_pressure_lift_modes.py \
  tests/test_flow_wake_phase.py tests/test_prepared_cylinder_flow.py \
  tests/test_flow_model_screen.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

Use the same config with --preflight-only and a fresh output directory
to replay only the force and single-step causality checks. Each run
writes a manifest with separate offline field scoring, preparation,
assembly, current KSP residual, factor refresh, solve, native
reconstruction, projection, physical diagnostics and serialization
timers. The archive and end-history checkpoint for every request have
SHA-256 digests. Wake plots include total, pressure and viscous lift,
transverse pressure mode, angular pressure, crossing offsets and
peak amplitude difference.

- Case mesh has 4,148 positively oriented triangles, 17,256 velocity
  DOFs and 2,240 pressure DOFs.
- Hardware is an AMD Ryzen 5 5600H and one MPI rank. DOLFINx 0.10.0,
  PETSc 3.25.6, NumPy 2.5.4, SciPy 1.18.1 and Python 3.12.13 ran in float64 with OpenBLAS, OpenMP
  and MKL each pinned to one thread. Each measured request constructs
  a new solver and evaluator within its worker process, using a shared
  JIT disk cache. Peak RSS is process-wide, not an isolated arm maximum.
- Initial commit 0603a7722f8a623ee23db1dbb2847b20c6b64f5d.
  The initial measurement worker used 27d573d3341bfac14d702030a0dfe4784a886159 and
  source SHA-256 ce2a0466fdb70ae6b67ce35495c0bf93154a22722853162d0b65595d2ca4b16c.
  It was terminated with status 143 during the 5 s segment batch.
  The completed requests were imported by hash into fresh directories.
  The continuation changed orchestration and the rank check only and
  preserves the execution revision of each imported request.
- Protocol SHA-256 458609b9ca60f3e039b424fe6d39ee510b59bf727fee18a59b1b445eb01d35d0.
  Archive SHA-256 88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071.
  Frozen screen SHA-256 ef849b7273843c287fd5f84a06f26b6017e42bead2707e000952bee271b43725.
  Prior independent probe SHA-256 bf2eb0066fd96df8da4fcdd902653eb7f3eb6e12655b8161d5bd58afe29388e2.
- The first invocation exited 1 before the scientific comparison.
  The new config omitted the required 3 s force-check frame. The
  failure manifest remains under outputs/nonlinear_wake.VeUYRx/science.
  Commit 27d573d added this archived frame and preserved the gates.

- Continuation execution commit f2feb63616181af90484aa3c32a86d75bc43e238 and
  source SHA-256 a2c552217938b3bccce8be84387ebed0fa99771cc4b79561769cbdc02393bd71.
- Initial partial manifest SHA-256
  fae364c9af01659a6072fe48fd4a2b7e23af2508455284995f89a102ee3513da
  in outputs/nonlinear_wake.aJlCkc/science.
- Gated N1 manifest SHA-256
  cfbb0fd1a0e06c78c00ddbd5128581fd3986a3d04edfdb73691294e5689665e5
  in outputs/nonlinear_wake.jteEwZ/science. That batch exited 0 after
  its predeclared three-request limit and a passing N1 window pair.
- Combined manifest SHA-256
  9a2db57e2836df09b8f0c3b94ca0f2cb82ab0bcccdc19c5a564b84a6cbfb69d8
  at outputs/nonlinear_wake.ltHMBv/science/manifest.json. Both cold request arrays and the raw lift plots are stored
  beside it. The combined science command exited 0.

When a worker has a shorter process limit, split the request batches.
Run the following commands in separate worker invocations while retaining
the same environment and output root. Advance past a batch only if the
manifest reports a pause and permits the next stage.

```bash
runner=scripts/run_flow_nonlinear_wake.py
"$py" "$runner" --config "$cfg" --archive "$archive" --prior-probe "$prior" \
  --max-requests 13 --output "$run/baseline"
"$py" "$runner" --config "$cfg" --archive "$archive" --prior-probe "$prior" \
  --continue-from "$run/baseline/manifest.json" --max-requests 3 --output "$run/segments"
"$py" "$runner" --config "$cfg" --archive "$archive" --prior-probe "$prior" \
  --continue-from "$run/segments/manifest.json" --max-requests 1 --output "$run/candidate"
"$py" "$runner" --config "$cfg" --archive "$archive" --prior-probe "$prior" \
  --continue-from "$run/candidate/manifest.json" --max-requests 1 --output "$run/matched"
```
