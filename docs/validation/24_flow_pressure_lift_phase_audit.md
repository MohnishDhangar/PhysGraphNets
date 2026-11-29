# DFG pressure lift and autonomous wake phase

No accelerated arm met the locked autonomous gates. Solving the coupled
Oseen equations with the archive's natural outlet drove internal weak
divergence to about $10^{-11}$ and improved the worst exact-history
short continuation. Started from rest, it increased 5 ms wake lift
error from 18.77% to 23.20%. PIGNN training stays on hold.

## Formulation and evidence scope

The [formulation audit](24_flow_formulation_consistency.md) derives each
BE/BDF2 update. The independent monolithic archive uses nonlinear
convection at the new time and natural Laplacian traction at the outlet.
The historical approximate split replaces the advecting velocity with
a two-state extrapolation, solves a single approximate pressure
correction, and imposes a zero pressure trace. That trace constrains
the discrete problem. The two coupled short controls retain the
extrapolation and solve the mixed linear equations on the current
system to tolerance. One retains the pressure constraint and the other
restores the natural traction. The experimental solver remains separate
from the default. [Coupled implementation](../../src/physgraph/fem/coupled_oseen.py)

Every from-rest arm uses native Taylor–Hood P2 velocity and P1 pressure,
starts with zero velocity and has no solved pressure at time zero.
The scoring windows contain eight frames each, at 0.02–0.16 s and
6.02–6.16 s with 20 ms spacing. The dense diagnostic samples 4.00–6.16 s
every 5 ms at identical physical times. The level-8 polygon has 4,148
triangles, 17,256 velocity DOFs and 2,240 pressure DOFs. Its minimum
triangle area is $1.23 \times 10^{-5}$ and its obstacle has 128 edges.
The fixed same-mesh 5 ms BDF2 archive is the independent scoring
reference. Mesh and timestep refinement estimate discretization error
separately. Published FEATFLOW summary verification concerns the full
8 s experiment and has a separate gate.

## Pressure and viscous force

The independent native surface quadrature and the prepared surface
evaluator agreed within `1.78e-15` in coefficient units over seven
archived snapshots. A unit pressure shift changed the integrated force
by at most `3.20e-16` in unscaled force units. The reconstructed volume
residual agrees with the archived nodal reaction within `5.49e-17`
componentwise. The weak reaction remains a separate discretization
diagnostic, and all scores use the locked surface conormal. The tests
cover normal orientation, polynomial quadrature and exact affine
pressure force on the actual polygon.
[Force and phase implementation](../../src/physgraph/evaluation/flow_wake_lift.py)

For a circle of radius $R$, the fluid outward normal points into the
cylinder. The body pressure force is

$$
F_p=-R\int_0^{2\pi}p(\theta)(\cos\theta,\sin\theta)\,d\theta.
$$

For $p(\theta)=a_0+\sum_{k\geq1}(a_k\cos k\theta+b_k\sin k\theta)$,
that integral gives $-\pi R(a_1,b_1)$. The signed front-minus-rear
probe difference is $p(\pi)-p(0)=-2\sum_{k\ {\rm odd}}a_k$. It is
independent of $b_1$, the transverse mode controlling pressure lift.
On the polygon, the evaluator integrates actual edge normals. The
angular diagnostic fits the constant and first cosine and sine modes
with boundary quadrature weights and retains the RMS higher-mode
residual. The NPZ trace includes the entire circumferential P1 pressure
sample, and each manifest row includes global and cylinder-boundary
FE pressure error, the signed pressure difference, split forces,
boundary error, weak divergence and flux.

## Reference continuations and factor control

All 26 continuations passed over a common 0.16 s interval. The table
shows locked lift RMS as a percentage of the published lift scale and
cold request seconds. At nonzero starts the previous native velocity
frame is exactly 5 ms earlier. The natural and fully nonlinear controls
retain the archived pressure. The split and zero-outlet mixed controls
use its consistent mass restriction into the pressure-constrained P1
space. These runs diagnose local error under accurate initialization.

| Seed time (s) | Split lagged | Split refactor every step | Coupled zero outlet | Coupled natural | Nonlinear BDF2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0010% / 2.24 s | 0.0010% / 2.95 s | <0.0001% / 2.86 s | <0.0001% / 2.86 s | <0.0001% / 10.36 s |
| 3 | 0.0074% / 1.95 s | 0.0074% / 2.94 s | 0.0071% / 2.71 s | 0.0071% / 2.72 s | — |
| 4 | 0.0716% / 2.02 s | 0.0716% / 2.93 s | 0.0542% / 2.89 s | 0.0542% / 2.93 s | — |
| 5 | 0.6438% / 2.35 s | 0.6437% / 3.00 s | 0.4779% / 3.59 s | 0.4779% / 3.53 s | — |
| 5.5 | 0.4915% / 2.28 s | 0.4915% / 2.95 s | 0.4340% / 3.62 s | 0.4340% / 3.57 s | — |
| 6 | 0.3346% / 2.24 s | 0.3346% / 3.12 s | 0.3417% / 3.79 s | 0.3417% / 3.47 s | <0.0001% / 24.53 s |

The lagged and every-step factor controls differed by at most
`5.09e-7` in sampled lift coefficient. Both solve the operator rebuilt
from the current step. This rules out factor reuse as a material
source in the tested windows. The short continuations also rule out
an immediate local lift error of the scale measured from rest. Coupling
reduced the worst local lift error from 0.644% to 0.478%, clearing the
predeclared advance gate, although it slightly worsened the 6 s restart.
The two pressure conventions gave essentially the same local scores.
Their local agreement alone cannot bound the effect of the outlet
condition over a whole trajectory.

## Dense phase and amplitude diagnostic

The table lists RMS errors on the common 4.00–6.16 s physical grid.
The last three columns compare a constant time-offset fit with its
unshifted score on the restricted common support 4.06–6.10 s. The fit
uses linear interpolation for $C_L(t+\delta)$. A negative value means
the candidate leads. Neither the fit nor its residual enters the
locked acceptance score.

| From-rest method | Total RMS | Pressure-only RMS | Viscous-only RMS | Fitted offset | Fit support unshifted | Fit support shifted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split 5 ms | 13.40% | 12.14% | 1.46% | −12.38 ms | 13.27% | 9.30% |
| Split 2.5 ms | 8.73% | 7.90% | 0.97% | −11.09 ms | 8.55% | 3.26% |
| Natural coupled 5 ms | 13.82% | 12.52% | 1.53% | −16.93 ms | 13.58% | 5.54% |

Pressure and viscous histories exhibit similar offsets. Their separate
fits and residuals are in the manifests. The 2.5 ms arm, for example,
has pressure and viscous fitted offsets of −11.05 and −11.35 ms and
remaining RMS errors of 2.98% and 0.33%. The component RMS percentages
use the same published total-lift scale and combine through their signed per-frame deviations.

The first reliable reference crossing is approximately 4.15575 s,
using excursions of at least 1.5% of the lift scale on both sides
within 40 ms. Its estimated lead is 1.47, 4.26 and 5.88 ms for split
5 ms, split 2.5 ms and natural coupled 5 ms. Some early crossing
offsets reverse sign. All three then lead by increasing amounts over
the sampled later crossings. At reference time 6.10149 s, the candidate
crossings are 6.08241, 6.08602 and 6.07739 s. These correspond to leads
of 19.08, 15.46 and 24.09 ms. Each crossing is bracketed by samples
spaced 5 ms apart. For the 2.5 ms trajectory the two brackets give a
lead between 10 and 20 ms before interpolation. The raw phase records
include all eleven crossing pairs and their brackets.

Amplitude also differs. The reference local positive peak of 0.43706
at 5.750 s pairs with 0.49701 at 5.735 s, 0.45726 at 5.740 s and
0.46961 at 5.730 s, respectively. Four consecutive pressure-only errors
first exceed 5% of the lift scale at 4.400, 4.875 and 4.700 s. The
offset fit leaves a residual because amplitude, time-dependent phase
and waveform all matter. The two historical timesteps establish
neither asymptotic temporal order nor an error floor.

## Locked from-rest results and cost

Field entries are locked FE-relative errors. Observable entries are
history RMS divided by the declared scales. This wake table follows
integration all the way from rest. All three startup windows passed.
Every arm passed the projected-output boundary $10^{-12}$, flux
0.00205 and weak-divergence 0.02 limits. The field and observable
thresholds are 5% each.

| Method | Solved steps | Cold request (s) | Velocity | Pressure | Drag | Lift | Signed pressure difference | Wake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Split 5 ms | 1,232 | 41.76 | 6.56% | 6.21% | 0.30% | 18.77% | 3.42% | Fail |
| Split 2.5 ms | 2,464 | 68.25 | 4.86% | 3.66% | 0.09% | 14.68% | 2.43% | Fail |
| Natural coupled 5 ms | 1,232 | 81.96 | 7.11% | 5.57% | 0.17% | 23.20% | 3.95% | Fail |

| Method | Setup (s) | Advance (s) | Current assembly (s) | Factor setup (s) | Pressure/velocity correction (s) | Output projection (s) | Write (s) | Peak process RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split 5 ms | 0.91 | 37.16 | 7.23 | 3.13 | 7.12 | 3.30 | 0.14 | 664 |
| Split 2.5 ms | 0.93 | 63.64 | 14.02 | 3.11 | 13.62 | 3.26 | 0.14 | 664 |
| Natural coupled 5 ms | 0.99 | 77.42 | 27.77 | 7.79 | Integrated | 3.15 | 0.14 | 590 |

Assembly, factor and correction columns are inside advance, and
per-step residual checks are charged to advance. Dense force and
pressure profiles added 0.15–0.16 s per request. Independent archive
loading, reference scoring and offline weak-reaction calculations are
outside request time. All three timings include the six seconds of
physical history, output projection, profiles and serialization.
Each is one observation. Peak RSS is the process high-water mark.
The two split runs shared the diagnostics process and its reference
data. The natural candidate used a separate process.

The natural candidate reduced maximum weak divergence of the
**evolved internal state** to `1.06e-11` from 0.02346 and 0.02559.
Its checked mixed residual reached at most `8.26e-10`. At 6.16 s
its unscaled free-outlet weak momentum residual was `1.01e-12`,
with a nonzero outlet pressure trace. The split 5 ms residual there
was `2.30e-6`, with zero outlet pressure. A pointwise conormal may
remain nonzero on the finite mesh even when the weak residual is
small. The coupled correction fixes the discrete defects it targets.
It does not improve autonomous lift. The constrained coupled
from-rest attribution arm and the paired full nonlinear timing did
not run because the candidate failed. The archive and short Newton
controls remain the independent comparator, so no acceleration ratio
is claimed. The 8 s and refinement qualifications were outside this
bounded run.

## Remaining identified mechanism

A same-state control substitutes only the extrapolated advecting
velocity $2u^n-u^{n-1}$ for the archived implicit $u^{n+1}$ in
the natural momentum form. The trial velocity, pressure, history,
operators and boundary values remain fixed. The free-row Euclidean
residual is unscaled, and is comparable across these rows on the
fixed mesh.

| Physical time (s) | Implicit convection residual | Extrapolated convection residual |
| --- | ---: | ---: |
| 0.02 | 9.08e-15 | 8.90e-9 |
| 3.00 | 7.14e-16 | 1.81e-6 |
| 4.00 | 1.84e-12 | 2.48e-5 |
| 4.70 | 6.80e-16 | 1.36e-4 |
| 5.50 | 6.05e-16 | 2.59e-4 |
| 6.16 | 5.37e-16 | 1.11e-4 |

This isolates a growing consistency defect as the wake develops,
already visible before the sustained late lift lead. It is the next
mechanism to test in the corrected natural formulation. The experiment
does not attribute a numerical fraction of the accumulated phase lead
to extrapolation. The bounded next experiment is one residual-checked
Picard corrector using the first Oseen solution as the advecting
velocity, with the outlet, timestep, trace and scoring fixed. Test
at the 5, 5.5 and 6 s archived restarts and measure the nonlinear
residual, pressure lift and added cost. No additional trajectory or
graph training was launched after the failed autonomous gate.

## Reproduction and artifacts

Run from the isolated research checkout on the implementation branch.
The artifacts are under `outputs/flow_pressure_lift.PnPpJD`. Raw
manifests retain the precise times, input and field hashes, independent
surface and weak residuals, every attempted run, and setup and solve
decomposition. Plots are `pressure_lift_history.png`,
`cylinder_pressure.png`, `transverse_mode_history.png`,
`phase_offsets.png` and `amplitude_errors.png` under `autonomous/`.
The dense native reference trace is `autonomous/reference_wake_trace.npz`.

The starting revision is `d42e0dc4b2a938ecd2278c902ff19f1089bb85c4`.
Python 3.12.13, DOLFINx 0.10.0, PETSc 3.25.6 and NumPy 2.5.4 ran on an
AMD Ryzen 5 5600H with one MPI rank, one requested OpenMP, OpenBLAS and
MKL thread, and float64. The [checksummed protocol](../../configs/experiments/flow_pressure_lift_v1.json)
has SHA-256 `50d7df88ffa41e2a0472c0acdaa570a1db73cf22668790b72e82362580ca3e9a`.
The reference SHA-256 is `88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071`.

| Local manifest | Clean measured revision | SHA-256 |
| --- | --- | --- |
| `diagnostics/manifest.json` | `62e58dc2f92d8ec8483bcb383b550f936c318da9` | `7347e9e2286b7fd6a7ad0be194d4565752ed05975bb6871dd9e4020cfeea9e39` |
| `autonomous/manifest.json` | `c58a7ef52f35d625536171a7c130be9d2f9d1455` | `3f1fbd250143ca154690a94c1a6c3d9b5da662fd03b106b8a54341c337205511` |
| `convection/manifest.json` | `365ecb5ea0285ed40e5fcfb2bfb5d3bff86bf429` | `f31ea3239acb7e2fed83d8fa01dc9084d6ea0a7bb18926f1f458091a92c3521c` |

The packaged convection-only replay reproduced all nine rows exactly.
To replay on the equivalent current implementation, run the following
with a clean worktree and a fresh destination. The revisions above pin
the original evidence separately.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-pressure-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/flow_pressure_lift.XXXXXX)"
cfg=configs/experiments/flow_pressure_lift_v1.json
archive=../../outputs/cylinder_full_qualification_20261112/level8_dt0.005/trajectory.npz
previous=outputs/flow_fine_oseen_timestep.dQt5p8/screen/manifest.json

(cd configs/experiments && sha256sum -c flow_pressure_lift_v1.sha256)
timeout 480s "$py" scripts/run_flow_pressure_lift.py --config "$cfg" \
  --archive "$archive" --previous "$previous" --output "$run/diagnostics"
timeout 420s "$py" scripts/run_flow_pressure_lift.py --config "$cfg" \
  --archive "$archive" --previous "$previous" --output "$run/autonomous" \
  --diagnostics-dir "$run/diagnostics"
timeout 45s "$py" scripts/run_flow_pressure_lift.py --config "$cfg" \
  --archive "$archive" --previous "$previous" --output "$run/convection" \
  --convection-only

"$py" -m pytest -q tests/test_prepared_cylinder_flow.py tests/test_flow_model_screen.py \
  tests/test_flow_failure_audit.py tests/test_flow_pressure_lift_modes.py \
  tests/test_flow_outlet_consistency.py tests/test_flow_wake_phase.py \
  tests/test_flow_pressure_correction.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

## Verification

- Both trajectory stages and the convection-only replay exited 0.
  Exit 0 records execution. The accuracy gate in the autonomous
  manifest is false.
- Focused flow, pressure, outlet, phase and mixed solver tests exited
  0 with 33 passed.
- Full CPU/FEniCSx tests exited 0 with 698 passed and 10 skipped.
  Nine skips require a real GPU run. One tests absent FEniCSx on a
  worker where FEniCSx is installed.
- Scalar mesh convergence exited 0. Finest relative L² and H¹
  seminorm errors were 0.002701 and 0.049056. The two refinement
  rates were approximately 1.97 and 1.99 in L² and 0.99 and 1.00 in H¹.
