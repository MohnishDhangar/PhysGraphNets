# Fine Oseen timestep refinement from rest

This is the fixed-mesh test proposed in the [graded-mesh report](22_flow_graded_coarse_results.md).
It compares the originally measured 5 ms run and a new 2.5 ms run on
the archived level-8 DFG cylinder mesh. Both start from rest at time zero,
advance their own state through 6.16 s, use scalar Oseen with a 0.08 s
factor refresh cadence, and apply the same consistent-mass velocity
projection to each requested output. The projection preserves prescribed
velocity and leaves the pressure and internal state untouched.

Both trajectories retain the eight startup frames at 0.02–0.16 s and eight
wake frames at 6.02–6.16 s. The archived independent monolithic BDF2
reference uses 5 ms on the same native P2/P1 mesh. Its digest, the locked
screen config, and the 5 ms manifest, fields and wake snapshot are verified
before comparison. All original 5 ms window scores reproduce exactly.
The 5 ms and 2.5 ms wake snapshots at 6.00 s are projected and scored
separately as a drift diagnostic. No snapshot is supplied to the 2.5 ms
from-rest solve. A separate wake restart validates its native history.

Field errors use the consistent FE mass relative space-time RMS.
Drag, lift and signed pressure differences use the fixed published scales
from the common screen. Pressure comparison retains each scheme's
native convention. Oseen imposes a zero outlet pressure trace. The
archived monolithic reference uses a natural zero Laplacian conormal
outlet. These are the same choices in both timestep comparisons. All
errors are at the specified physical times.

The recorded wall time includes cold solver setup, the full integration,
output checks, the native history capture in memory and the sixteen
projected fields written to disk. Optional history serialization, archived
reference reads and reference scoring are tracked separately. Wall-time
ratios are descriptive because the two runs were single trajectories
measured in separate invocations. This bounded test does not measure p95.

## Results

| Timestep | Window | Velocity FE | Pressure FE | Drag RMS | Lift RMS | Signed Δp RMS | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 5 ms | Startup | 0.05% | 0.01% | 0.00% | 0.00% | 0.28% | Pass |
| 5 ms | Wake | 6.56% | 6.21% | 0.30% | 18.77% | 3.42% | Fail |
| 2.5 ms | Startup | 0.03% | 0.01% | 0.00% | 0.00% | 0.14% | Pass |
| 2.5 ms | Wake | 4.86% | 3.66% | 0.09% | 14.68% | 2.43% | Fail |

| Timestep | Integrated steps | From-rest wall | Velocity FE error at 6.00 s | Pressure FE error at 6.00 s |
| --- | ---: | ---: | ---: | ---: |
| 5ms | 1232 | 39.32 s | 7.16% | 7.77% |
| 2.5ms | 2464 | 61.32 s | 4.83% | 3.94% |

The 2.5 ms run took 1.56× as long as the measured 5 ms run. The complete timestep experiment took 66.74 s, including the offline setup and separate restart check. The restart reproduced all eight wake velocity and pressure arrays bitwise in 2.91 s.

The same mesh has 4,148 triangles, 17,256 velocity DOFs, and 2,240 pressure DOFs. Peak process RSS was 524 MB.

## Interpretation

The timestep reduction moves both wake field norms inside the 5% limit.
Drag and signed pressure difference already pass. Lift remains the only
failed wake quantity at 14.68%, almost three times the 5% limit. Flux,
weak divergence and exact prescribed velocity pass in both windows.
The 2.5 ms wake maxima are (1.39\times10^{-16}) for net flux,
(5.47\times10^{-15}) for weak divergence and zero for boundary error.

The offline lift decomposition uses the same P2 velocity and P1 pressure
traction functionals and the same published lift scale. Each component
is scored at the locked wake timestamps. The total is computed by
adding the signed pressure and viscous errors at each time before taking
the RMS.

| Timestep | Pressure lift error | Viscous lift error | Total lift error |
| --- | ---: | ---: | ---: |
| 5 ms | 17.00% | 1.94% | 18.77% |
| 2.5 ms | 13.26% | 1.55% | 14.68% |

Pressure traction dominates the remaining lift error even though the
global pressure norm and front-to-rear pressure difference pass. The
experiment does not separate local pressure approximation, wake-history
drift and splitting-formulation differences. A two-level comparison
against a fixed 5 ms monolithic reference does not establish temporal
convergence order. The 2.5 ms trajectory is still ineligible as an
accuracy-qualified autonomous baseline, so there is no matched-accuracy
speedup or reason to train another closure on this result.

Integration accounts for 60.13 s of the 61.32 s candidate run. The 16
output projections account for 0.116 s. The next diagnostic can
sample pressure and viscous lift through the wake onset on the same
fixed mesh and compare those traces with the independent archive. That
would establish when the remaining pressure lift discrepancy appears
before changing the coarse mesh or increasing model capacity.

## Provenance and replay

The measured implementation was `222e8a19b2a0654c3a01e9c7003ebd55114bf2f8`.
The source fingerprint was
`dbe58bd3d89ba1c1c99bb290d387efc30c337bf429f6092c6708311fab036636`.
The protocol SHA-256 was
`6f3011d07e126d184adf0398c8280e5f68defa40c0e0a62897b768fabc3b802c`.
The 5 ms baseline is from `d6f7da23dec5a6babd0fad69105453e11a886979`.
The fine reference SHA-256 is
`88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071`.
The [experiment config](../../configs/experiments/flow_fine_oseen_timestep_v1.json)
also pins the baseline manifest, field archive and wake snapshot.

The host was a Ryzen 5 5600H with one requested BLAS and OpenMP thread,
one rank, real float64, Python 3.12.13, DOLFINx 0.10.0 and PETSc 3.25.6.
The main manifest is `outputs/flow_fine_oseen_timestep.dQt5p8/screen/manifest.json`,
SHA-256 `5250e8f87acdaf988a202c50871ab1e3312e3c06006aa43b2c721f8a7cd11548`.
The offline `lift_diagnostic.json` in that run has SHA-256
`d4955e3951de106dd1a6c26f1522095575af19154241d274034cf45e14465928`.
Its script is saved alongside it in ignored outputs with its digest
recorded in the lift diagnostic manifest. Generated fields remain local.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-fine-timestep-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/flow_fine_oseen_timestep.XXXXXX)"
timeout 180s "$py" scripts/run_flow_fine_oseen_timestep.py \
  --config configs/experiments/flow_fine_oseen_timestep_v1.json \
  --archive-root ../../outputs/cylinder_full_qualification_20261112 \
  --baseline-dir outputs/flow_graded_coarse.j5QkaW/screen \
  --output "$run/screen"
"$py" outputs/flow_fine_oseen_timestep.dQt5p8/lift_diagnostic.py "$run"
"$py" -m pytest -q tests/test_flow_graded_coarse.py tests/test_flow_model_screen.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

## Verification

- The main screen and the offline lift diagnostic exited 0. The main
  screen records the failed lift gate.
- Focused mesh, flow-screen and failure-audit tests exited 0 with 16 passed.
- The full CPU/FEniCSx suite exited 0 with 689 passed and 10 skipped.
  Nine skips require GPU hardware and one exercises absent FEniCSx.
- Scalar mesh convergence at sizes 8, 16 and 32 exited 0. The finest
  relative L² and H¹ errors were 0.002701 and 0.049056.
- Both the new protocol and locked screen checksums verified.
