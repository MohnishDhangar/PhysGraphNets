# M4-1B. R1 independent reference startup calibration

The authorized R1 calibration completed **32 of 32 steps** from rest
at 5 ms through 0.160 s. The independent FEniCSx solve checked the
initial projection and every solved step. All nine discrete and
provenance checks passed. The archive covers the startup prefix
of the 1,232-step reference.

| Measurement | Observed |
| --- | ---: |
| Local BDF2 solve and native archive | 74.346 s |
| Independent FEniCSx comparison | 47.350 s |
| Complete measured request | 139.475 s |
| Worker process charge | 140.945 s |
| Sampled peak RSS | 533.6 MiB |
| Retained campaign output | 26.8 MiB |
| Maximum velocity coefficient difference | 6.96e-13 |
| Maximum pressure coefficient difference | 6.98e-13 |
| Maximum boundary load difference | 2.58e-14 |
| Maximum obstacle reaction difference | 3.01e-15 |

The worker exited 0 on its one authorized attempt. It stayed within
the 300 s cap and 256 MiB output allocation with the 512 MiB physical
reserve. The local and independent nonlinear solvers each took 64
Newton iterations. The run used Python 3.12.13, float64 and one
thread on the pinned local CPU stack at
`14077de957803f4fdb2d38a1d85420b4fefeaad9`.

[Authorized calibration ledger](../../outputs/m4-r1-calibration/manifest.json) ·
[Native and independent results](../../outputs/m4-r1-calibration/reference/native/manifest.json)

## Archive admission

The reader now takes the archived reaction from the solved native
frame. The first offline preflight exposed the previous field-access
error. The rerun verified the retained archive, its native layout
and the uneliminated reaction at 0.020 s. The surface-force
disagreement was 2.50e-15 and the reaction disagreement was
1.73e-18. The exit-2 preflight verdict records verified prefix
coverage and a blocked full-reference gate. The wake history
coverage gaps remain 3.0, 4.0 and 5.5 s.

[Verified prefix and full-reference gate](../../outputs/m4-r1-calibration-preflight-verified/manifest.json) ·
[Initial archive-reader failure](../../outputs/m4-r1-calibration-control/preflight.log)

## Full-reference planning

| Scenario for all 1,232 steps | Time |
| --- | ---: |
| Constant startup request time per step | 89.5 min |
| R1 startup costs weighted by original level-16 Newton work | 96.1 min |
| Original verified level-16 wall time scaled by step count | 115.3 min |

The work-weighted scenario uses 2,900 local and 2,962 independent
Newton iterations from the original archived 1,232-step prefix.
The R1 timings contain setup and startup costs. Developed-flow
factorization time, iteration counts and peak memory on R1 remain
unmeasured. The estimates therefore inform allocation planning.
The 32-step chunk format needs a 1.41 GiB uncompressed disk
envelope including the 15% margin. The full R1 reference requires
its own written allocation. R1 cold comparisons remain gated on
the complete independent archive.

[Machine-readable planning scenarios](../../outputs/m4-r1-calibration-control/planning_scenarios.json)

## Verification

At revision `851f94ec8f4f0b2e3b116fa3dae2171f84d387cb`, the focused flow, archive and M4
suite exited 0 with 59 passed. The full CPU suite and scalar
convergence are listed below.

| Command | Exit | Result |
| --- | ---: | --- |
| `python -m pytest -q tests/test_flow_m4.py tests/test_flow_archive.py tests/test_cylinder_flow.py` | 0 | 59 passed |
| `python -m pytest -q` | 0 | 757 passed, 10 skipped in 193.73s (0:03:13) |
| `python scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/m4-r1-calibration-control/convergence` | 0 | Relative L² errors 0.0422122, 0.0107514, 0.00270066 |

[Verification logs and exits](../../outputs/m4-r1-calibration-control/) ·
[Calibration evidence index](../../outputs/m4-r1-calibration-index.json)
