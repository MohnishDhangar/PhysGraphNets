# M4-1A. Original level-16 order replication

N1 is the fastest qualified classical arm for the original level-16 request.
Both arms passed independent startup and wake scoring in both orders. The
median speedup is **1.618×**, with a range of **1.604–1.632×**. The range
divided by the median is **1.72%**, below the 15% investigation threshold.

| Order | N1, s | Nstar, s | Speedup | Physical gates |
| --- | ---: | ---: | ---: | --- |
| Original N1 → Nstar | 374.104 | 600.147 | 1.604× | Both passed |
| Reverse Nstar → N1 | 381.363 | 622.417 | 1.632× | Both passed |

The median N1 request took 6.30 minutes. It cleared the ≤60-minute,
<44-minute and <41.43-minute thresholds, and ran below the 15–30-minute
target interval. These times cover 1,232 steps at 5 ms through 6.16 s.
The scalar Oseen comparator covers the separate 3,200-step, 8-second
request. The level-16 speedup is below the 2× promotion threshold.

## Independent accuracy

The reverse-order workers began at rest with no physical pressure
available. They integrated their own histories. Each emitted 441
diagnostic frames and 16 locked native P2/P1 field pairs. The independent
scores match the original pair's per-window numerical values.

Errors are percentages. Each field and observable gate is 5%.

| Arm | Window | Velocity | Pressure | Drag | Lift | Signed pressure difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| N1 | Startup | 0.00002355 | 0.0000007343 | 0.0000003475 | 0.00000007523 | 0.000004624 |
| N1 | Wake | 0.009511 | 0.010016 | 0.0002221 | 0.020194 | 0.006219 |
| Nstar | Startup | 6.995e-11 | 2.486e-12 | 2.490e-12 | 5.639e-13 | 3.760e-11 |
| Nstar | Wake | 3.366e-9 | 2.689e-9 | 8.954e-11 | 9.234e-9 | 2.717e-9 |

The essential trace error was zero. Maximum absolute net flux was
1.67e-16 for N1 and 1.39e-16 for Nstar. Maximum output weak divergence
was 8.38e-15 and 8.32e-15. Each arm matched all 11 sampled reference
lift crossings. N1's crossing RMS offset was 9.09 μs on the original
5 ms grid. The score artifacts retain the raw crossing brackets, signed
amplitude errors, pressure-only and viscous lift, and signed pressure
difference at the original timestamps.

[N1 scores](../../outputs/m4-b-live/score_02_N1/offline_scores.json) ·
[Nstar scores](../../outputs/m4-b-live/score_01_Nstar/offline_scores.json) ·
[N1 lift](../../outputs/m4-b-live/score_02_N1/plots/lift_history.png) ·
[N1 pressure lift](../../outputs/m4-b-live/score_02_N1/plots/pressure_lift_history.png) ·
[N1 amplitude](../../outputs/m4-b-live/score_02_N1/plots/amplitude_errors.png)

## Complete work and resources

| Reverse-order measurement | N1 | Nstar |
| --- | ---: | ---: |
| Setup, s | 4.752 | 4.784 |
| Advance, s | 356.257 | 600.124 |
| Assembly, s | 84.448 | 164.541 |
| Factor setup, s | 38.850 | 37.740 |
| KSP solve, s | 215.656 | 372.434 |
| True linear residual checks, s | 1.835 | 3.800 |
| Nonlinear residual work, s | 13.913 | 19.779 |
| Output fields, projection and diagnostics, s | 18.898 | 16.208 |
| Spool writes plus final serialization, s | 1.450 | 1.296 |
| Newton corrections | 1,232 | 2,464 |
| Krylov iterations | 8,437 | 14,632 |
| Factor refreshes | 78 | 78 |
| Rejected linear solves or line-search trials | 0 | 0 |
| Sampled worker peak RSS, MiB | 850.16 | 856.07 |
| Offline scorer including process overhead and plots, s | 18.611 | 21.038 |

The first live admission refused the pair at a post-reserve worker
ceiling of 880 MiB. A later admission passed at 1,467 MiB and
rechecked headroom before each arm. The new written allocation totaled
2,281 s, with 1,201 s and 720 s evolution caps and 180 s per offline
scoring arm. Both evolution and scoring workers exited 0. Their process
charges totaled **1,047.650 s**. The disk envelope was 655,891,718
bytes under the 2 GiB output allocation. Each native scoring spool was
238,277,592 bytes. No retries ran.

Both new solver processes used Python 3.12.13, DOLFINx 0.10.0, PETSc
3.25.6 and float64 on the Ryzen 5 5600H in the original single-rank,
single-thread numerical environment. The new source revision is
`d8a93d4f1b07df8d25290738f5d6e6d44f31c2ef`, with source SHA-256
`dd7c0d734018db62026574bdc3289c25e5df6089feebf523fab7a984f892b5ba`.
The manifest SHA-256 is
`7f1a833a9f8f6b1485a70869928fa46aad30373856b4e0e77eebf051783952b3`.
The source, environment, schedule and allocation bindings are in the
raw ledger. A further pair requires a new order and allocation.

[Raw M4-B ledger](../../outputs/m4-b-live/manifest.json) ·
[First memory refusal](../../outputs/m4-b/manifest.json) ·
[Frozen written allocation](../../outputs/m4-b-allocation.json)
