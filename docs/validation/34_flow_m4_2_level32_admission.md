# M4-2. Level-32 startup and cold admission

Both level-32 workload comparators remain **provisional**. The canonical
Taylor–Hood layout has 223,644 velocity and 28,285 pressure DOFs.
The independent archive and memory gates blocked both cold comparisons.

| Workload | Grid | Native output contract | Independent coverage |
| --- | --- | --- | --- |
| Protocol B | 5 ms, 1,232 steps, 6.16 s | Original locked startup and wake schedule | Complete reference unavailable |
| Protocol C | 2.5 ms, 3,200 steps, 8.00 s | Every solved native P2/P1 pair and the original-time diagnostics | Verified BDF2 prefix through step 2, 0.005 s |

The saved level-32 startup archives have 2.5 ms timesteps. Protocol B
needs a matching 5 ms reference. Protocol C needs the complete trajectory
and separate spatial and temporal reference histories through 8 s.
The native BDF2 field check, published FEATFLOW observables, and
refinement checks are independent scoring gates. The provisional scalar
Oseen trajectory took 41.43 minutes on the full output request.

## Startup resource decision

Each user allocation froze N1 → Nstar, 24 contiguous steps per arm,
180 s per arm, 512 MiB output, the 512 MiB physical-memory reserve,
and zero retries. The startup prelaunch floor was 1,400 MiB of worker
headroom after the reserve. The level-32 scalar trajectory's measured
peak was about 1,141 MiB. The floor allows for the coupled mixed
solver and finalization while the level-32 N1 peak is unknown.

The first startup decisions saw post-reserve headroom of 993 MiB for
B and 1,072 MiB for C. A further three-minute readmission check found
insufficient headroom again. At its final decisions, B had about
997 MiB of post-reserve headroom and C had about 1,003 MiB. Both
refusals occurred before a worker launched. Neither consumed an
attempt or any of its 360 s allocation. Both workloads have native
history coverage gaps at 3.0, 4.0 and 5.5 s.

| Cold resource item | B | C |
| --- | ---: | ---: |
| Workload-specific worker outputs for one pair, conservative GiB | 2.07 | 27.82 |
| Measured level-32 N1 and Nstar time | Unmeasured | Unmeasured |
| Peak level-32 N1 and Nstar RSS | Unmeasured | Unmeasured |
| ≥2× and absolute target verdicts | Unmeasured | Unmeasured |

[Initial B decision](../../outputs/m4-startup-M4-D1/manifest.json) ·
[Initial C decision](../../outputs/m4-startup-M4-D2/manifest.json) ·
[Readmission B](../../outputs/m4-startup-readmission/M4-D1/manifest.json) ·
[Readmission C](../../outputs/m4-startup-readmission/M4-D2/manifest.json) ·
[Memory observations](../../outputs/m4-startup-readmission/memory.jsonl)

## Independent reference costs

The reference path uses native streamed fully nonlinear BDF2 and
independent FEniCSx verification at every step. With 32-step chunks,
uncompressed native fields, reactions and restart state plus a 15%
disk margin require about 5.25 GiB for B and 13.64 GiB for C. The two
C refinement controls require a further 3.66 GiB for level 16 at
2.5 ms and 6.83 GiB for level 32 at 5 ms. These forecasts exclude
an additional free-space reserve and separately retained failures.

The independently checked level-32 pilot spent 39.34 s on its local
two-step solver and archive, and 19.73 s on the independent check.
Dividing the total by two and extrapolating gives order-of-magnitude
figures of 10.1 h for B and 26.3 h for C. These figures include pilot
setup per step and lack developed-flow measurements. A defensible
reference-generation cap needs phase-specific timing and memory
evidence. The independent reference runs need new written allocations.

The next evidence gate is a host with enough startup headroom, then
phase coverage from independently verified native histories. Any
full cold launch also requires a workload-specific wall and disk
envelope and a separate written cold allocation.
