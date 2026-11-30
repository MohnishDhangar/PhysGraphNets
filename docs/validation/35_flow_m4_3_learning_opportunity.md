# M4-3. Learning opportunity decision

**HOLD Track A scientific training.** The qualified original level-16 N1
request provides a measured KSP share. Practical complete-request
savings on that workload remain unmeasured. A bounded Track A pilot needs
at least 10% projected complete-request savings after overhead. A
substantial acceleration program also needs a credible path to 2×.

## Level-16 arithmetic

In the original pair, N1 spent 211.529 of 374.104 s in KSP. Removing
all of that time with zero overhead would give a 2.301× ceiling.
Reaching 2× would require removing **88.43% of KSP time** before
graph overhead. Even total KSP removal leaves 24.477 s for every
graph, check, insertion and rejection over 1,232 corrections.
The reverse-order request spent 215.656 of 381.363 s in KSP and
requires 88.42% removal before overhead. Level-32 opportunity awaits
an admitted qualified workload.

## Current-system CPU engineering probe

Four level-3 N1 corrections were captured at 5 ms from rest through
0.020 s. The diagnostics used the configured right-preconditioned
GMRES, the same current matrices, right-hand sides, factor policy,
stopping thresholds, and accepted Newton path. The independent
oracle came from a separate sparse direct solve of each captured
system. Final true residuals and every solve reason are retained.

| Guess or reuse | Total Krylov iterations over four systems |
| --- | ---: |
| Existing zero guess | 10 |
| Previous accepted correction | 10 |
| Extrapolated corrections | 10 |
| Preconditioner application | 6 |
| PETSc same-factor reuse check | 10 |
| Independent offline oracle | 0 |

The actual untrained graph ran on the CPU. Mesh and adjacency setup
took 34.2 ms. Median feature extraction, inference and native
mapping totaled 8.88 ms per correction. The current residual guard
rejected all four guesses. The complete guarded graph trajectory
took 234 ms, including its setup, validation, rejection and fallback.
A zero-guess trajectory in the same diagnostic took 85.1 ms after
the initial control run. The probe is short, starts before wake
development, and shares the warm JIT cache. No level-16 latency,
GPU latency, deterministic initializer promotion, or 10% pass
follows from it.

## Alternate tracks

A separate engineering probe advanced coarse level-2 N1 from rest
and transferred P2 velocity and P1 pressure to level 4. It restored the
current-time trace, projected weak continuity, and compared pressure,
drag and lift against a separate fully nonlinear fine solve. Four
coarse steps with setup and transfer took 349 ms. The fine solve took
329 ms. The 13.01% velocity field error exceeded the 5% gate. Pressure
field error was 1.65%, scaled pressure-difference RMS error was 0.631%,
trace error was zero and output weak divergence was 3.16e-17. Track B
has a validated transfer operation and no measured workload headroom.
The next Track C decision needs trace and weak-continuity enforcement
on the accepted state that feeds the next time step.

The D0 engineering interface is eligible for the separately allocated
smoke. D1 scientific training and D2 substantial training remain on hold.
The decision records the missing production latency and independent
reference evidence. M6 transfer claims remain deferred.

[Current-system trials, graph latency and coarse-transfer scores](../../outputs/m4-verification/no_training/manifest.json)
