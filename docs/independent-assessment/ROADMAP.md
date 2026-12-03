# Reconciled development roadmap

This roadmap supersedes the breadth and ordering of the historical Stage 3B/3C assignments for planning purposes. It does not claim those investigations have run. All PIGNN engineering/training/inference and OpenFOAM/SU2 development remain frozen.

## Dependency graph

```mermaid
flowchart TD
 A[Verify source, recover raw evidence, seal run contracts] --> B[Kaggle environment and interrupted-restart acceptance]
 B --> C[NGSolve continuation 524 to 1600]
 B --> D[L32 full wake and controlled refinement]
 B --> E[NACA control then developed 8 degree flow]
 D --> F[One informative remesh, then conditional second]
 D --> G[Reference and teacher uncertainty decision]
 C --> G
 E --> G
 F --> G
 B --> H[Target-machine complete CPU throughput]
 A --> I[CPU block solver and projection feasibility]
 I --> J[GPU algebra on supported measured hardware]
 J --> K[Conditional full timestep and autonomous comparison]
 G --> L[Scoped numerical foundation review]
 H --> L
 K --> L
 J --> M[Documented GPU nonadoption if not worthwhile]
 M --> L
 L --> N[Separate user decision on any future PIGNN work]
```

Independent boxes may be scheduled separately, but this is not authorization to run them concurrently on an unmeasured resource allocation.

## Priorities, stopping rules and deliverables

| Priority | Work | Why now | Closure evidence / next decision |
|---|---|---|---|
| P0 | Recover listed omitted fields; preserve existing archives and source prerequisites | Avoid unnecessary reruns and unsupported full-field claims | Reachable hash-addressed inventory; explicit missing ranges |
| P0 | Pin force/output definitions and full checkpoint contract | Prevent incompatible labels or resumptions | Estimator IDs, exact PDE/BC/time/mesh/source/precision identity; interruption and mismatch tests |
| P0 | Make portable bounded runner and target environment pass | Existing plans contain hardcoded limits and local paths | Fresh-session environment receipt and restart acceptance; otherwise BLOCKED |
| P1 | NGSolve 524→1600, one-thread UMFPACK control | Directly closes an independent developed-wake gap | Chronological autonomous chain and dense force/field evidence; scope of early sparse coverage disclosed |
| P1 | L32 autonomous N1/Nstar and h/dt study | Highest remaining original-benchmark numerical uncertainty | Same-time fields/forces, complete wake, qualified refinement estimate or explicitly unresolved gate |
| P1 | 0° NACA control then 8° post-ramp development | Tests teacher reliability on genuinely new geometry | Symmetry, loads, convergence, stationarity/cycle evidence; data-driven horizon |
| P2 | CPU projection/block-preconditioner study | Can lower memory/cost and makes GPU investigation interpretable | Correctness versus direct control; total setup+application time across varied operators |
| P2 | Most informative remesh through wake | Tests mesh-layout robustness | Original BVP/polygon preserved; autonomous error and cost; decide need for R2 |
| P2 | Target-machine 1×1, 1×2, 2×1 CPU comparison | Laptop rankings need not transfer to Kaggle | Complete matched output, scoring-inclusive throughput, aggregate resources and failures |
| P3 | Capped GPU feasibility and promotion | Potential numerical gain; current implementation loses | Qualified complete benefit or evidence-based nonadoption |
| Deferred | MPI application port, new FE spaces, full matrix-free redesign, new airfoil families | Larger change and qualification cost | Reopen only for an identified bottleneck or new scientific scope |

CPU implementation-control agreement, continuum error, physical-model adequacy and performance are four different gates. A failure in one cannot be “passed” by success in another.

## Keep, revise, stop

**Keep:** N1 as fixed economical candidate; Nstar as discrete convergence control; independent full-Newton NGSolve; staged native/output processes when memory demands it; matched physical output and raw pressure datum; immutable original DFG benchmark; restartable diagnostic runs; no learning or FVM work.

**Revise:** start NGSolve from 524 rather than 516; use L32 step-88 histories only with verified predecessor evidence; stop calling all force estimators weak reactions; use a data-driven NACA horizon; test CPU Schur/projection before buying GPU time; segment Kaggle output; treat four cores as a latency candidate and independent serial workers as an efficiency candidate rather than one universal optimum.

**Stop repeating:** two-step L32 admission on unchanged hardware/software, original short thread sweeps, scalar GPU controls after a verified compatible installation, and entire reference trajectories merely because large fields were omitted from the transfer ZIP. A changed machine/build still needs a small installation/restart check; it does not justify claiming new physics from a repeated smoke test.

## Freeze boundaries and future compatibility

1. **Physical contract:** geometry, parameters, inlet/initial data, outlet, pressure datum and physical dimensionality. Changes require new case IDs and new qualification.
2. **Discrete contract:** FE spaces, mesh geometry/order, integrator, dt/history, nonlinear acceptance and evolved/output projection. Changes can alter the learned target and require migration analysis.
3. **Observable contract:** force estimator, signs, moment origin, normalization, Cp datum, sampling and scoring. Preserve older values with their original IDs.
4. **Execution contract:** solver/preconditioner, precision, thread/MPI configuration, checkpoint format and environment. Optimizations may remain compatible only after parity and residual checks; label equivalence is a result, not an assumption.

Before later training, publish a model applicability envelope: geometry family, Reynolds/ramp range, time horizon, discretization/output target, pressure and force definitions, uncertainty estimates, and out-of-scope regimes. Do not require solving every possible CFD problem, but do require resolving material uncertainty inside that envelope. Numerical closure never automatically lifts the user's PIGNN freeze.

## Decision review

At each milestone produce PASS, FAIL, BLOCKED or DEFERRED with its exact scope, evidence hashes, rejected attempts and cheapest next experiment. “GPU nonadoption on the tested stack” is a legitimate scoped closure. “NACA pipeline runs” is not a geometry-qualification closure. “Same discrete reference matched” is not a continuum-accuracy closure.

Review scientific uncertainty before expanding the compute matrix. Review CPU/GPU economics before expanding optimization. Review dataset/target compatibility before any future learning authorization.
