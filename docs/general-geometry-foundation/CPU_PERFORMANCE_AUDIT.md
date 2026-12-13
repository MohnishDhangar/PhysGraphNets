# CPU performance audit

**First test a persistent, same-pattern preconditioner matrix at the existing refresh points.** Preserve the exact operator and the numerical refactorization schedule. The bounded experiment below identifies a removable symbolic analysis. Its impact on a qualified production workload is unknown. No campaign solver code was edited.

[Historical ledger](../numerical-foundation-phase-a-b/resource_measurements.csv) · [step distributions](evidence/storage.json) · [isolated benchmark](../../src/physgraph/general/cpu.py) · [measurements](evidence/cpu.json)

## Where time went

These are the final 6,400-step rows from the local A/B campaign. Seconds refer to accepted blocks and their associated counters. Interrupted work, cold initialization and external scheduling are separate.

| Job | Blocks | Assembly | PC setup | Solve | Checkpoint | Diagnostics | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| F32-H1 | 3,365.06 | 749.59 | 1,602.81 | 781.55 | 57.36 | 2.25 | 171.51 |
| R32-H1 | 3,522.98 | 773.29 | 1,672.70 | 848.71 | 44.91 | 2.51 | 180.86 |

Setup consumed 47.63% and 47.48%. Each verified step log contained 1,601 refresh and 4,799 lagged steps. Median refresh / lagged step times were 1.217 / 0.269 s on F and 1.285 / 0.290 s on R. Median linear solves were actually cheaper when fresh, 82.9 / 126.7 ms and 91.8 / 139.6 ms. Each accepted step listed one linear trial. Those logs omit individual Krylov iteration counts. The unassigned 5.1% combines several operations including checks, residual work and orchestration. Measuring interpreter time separately requires additional instrumentation.

[PreparedWakeStep](../../src/physgraph/fem/nonlinear_wake.py) already holds a compiled form and a persistent Jacobian. It zeros and assembles values for the correction. The [coupled linear trial](../../src/physgraph/fem/coupled_oseen.py#L129) copies a fresh preconditioning matrix when requested or on a phase change. Right-preconditioned GMRES uses the current operator throughout. The [A/B protocol](../numerical-foundation-phase-a-b/NUMERICAL_FORMULATION.md) includes a startup change from BE to BDF2, scheduled refreshes and a refactor retry. N1 takes one damped correction. Delaying a Jacobian update would directly change that approximation.

## Controlled CPU experiment

One Linux Ryzen 5 5600H process, one MPI rank, single-thread settings, Python 3.12.13, DOLFINx 0.10.0, PETSc 3.25.6, MUMPS 5.8.2, FP64. Use the existing V32 geometry, 458 triangles, 2,346 mixed unknowns and 64,278 used matrix entries. A synthetic sine coefficient varies across eight assembly states. Homogeneous correction rows and the BDF2 scale are populated without advancing physical time. Set the exact vector to a cosine of its index with fixed entries zero. Compute $b_i=A_i x_*$ separately for each state. Enforce positive convergence reason and independently recomputed $\|A_ix-b_i\|\le1.1\times10^{-14}+2\times10^{-10}\|b_i\|$.

After warmup, run the five policies in seeded shuffled order for five repetitions. Measure each stage on a monotonic wall clock and difference the PETSc symbolic and numerical LU event counts. Matrix copying includes the value equality check. Times below are median sums in ms over eight systems, with setup ranges in brackets. The last column sums measured regions within each repetition before taking the median. It excludes validation, initialization and application-level work.

| PC matrix / refresh interval / ordering | Symbolic / numerical | Iterations | Setup ms [range] | Solve ms | Measured regions ms |
|---|---:|---:|---:|---:|---:|
| New / 4 / auto | 2 / 2 | 20 | 15.63 [15.33,16.30] | 12.19 | 52.58 |
| Same pattern / 4 / auto | 1 / 2 | 20 | 14.85 [14.68,15.14] | 12.21 | 51.68 |
| Same pattern / 4 / AMD | 1 / 2 | 20 | 14.49 [14.32,14.72] | 12.77 | 51.64 |
| Same pattern / 1 / auto | 1 / 8 | 8 | 53.09 [52.77,54.57] | 7.26 | 85.48 |
| Same pattern / 8 / auto | 1 / 1 | 25 | 8.48 [8.29,8.65] | 14.42 | 47.42 |

At interval four, iteration counts were 1, 3, 3, 3, 1, 3, 3, 3. At eight the last three required four each. Worst absolute recomputed residual was 2.22×10⁻⁹ and worst coefficient error 3.04×10⁻⁸ across all trials. Residual acceptance is scaled by the RHS and does not establish field accuracy. Automatic ordering reported INFOG(7)=2, explicit AMD reported 0. Neither this toy sequence nor these medians demonstrate an end-to-end speedup.

Five fresh assemblies matched both the default persistent and explicitly packed assembly values exactly. Median creation took 1.704 ms, default persistent assembly 2.883 ms, fresh assembly after allocation 2.851 ms, and packed persistent assembly 2.919 ms plus 0.021 ms packing. The synthetic update took 0.085 ms. PETSc reported zero additional matrix mallocs for the persistent matrix. Peak process RSS was 192,560 KiB including runtime. Packing must follow coefficient changes. Caching a stale state would corrupt the operator. See the [DOLFINx forms API](https://docs.fenicsproject.org/dolfinx/main/python/generated/dolfinx.fem.html).

[PETSc ordering reuse](https://petsc.org/release/manualpages/PC/PCFactorSetReuseOrdering/) concerns ordering. [Preconditioner reuse](https://petsc.org/release/manualpages/KSP/KSPSetReusePreconditioner/) can retain numerical factors across changed operators. The experiment used an explicit same-pattern value copy at refresh and measured events. Ordering controls and diagnostics follow the [PETSc MUMPS interface](https://petsc.org/release/manualpages/Mat/MATSOLVERMUMPS/) and [MUMPS user guide](https://mumps-solver.org/doc/userguide_5.9.2.pdf). Current manuals may describe later versions. Record the actual solver build and event counts for every future trial.

## Optimization decisions

| Candidate | Expected benefit | Complexity / maintenance | Numerical risk | Required evidence and recommendation |
|---|---|---|---|---|
| Preserve PC allocation and symbolic graph at unchanged refresh | One fewer symbolic LU here, modest setup reduction | Low / low | Equivalent operator intent, low roundoff risk | First isolated candidate. Prove equal matrices, stage changes, retries, restarts and matched field, load and timing scores |
| Reuse Jacobian sparsity and preallocation | Already present, no extra matrix mallocs observed | Low / low | Low | Keep. Check zero pattern and boundary rows after version changes |
| Separate invariant blocks or pack constant data | Potentially part of 22% assembly share. Little pack cost here | Medium / medium | Equivalent algebra only with correct lifting and updates | Profile by form, verify entrywise equality on changing coefficients and nonzero traces before further work |
| Ordering sweep with memory telemetry | Comparable measured totals for AMD and auto here | Medium / low | Pivoting, memory and floating-point changes | Retain auto until multiple qualified meshes show a robust benefit. Measure fill, memory and convergence |
| Longer lag or adaptive refresh | Reduces setup frequency, increases iterations here | Medium / medium | Changes convergence and reproducibility | Separate scientific arm. Record iteration tails, failures, true residuals, trajectory drift and exact controller recovery |
| Stale numerical factors as a direct inverse, skipped Jacobians or altered Newton tolerance | Unmeasured | High / high | Changes solved approximation | Reject as a transparent optimization. Requires a new numerical investigation |
| Reduce orchestration or checkpoint duplication | Bounded by measured regional costs, checkpoints 1.3–1.7% | Low–medium / medium | Lost recovery or diagnostics | Measure exclusive times first. Preserve integrity, chronological state and atomic publication |
| Schedule independent trajectories | Possible throughput increase, single-run latency unchanged | Low / low | Contention and resource failures | Later measure one versus two isolated CPU jobs with independent output roots and telemetry. Respect memory, reserve and CPU quota |
| Solver migration, distributed factorization or custom accelerator | No evidence here | High / high | Full qualification burden | Defer |

The A/B process peaks were 828,532 and 849,812 KiB. Treat those as observations at one size. Factorization memory can grow much faster than coefficient storage. On a laptop with about 7.1 GiB total RAM and limited free space, the default is one process and one thread per math library. Benchmark future scheduling on authorized CPU infrastructure only after a single-run memory measurement and reserve check.
