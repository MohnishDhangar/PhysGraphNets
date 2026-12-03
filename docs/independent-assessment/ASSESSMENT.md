# PhysGraphNets: independent numerical-foundation assessment

Research dossier dated 3 December 2026. Assessment of the supplied Stage 2 and Stage 3A packages, their source revisions, retained numerical evidence, and primary numerical/software sources. This is a research assessment and execution specification, not a claim that Stage 3B or 3C has run.

## Decision

**Proceed with a narrower, evidence-driven Stage 3B. Proceed with Stage 3C only as a capped numerical feasibility investigation. Keep all PIGNN engineering, training and inference experiments, and all OpenFOAM/SU2 development, frozen.**

The current monolithic P2/P1 BE/BDF2 foundation is credible enough to continue qualifying. The evidence does not justify replacing it. It also does not justify calling its reference continuum-converged or its airfoil pipeline scientifically qualified. The most valuable next work is long-horizon numerical uncertainty, recoverable execution, and a clear definition of the fields and forces being qualified.

Three changes to the previous strategy matter most:

1. **Move scientific qualification ahead of broad optimization.** Finish one independent DFG trajectory, resolve L32 temporal/spatial uncertainty, and obtain developed NACA evidence. CPU thread sweeps and tiny startup tests have already answered their screening questions.
2. **Make CPU block-preconditioner and projection research the bridge to GPU work.** A faster SpMV does not solve the mixed-system preconditioning problem. The failed iterative projection is a specific implementation result, not a rejection of the approach.
3. **Make numerical closure scoped.** The benchmark DFG problem is allowed to retain its specified do-nothing outlet. A general external-flow family needs its own domain/outlet uncertainty. A failed GPU business case can close Stage 3C; a successful GPU port is not a prerequisite for scientific validity.

The previous 30/30/25/15 effort allocation has no evidentiary basis. Allocate work by unresolved risk and decisive experiments instead. No paid compute is required or authorized by this assessment.

Companion documents: [reconciled roadmap](ROADMAP.md), [revised Stage 3B plan](STAGE3B_PLAN.md), [revised Stage 3C plan](STAGE3C_PLAN.md), and [audit/reproduction record](AUDIT.md).

## Evidence and limits of this assessment

The entire attached dossier was read, including the historical prompts and appendices. Its historical assignments were treated as source material, not instructions to restart frozen work. Its Stage 3A status was explicitly unreviewed; the assessment below supersedes that status using the actual archive.

Evidence labels used here:

| Label | Meaning |
|---|---|
| **V** | Independently checked here: bytes/hashes, source inspection, recomputed quantities, or a new explicitly bounded diagnostic |
| **A** | Recorded experimental result in a verified artifact; not a new simulation or complete independent field rescore here |
| **D** | Documentation or published research claim; not observed performance in PhysGraphNets |
| **T** | Mathematical reasoning or an inference, with its assumptions stated |
| **P** | Proposed experiment, threshold, or engineering work; not a completed result |

**V — provenance.** Stage 3A is 277,153,219 bytes, SHA-256 `5d7e63764bf4874fca839be160b62203b9cd56d483fbbb37587709033979b991`. All 1,100 entries in its SHA256SUMS verify. Stage 2 is 24,467,607 bytes, SHA-256 `eb167d7e58f15b633f9810cbb7d00ebd25fac70df97cc0825ea1b793e4e9d7e0`; all 268 listed digests verify. Hash verification establishes artifact identity, not scientific correctness.

The Stage 3A release tag resolves to `316252034f11812cc69bbef98fbe22e050cbd70e`, while the supplied incremental source bundle resolves to **`4ec8028fd3fad3883db24a9d2c2b954085a6dc57`**, with prerequisite `8a17f4ca39fbb5cff465823336e10b0f88310e76`. That bundle was verified and checked out separately. Stage 2's numerical source is `5c27c546a6252f04e3e4648b5244f0645023dbd1`, with exact NGSolve producer `ebb92db825fe3554f1beed4d9545e0ad9b2bfe23`. The public ZIP-storage commit `abfcc1956f65e061d7f345a959787eb3cb371ff6` is not the numerical execution revision. The Stage 3A transfer commit consolidates wrappers; runtime file fingerprints remain necessary for individual experiments that preceded it.

Sources: [Stage 3A release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage-3a-handoff), [Stage 2 package at its pinned commit](https://github.com/MohnishDhangar/PhysGraphNets/blob/abfcc1956f65e061d7f345a959787eb3cb371ff6/docs/PhysGraphNets_Stage2_Scientific_Handoff.zip).

**V — important completeness limitation.** Stage 3A's transfer register lists 146 locally retained large field files, totaling **8,480,196,880 bytes**. They are not all in the supplied ZIP. Full L16 score JSONs, receipts, detailed metadata and selected checkpoints exist, but the full raw sequences cannot all be rescored from this archive. Recover omitted files by their existing hashes before considering reruns. A local path plus a hash is not a durable remotely retrievable dataset.

**V — actual research environment.** CPU quota `200000/100000` means two effective CPUs despite three visible schedulable CPUs. RAM limit is 8 GiB. Initial free overlay was approximately 1.7 GiB, subsequently about 1.4 GiB after source/fixture extraction. No NVIDIA or DRM GPU device nodes were available. This is not a suitable long-run L32 or GPU execution environment. No expensive CFD advancement was launched. New work was limited to artifact/source inspection, a small projection diagnostic, matrix arithmetic, and rescoring retained NGSolve fields. No claim of actual Kaggle testing is made.

## Reconciled experimental state

All errors in this table are dimensionless ratios unless explicitly labeled percent.

| Area | Stage 2 position | Verified Stage 3A evidence and present interpretation |
|---|---|---|
| Independent NGSolve | Full-Newton chain through step 516, t=2.58 | **A/V:** source-matched chain through 524, t=2.62; the eight retained new states were independently rescored here. Full t=8 still open. |
| L16 CPU latency | Primarily short constrained-cloud screens | **A:** four qualified 96-step seeded pairs, median paired speedup about 1.50; one complete from-rest 1/4-core pair 486.53/389.26 s, about 1.25×. |
| Independent workers | L8 startup two-worker gain 1.28× in Work | **A:** complete local L8 diagnostic groups: 2×1 workers 57.63 qualified/hour before offline scoring; 50.89/hour including scoring. |
| GPU | Sparse multiplication evidence, no mixed solve | **A:** mixed hybrid CPU-ILUT/GPU-GMRES algebra passed, but 3.208/2.867 s versus CPU MUMPS 0.649/0.588 s. No timestep speedup. |
| L32 | Two steps at 5/2.5 ms; 5 ms third-step restart | **A:** N1/Nstar first 24 steps at both dt; N1 reaches 88. Direct output works with memory headroom. Both restart witnesses pass. No developed wake. |
| Iterative projection | Not qualified | **A:** one L32 replay passes, three rejected by normalized true-residual checks. Retain direct control; investigate scaling and preconditioner before abandoning. |
| NACA0012 | Two steps to t=0.04 | **A:** Nstar through step 48, t=0.96, both angles; restart overlap bitwise. Ramp ends at t=4, so this remains pre-ramp qualification. |
| Remesh, convergence, outlet | Open | Still open. Same-grid agreement cannot close these gates. |

**V — independent NGSolve rescore.** At t=2.585–2.620, eight saved full native fields give FE velocity error `1.6671120148e-11`, pressure `1.1377644756e-11`, normalized drag RMS `1.1988953752e-13`, lift `2.7938159116e-11`, and signed pressure-difference `1.4678890477e-12`. Maximum trace error is `5.36e-15`, absolute net flux `8.33e-17`, and weak divergence `4.50e-14`. The reference trajectory's SHA-256 was recomputed as `18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2`. This strongly supports the implementation agreement for those eight states, not the uncompleted wake.

**A — L16 full score coverage is better than the dossier's earlier state.** Stage 3A's scorer loops over every emitted positive step, in addition to the locked historical windows. Its one-core full score records velocity `4.88047e-5`, pressure `3.64800e-5`, lift `7.21406e-5`, drag `1.04942e-6`, and pressure difference `2.54095e-5`. These are small errors against the discrete reference. They are artifact-backed dense aggregate scores, not an independently reproduced raw trajectory here, and aggregate RMS does not establish a bound on every localized phase/peak error.

The four wake pairs are trials 1,3,4,5. Trial 2's two processes failed because a request directory was missing; inspected logs support classifying it as an engineering failure, not silently excluding a slow or inaccurate CFD run. Preserve this failure in reproducibility and operational reliability statistics. Successful-only timing describes conditional performance.

## Mathematical foundation: keep it, define its limits precisely

**T/V.** The frozen method is a reasonable reference family for this investigation: monolithic Taylor–Hood P2/P1, fully implicit nonlinear convection, BE startup and BDF2 thereafter, exact prescribed velocity trace, natural Laplacian conormal outlet, and explicitly represented two-state history. The N1 implementation extrapolates velocity, retains pressure, applies one damped Newton correction and checks linear solves, finite fields, trace and weak continuity. It is not an arbitrary graph approximation or a projection-splitting solver.

Nstar stops on a combined coefficient-residual tolerance `1e-12 + 1e-11*initial`. N1 accepts a single line-search-qualified correction without requiring that full Nstar tolerance. This is consistent with its intended approximation, but a small continuity error does not bound momentum error. Its teacher qualification therefore needs independent Nstar comparison and scale-aware momentum diagnostics, especially on a different geometry and timestep. Keep fixed N1 as the control; do not quietly turn it into adaptive Newton while calling it the same method.

The existing linear solver uses right-preconditioned GMRES and lagged MUMPS. Changing a preconditioner while accurately solving the original system can preserve the discrete target. Changing convection treatment, timestep formula, FE space, physical outlet, or accepting materially larger residual errors cannot be treated as a performance-only substitution.

**V — force naming needs correction before label freeze.** In the recovered source, `ScreenChecks.check` integrates boundary gradient/pressure conormal traction. `CylinderLift.row` uses that path. `CylinderLift.weak_reaction` separately evaluates the uneliminated volume residual using time histories. The former is what the inspected Stage 3A full-score path uses. The dossier's blanket description of all drag/lift values as weak reactions is therefore too broad. Airfoil loads use symmetric physical stress in `airfoil_loads`, another explicitly different estimator. Preserve all existing values and give each an estimator ID. On finite meshes, compare the estimators rather than renaming one to another. This is an observable-contract issue, not evidence that all recorded forces are wrong.

**D/T — benchmark outlet.** The FEATFLOW DFG 2D-3 specification explicitly uses the same do-nothing Laplacian outlet, zero initial velocity and a fixed eight-second interval. Its published implementation uses a different FE family and Crank–Nicolson with a much finer timestep. Consequently, the archived P2/P1 BDF2 reference is a same-discrete oracle; the external benchmark is a cross-discretization check. Reverse flow does not by itself invalidate the benchmark BVP. [FEATFLOW specification](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark3_re100.html)

Pressure is not freely shiftable in this open-traction problem: adding a constant changes the natural traction. Do not attach a constant-pressure nullspace to the physical mixed operator without testing that it is actually a nullspace. Auxiliary pressure-Poisson operators in a preconditioner may have different nullspaces and boundary conditions; those must be handled separately.

## CPU performance: distinguish latency, efficiency and throughput

**A/T.** Four cores improve one recorded full L16 request by about 20% in wall time, while process CPU time grows from 474.58 to 1487.48 seconds, about 3.13×. This is a useful latency option, not a universally more economical configuration. The prepared-window 1.50× result should not replace the measured whole-request 1.25× result in budgeting.

The four-core full run records approximately 110.02 s assembly, 17.59 s nonlinear residual evaluation, 36.03 s preconditioner setup and 151.85 s solve time. The one-core values are 105.76, 16.94, 44.27 and 243.92 s respectively. These are per-category recorded times; they are not permission to sum every nested timer in the report. Even using setup+solve as disjoint components, their four-core share is only about 48.3% of the 389.26 s request. Infinitely accelerating just that share has an ideal ceiling of approximately 1.93×, before transfers or new overhead. A GPU solve-only port cannot credibly promise 2× on this request from these measurements.

**A/T.** Two single-thread L8 workers reach almost the 2×2 group's throughput while using about half the CPU-hours. This favors independent serial trajectories for throughput on the tested laptop. It does not establish the optimum for L16/L32 or Kaggle. Use one and two workers on the actual target quota first; do not infer four usable physical cores from four vCPUs. L16 offline scoring is reported as zero seconds in the aggregate table despite score files existing: interpret this as unaccounted scoring time, not proof validation is free.

**D.** NGSolve's TaskManager parallelizes supported operations within its scope, but it does not make every inverse backend parallel. The inspected local wheel uses UMFPACK; its one/four-thread wake run became slower overall. Retain one-thread NGSolve for reference continuation unless a matched target-machine result says otherwise. [NGSolve TaskManager](https://docu.ngsolve.org/latest/i-tutorials/appendix-taskmanager/taskmanager.html)

**P — ranked CPU opportunities.** First amortize projection setup over larger bounded chunks and keep static mesh/maps/operators in a persistent process. Then profile preconditioner refresh and symbolic analysis reuse, fixed sparsity/value updates, and nonessential duplicate work. Preserve true-residual and nonlinear checks. The current full L16 run already uses only 101 factor refreshes for 1600 steps, so “reuse the LU” is not a new unimplemented idea. Test whether a small fixed set of refresh cadences or iteration-triggered refresh improves *total* time, including extra Krylov work. No open-ended parameter search.

Next evaluate block preconditioning on fixed matrices on CPU; this can reduce memory and make GPUs viable. Krylov recycling is another controlled option for sequences of related systems, not a promised gain. PETSc exposes recycling through HPDDM, but build availability and amortization must be measured. [PETSc KSPHPDDM](https://petsc.gitlab.io/petsc/release/manualpages/KSP/KSPHPDDM/)

MPI is not a prerequisite for Stage 3B. The active application uses COMM_SELF and earlier two-rank failures remain unresolved. Independent workers do not require distributed mesh/DOF reconstruction. Reopen MPI only if one job cannot fit or a well-defined latency target justifies its engineering cost; pin MPI ABI, ownership, ghost exchange and collective diagnostics before timing it.

## Projection: a more immediate opportunity than a full GPU CFD port

For free velocity coefficients, the consistent-mass correction solves

\[
\begin{bmatrix}M_{ff}&B_f^T\\B_f&0\end{bmatrix}
\begin{bmatrix}\delta u\\\lambda\end{bmatrix}
=\begin{bmatrix}0\\-Bu\end{bmatrix}.
\]

This preserves the essential trace and minimizes correction in the consistent FE mass norm. The multiplier is not automatically the physical pressure. With independent constraints, elimination gives the pressure-space Schur operator `B_f M_ff^{-1} B_f^T`. Do not explicitly form its generally dense exact matrix. A mass-diagonal Schur approximation can be a preconditioner while the original KKT residual remains the target. Replacing the metric itself with a diagonal mass defines a different projection and needs separate qualification.

**V/A.** Stage 3A's iterative projector uses MINRES with a block preconditioner comprising diagonal velocity mass and a sparse factorization of `B_f diag(M_ff)^{-1} B_f^T`. It normalizes every nonzero correction RHS to unit norm. The three L32 stops have MINRES `info=0` but independently computed normalized residuals approximately `2.31e-8`, `1.04e-8`, and `2.65e-8`, exceeding `1e-8`. This correctly rejects under the stated implementation gate. It does not prove a harmful physical field error, nor does MINRES's status alone prove acceptance.

**V — new bounded diagnostic.** On a level-2 nonzero-trace control, applying the current iterative projector to a previously directly projected field required 61 iterations for an RHS norm `4.50e-18`. Its normalized residual was `1.67e-10`; the corresponding original-system residual was approximately `7.51e-28`, and its returned field matched the direct replay exactly in the tested arithmetic. Across perturbations from `1e-16` to `1e-4`, about 62 iterations were used; direct-field discrepancies stayed at or below `1.06e-13`. This isolates unnecessary work near the numerical floor. It does not reproduce or diagnose all L32 failures.

**V — retained L32 check.** Reassembling the independent diagnostics for the supplied step-88 native checkpoints gives correction RHS norms `3.52e-17` (5 ms) and `1.75e-17` (2.5 ms), with weighted weak divergence `6.82e-15` and `3.42e-15`. This check required about 7.91 s and 675 MiB peak RSS; no trajectory or projection solve was rerun. These are later checkpoint states, not the exact frames at which the earlier iterative replays stopped. They strengthen the case for studying absolute-error-aware projection but do not establish a bypass policy.

**P.** The next projection study should record original and normalized KKT residuals, weighted continuity, trace, correction mass norm and force sensitivity. Test a predeclared combined absolute/relative stopping rule and a certified no-correction path for already acceptable native fields. Do not bypass the operator merely because a coefficient residual looks small: weak divergence is not pointwise divergence, and an ill-conditioned constraint map can amplify error. Calibrate a bound or direct-control comparisons across startup, developed wake, L32 and NACA before adoption. Keep output projection distinct from any correction used in evolution; the former must never silently enter BDF2 history.

For a fixed mesh, the mass/constraint matrix is constant. A persistent factor, multiple RHS, or well-preconditioned pressure-Schur solve may save more than GPU arithmetic. The existing direct output factor is rebuilt per chunk. At L32, Stage 3A's 24-frame direct work costs roughly 36–39 s, while a subsequent 64-frame chunk costs about 44–47 s. These timings suggest meaningful setup amortization but do not isolate it causally. Compare chunk sizes on the same preserved inputs, with memory and I/O charged.

## GPU mixed systems: justified research, unproven adoption

**V — actual operator character.** The two packaged mixed Jacobians have 65,061 free DOFs, with zero pressure-pressure blocks. Recomputed relative Frobenius asymmetry `||A-Aᵀ||/||A||` is approximately `4.87e-6` at startup and `0.4666` in the wake. Startup can therefore hide the nonsymmetric character that matters later. CG is inappropriate for the full indefinite mixed system, and MINRES is not justified for the nonsymmetric wake Jacobian. A suitable GMRES/FGMRES route and explicit velocity/pressure split are required.

For `J=[F G; B 0]`, the signed Schur complement is `-B F^{-1} G`. Preserve the actual code signs and native DOF maps. Do not identify blocks by arbitrary striding or assume every GPU-capable AMG configuration handles this coupled saddle-point matrix. A default Schur preconditioner based only on the zero `A11` block is not an adequate pressure approximation. PETSc supports explicit index sets and user Schur preconditioners. [PCFIELDSPLIT](https://petsc.org/release/manualpages/PC/PCFIELDSPLIT/)

**V — residual terminology matters.** Fixture RHS norms are `1.21362e-4` and `3.34054e-2`. The stored quantity named `reference_relative_residual` divides by `max(1,||b||)`, so it is effectively an absolute residual for both. Recomputed true RHS-relative residuals of the saved reference vectors are `1.75e-12` and `1.22e-15`; both remain excellent. Future GPU reports must give unscaled, RHS-relative, and momentum/continuity-block residuals. A normalized-to-one result should not be described as conventional relative convergence.

**A/T.** Local resident SpMV is about four times faster, yet whole transfers erase that gain and hybrid solves are approximately five times slower. Eight applications amortize transfer in the tested fixed-pattern replay, but physical timesteps update values and preconditioners. This break-even is not “eight timesteps” or proof of resident CFD. GPU adoption is currently NO-GO for this implementation; research remains justified because preconditioner setup, not GPU multiplication, dominated the failed approach.

**D/P — preferred candidates.** Start with a CPU-validated block factorization: velocity block solved approximately with a supported AMG or inner Krylov method; pressure Schur approximated with transient-aware mass/Laplacian or LSC/PCD constructions. PCD auxiliary boundary conditions are part of the preconditioner design, not a license to change physical boundary conditions. The primary literature specifically addresses their importance. [Elman et al., boundary conditions in approximate commutators](https://drum.lib.umd.edu/items/df8e7ebc-fd25-4df6-b122-baaf29f17e6f/full)

If inner solves vary or are nonlinear as operators, use a flexible outer method; fixed ordinary GMRES assumptions no longer automatically apply. [PETSc FGMRES](https://petsc.org/release/manualpages/KSP/KSPFGMRES/)

PETSc documents CUDA, HIP and Kokkos matrix/vector backends; this does not establish a device-resident PhysGraphNets solve. Hypre documents GPU-supported AMG options and different CPU/GPU defaults. Verify the actual backend for every block, coarse solve and preconditioner, and charge host setup/copies. [PETSc GPU roadmap](https://petsc.org/release/overview/gpu_roadmap/), [hypre BoomerAMG](https://hypre.readthedocs.io/en/latest/solvers-boomeramg.html), [PETSc PCHYPRE](https://petsc.org/release/manualpages/PC/PCHYPRE/)

**D — FEniCSx opportunity.** cuDOLFINx's inspected README explicitly lists DOLFINx 0.10.0, CUDA 12.x and CUDA PETSc, unusually close to the project's DOLFINx version. It also warns that the ordinary CPU PETSc distribution cannot simply be reused. This is a concrete assembly research candidate, not verified compatibility with the project's full stack. Pin a tested container/build and compare assembled residual/Jacobian/BC elimination before a trajectory. The FEniCS organization's separate GPU-solvers repository describes itself as development work, not a drop-in production replacement. [cuDOLFINx](https://github.com/bpachev/cuda-dolfinx), [DOLFINx GPU solvers](https://github.com/FEniCS/dolfinx-gpu-solvers)

**D — NGSolve opportunity and limit.** Its current device tutorial demonstrates scalar operators, device vectors and supported CUDA/Metal/host backends; the tutorial distinguishes CUDA double precision from Metal single precision. That is not proof of a robust mixed Navier–Stokes inverse, an AMD path, or acceptable FP64 geometry workloads. Matrix-free application still requires a good mixed preconditioner. [NGSolve device tutorial](https://docu.ngsolve.org/latest/i-tutorials/unit-5.5-cuda/poisson_cuda.html)

**P — alternatives, ranked by risk.** Supported block preconditioning, persistent projection and assembly reuse come first. Matrix-free/partial assembly and recycling are second-tier if profiling warrants them. Augmented-Lagrangian preconditioning is promising literature, but robust smoothers and transfer operators are substantial work; do not add grad-div to the physical discretization under the label of preconditioning. Mixed-precision iterative refinement is a later separate candidate, with FP64 residual and observable checks and fallback; tensor-core peak figures are not sparse FP64 CFD throughput. Full solver-family migration, new FE spaces, splitting schemes, adaptive time operators, and parallel-in-time methods are deferred because they introduce larger qualification and label-contract changes. [Farrell, Mitchell and Wechsung](https://arxiv.org/abs/1810.03315)

A100/H100 or MI210-class hardware is a reasonable supported FP64 option if already accessible, not an established minimum purchase. Measure the actual allocation, memory and supported stack. A bandwidth-bound projection may benefit on a less expensive device even with modest FP64 peak; a sparse factorization may not. No price or paid-resource recommendation is made here. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/), [AMD MI210 specifications](https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html)

## L32, reference convergence and outlet uncertainty

**A.** L32 has 251,929 mixed scalar DOFs. The successful native processes peak around 1.0 GiB; direct output peaks around 2.67 GiB. This refutes an inherent inability to advance L32 on the local machine. It does not establish late-wake factor fill, full-run output economics, or small discretization error.

The native step-88 endpoints are t=0.44 and t=0.22 for 5 and 2.5 ms. They are not wake evidence. N1/Nstar startup agreement measures nonlinear-approximation error on the same grid; temporal and spatial errors remain separate. The existing two-dt startup contrast cannot establish second-order convergence. A single centroid per fine triangle underintegrates squared P2 differences even before accounting for nonmatching cell intersections; polynomial point-evaluation reproduction is useful but is not a norm-integration proof.

**P — controlled convergence strategy.** Use a nested fixed-polygon spatial ladder and a separate boundary-geometry refinement experiment. For nonmatching meshes integrate on a validated common refinement/overlay or use converged quadrature with demonstrated integration error and explicit excluded-domain measure. At fixed mesh compare 5, 2.5 and 1.25 ms from compatible autonomous histories. At fixed dt compare at least three systematically related resolutions before reporting observed order. Do not automatically run every combination: first locate whether temporal or spatial uncertainty dominates, then refine the other direction and check interaction at the intended final setting. Asymptotic order or a GCI number is not credible if differences oscillate, geometry changes uncontrolled, or phase drift dominates. [NASA grid-convergence guidance](https://www.grc.nasa.gov/WWW/wind/valid/tutorial/spatconv.html)

Use full-time fields at required cadence, dense signed forces and pressure probes, peak values/times, event crossings and regional wake/near-body norms. Preserve same-time scoring; statistical summaries complement it, not replace it. Near rest and at near-zero lift use physical absolute scales to avoid meaningless relative ratios. Algebraic tolerance must be small compared with the *difference being measured*, rather than merely below the historical 5% ceiling.

**P — provisional uncertainty budget, not a result.** For a future 5%-ceiling target, a conservative starting allocation is at most 2% total teacher/reference uncertainty in the same normalized quantities: spatial 0.75%, temporal 0.50%, boundary-geometry/domain 0.50%, algebraic plus representation 0.25%. Use a conservative sum unless independence is established, and freeze the allocations before new results. These are planning targets, not proven error bounds or universal physical tolerances. A pairwise grid difference is not itself the true error allocation. If they are unattainable, revise the scientific scope transparently before training; do not relabel an unconverged dataset as gold.

**T/P — outlet sensitivity.** The observed reverse flux motivates an energy and sensitivity audit. Record the signed kinetic-energy boundary transport `0.5*rho*integral(|u|² u·n)` and weak energy balance; reverse flux alone does not measure energy injection or near-body corruption. Compare an extended domain while preserving near-body resolution, then a separately identified energy-stable boundary only if sensitivity is material. The literature offers stabilization, but it defines a different boundary model. Keep the original benchmark intact and decide whether the future target is a finite-domain benchmark or an approximation to external flow. [Dong, energy-stable open boundary](https://arxiv.org/abs/1506.01320)

L32 is an important qualification scale, not an obligatory industrial-resolution label or a guarantee that every future geometry needs that mesh density. Remesh R1/R2 tests interior-layout robustness; they do not substitute for boundary shape, parameter or 3D generalization.

## NACA0012: promising implementation, demanding scientific qualification

**A/V.** The two airfoil cases retain Re=1000, chord 1, radius 15 chords, 20 ms steps, four-unit smooth ramp, no-slip body and natural downstream conormal. Nstar has reached t=0.96 with excellent trace/flux/weak-continuity diagnostics and verified restart overlap. None of this tests the mature separated flow. The 0° state has small nonzero lift and moment; an unstructured nonsymmetric mesh can cause bias, but it must be quantified, not assumed harmless.

**D/T.** The cited Kurtuluş study is relevant because it places onset of unsteadiness around 8°, but it uses a pressure outlet and a different C-type domain/discretization. It studies a much longer nondimensional interval and averages over t*=73–146. Therefore its coefficient curves are context, not a same-BVP truth dataset, and t*=40 is not a guaranteed settled endpoint. Near-onset growth may be slow; absence of oscillation at an early time does not establish stability. [Original NACA0012 study](https://open.metu.edu.tr/bitstream/handle/11511/38357/10.1260%3A1756-8293.7.3.301.pdf)

**P.** Keep 0° as a symmetry/control case and prioritize the already selected 8° case after that control. Do not add a broad incidence sweep. Measure signed lift, drag, quarter-chord moment, separate pressure/viscous loads, upper/lower Cp, skin friction/separation and near-wake velocity. Record actual first normal spacing, tangential distribution, grading, trailing-edge closure and geometry error; a target mesh-size parameter or minimum angle is not boundary-layer resolution.

Use a reflected-mesh comparison to distinguish force-sign/mapping mistakes from layout bias. Exact zero lift is appropriate for a symmetric discrete control, not necessarily for an arbitrary unstructured mesh. Do not turn `scale=1` into permission for a 0.05 absolute drag or lift error near small coefficients. Freeze physical coefficient floors and uncertainty targets before the qualification runs. Preserve the fixed freestream normalization during ramp, and explain that it differs from instantaneous-speed normalization.

Advance milestones t=4,10,20,40 while deciding stationarity from data. Require either a predeclared steady trend criterion over successive windows or sufficiently many settled cycles, with uncertainty in mean/amplitude/frequency. Five cycles can be an initial screen, not automatic statistical convergence. If unresolved at 40, extend under an admitted budget or report unresolved; the present worker hard-caps at 2000 steps and hardcodes dt=.02, so longer/finer experiments require a versioned, tested runner change. Do not manufacture shedding by changing the initial condition in the accepted baseline. A controlled perturbation-sensitivity branch, if needed to examine near-onset stability, is a separately identified experiment.

A qualified 2D laminar NACA0012 family would be meaningful progress. It would not establish arbitrary geometry, turbulent high-Re airfoil physics, or 3D validity.

## Kaggle feasibility and restart reliability

**D/P.** Kaggle is a defensible first execution venue for segmented CPU research, not a persistent VM. Official notebook documentation advertises 20 GB of saved working space, and the official runtime announcement gives 12-hour CPU/GPU sessions. The dynamic documentation did not expose a complete readable current hardware specification through this research interface. Treat four cores/~30 GB as unverified planning assumptions and use actual runtime measurements. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks), [Kaggle runtime announcement](https://www.kaggle.com/product-feedback/302908)

The existing Stage 3B plan asks for 32–64 GiB persistent scratch. That is not directly compatible with one nominal 20 GB saved-output allocation. For L32, one FP64 native state is 2,015,432 bytes. Native plus projected velocity/pressure at 5 ms for eight seconds is 6.449 GB; at 2.5 ms it is 12.899 GB; at 1.25 ms it is 25.798 GB. One fine-time arm already exceeds the advertised output limit before checkpoints or temporary archives. A two-arm paired campaign cannot simply be placed in one notebook output.

Use immutable per-segment outputs and attach previous saved versions as read-only inputs. Keep active compute on local scratch; keep only the current session's durable segment and manifest in `/kaggle/working`. Prohibit compressing a large archive beside all its uncompressed inputs without accounting for the doubled peak. Reserve output headroom independently from filesystem free space. Check visibility and hash consistency from the *next fresh session* before treating a save as durable.

Checkpoint readiness needs more than a file name. The inspected DFG loader checks step, dt, arm, mesh and external file digest; the NACA identity checks mesh, dt, arm and angle. They do not by themselves pin every physical parameter, boundary formulation, solver tolerance and source/environment revision. Add a full immutable run contract and a parent-child manifest chain. Interrupted frame pairs must not be interpreted as complete; current raw spool files are append-only and published as complete by an end manifest. New orchestration needs commit markers, exact expected byte counts, distinct attempt directories and failure-safe seals.

Frequent checkpoints and long-lived solver processes are compatible: save history often while reusing factors and avoiding process startup per checkpoint. Do not force every four saved steps to become a separate process. Include initialization, scoring, compression, hashing and save margin in the session budget. Validate a deliberate interruption/restart before hours-scale jobs. The detailed plan supplies adaptive segment admission and explicit notebook roles; actual Kaggle execution remains to be tested.

## Risks that could invalidate later training

| Risk | Why it matters | Required protection |
|---|---|---|
| Discrete oracle mislabeled continuum truth | Learner can accurately reproduce biased labels | Separate implementation, discretization and physical-model qualification |
| Force estimator or sign changes | Force-supervised labels become inconsistent | Version conormal, weak-reaction and symmetric-stress estimators separately |
| Native vs projected field target ambiguity | A correction changes the learned transition/output operator | Freeze evolved state, target field and projection contract |
| Outlet/datum changes after data generation | Pressure/flow labels change globally | Immutable BVP IDs; separate sensitivity branches |
| Incorrect N1 acceptance on new geometry | Continuity can pass despite momentum error | Nstar audit and bounded adaptive fallback only if justified |
| Wrong restart histories or phase | Quietly changes time integration and labels | Two-state chronology, complete contract, overlap tests |
| Near-onset NACA transient mistaken for settled flow | Wrong mean, phase and stability labels | Data-driven horizon and controlled h/dt/domain checks |
| Weak divergence mistaken for local conservation | Taylor–Hood is not pointwise divergence-free | Distinguish weak, strong and flux diagnostics; state intended requirement |
| Precision conversion breaks traces/pressure | Training targets differ from immutable gold | FP64 gold, separately verified representation migration |
| Unavailable raw evidence | Cannot audit a later discrepancy without rerunning | Content-addressed durable exports and a coverage ledger |
| Future optimized baseline is much faster | Claimed PIGNN speed advantage disappears | Update fastest qualified classical comparator before lifting freeze |
| Too broad a numerical foundation freeze | New Reynolds/geometry/3D regimes remain unqualified | Publish a bounded applicability envelope and explicit exclusions |

No new PIGNN code, model profiling, training or inference was performed. Numerical research here concerns the trustworthiness and economics of a future foundation only.

## Final assessment

The decision to keep the current FEM foundation and freeze learning is supported. The decision to finish numerical qualification is supported. The assumption that GPU migration must succeed before progress can continue is not supported. Nor is the assumption that a 40-unit airfoil run or a same-grid cross-code match closes continuum uncertainty.

**Stage 3B: GO for a staged qualification campaign after execution-contract repairs and target-environment admission. Stage 3C: GO for bounded algebra/projection feasibility, conditional promotion to timesteps; current hybrid solver adoption NO-GO. Production teacher/gold declaration: NO-GO until its stated geometry/time/uncertainty envelope is evidenced. PIGNN freeze: unchanged.**

The cheapest decisive sequence is: recover evidence and repair run contracts; finish NGSolve from step 524; advance L32 into the full wake with matched uncertainty checks; establish NACA post-ramp dynamics; qualify the most informative remesh; replicate throughput on the actual CPU venue; use CPU block/projection results to decide whether GPU implementation has a credible whole-request benefit.
