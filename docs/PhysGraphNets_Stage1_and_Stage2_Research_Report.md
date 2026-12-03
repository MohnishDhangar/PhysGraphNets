# PhysGraphNets Stage 1 and Stage 2 Research Handoff

3 December 2026

**Current decision.** Training-data generation, the learning pilot, production training, and deployment remain on hold. Stage 1 established the discrete reference, qualified the scoped historical baseline, and identified memory, parallelism, geometry, and data-contract risks. Stage 2 independently checked that evidence and extended bounded qualification to finer meshes, a compatible NGSolve continuation, remeshed cylinders, and graded NACA 0012 startup.

The first part preserves the original Stage 1 report and its findings at the time of handoff. The second part records Stage 2 results and the current continuation plan. Benchmark times, test totals, and acceptance statements apply to the stage and experiment scope in which they are reported. The figures referenced in Stage 2 are available in the existing Stage 2 research handoff ZIP.

[Verified Stage 1 handoff](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage1-handoff-full) · [Original Work handoff](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/work-handoff-complete)

# Stage 1 findings and qualification evidence

**Decision · Production PIGNN training remains on hold.** The frozen level-16 DFG archive is a verified discrete BE/BDF2 reference. Its spatial and temporal refinement gates remain unresolved. A guarded serial FEniCSx N1 request is the fastest baseline with complete matched qualification evidence on the Ryzen host through 6.16 seconds. The remaining experiments need scope-specific admission before stronger accuracy or performance claims.

### Evidence recovered and verified

Git fetch recovered the numerical audit through `8a17f4c`, the release tag, the general-mesh plan and the flow-acceleration review. PRs #1 and #2 concern Windows checkout. The local `41327aa` tree and the published audit branch diverge from `7479abc`; the isolated Stage 1 branch uses the audit base. Supplied NGSolve producers, raw/partial artifacts, OpenFOAM and SU2 logs, historical N1/Nstar audit scores, and ignored local numerical ledgers survived. Later unpublished Codex Web source and raw fields were unavailable. No deleted conversation recovery was attempted.

All supplied outer checksums and scientific-bundle checksums matched. The exact local release TAR, velocity/pressure trajectory, adjacent manifest and audit verified. The repository verifier confirmed the 14,642 oriented triangles, 67,539 scalar Taylor–Hood coefficients, pressure first available at 5 ms, current-time traces, and natural-traction reaction checks. The released benchmark covers 1,600 solved steps. Its audit reports `spatial=false`, `temporal=false`, and the original run manifest records a dirty tree.

### Serial baseline and cross-code evidence

| Result | Supported conclusion |
| --- | --- |
| Historical Ryzen N1/Nstar, 1,232 steps through 6.16 s | Both arms pass the locked FE/force/trace/flux/divergence gates. Original N1/Nstar wall times 374.104 and 600.147 s; reverse order 381.363 and 622.417 s. Replicated median speedup 1.618×. Retained raw/request/checkpoint hashes verified. Level-8 historical median was about 1.762×. |
| Separate 8 s N1 saved result | Independently recomputed 407 stored samples including rest, with exact pressure availability. Both locked sample windows pass. Final relative FE velocity 0.01850%, pressure 0.001128%. Wake window velocity 0.009511%, pressure 0.010016%, normalized drag 0.0002221%, lift 0.02019% and signed Δp 0.006219%. The archive carries sparse field cadence over the wake, so dense phase coverage remains outstanding for this result. |
| Separate 8 s Nstar result | Historical summary and score describe 1,600 accepted steps, 3,200 Newton corrections and 989.844 s integration. Raw field identity `8c40ca326883870f1758259b7f277e15e0b381b4a237a709aebde314bec699ee` was unavailable, so the 8 s result cannot be independently rescored. The 608.756 s N1 integration in the same audit and 635.082 s N1 replay have different provenance from the Ryzen complete-request pair. |
| NGSolve full Newton | Verified source-matched step-500 contract and 500 chronological signed pressure samples. Signed Δp RMS disagreement `4.4190e−11`, maximum `1.9963e−10`. Two locally continued steps through 2.510 s pass same-time FE and surface diagnostics. Local four-step rest and archive-seeded wake outputs agree with the discrete reference at all tested thread counts; the worst saved rest velocity relative FE error is `1.80e−11`. Full autonomous wake phase and loads remain unverified. |
| NGSolve experimental two corrections | Archived step-400 state has its own producer and BDF2 history. Rescored 32-step archive-seeded wake window passed with 0.02203% velocity, 0.03760% pressure, 0.01054% drag, 0.02440% lift and 0.18198% signed Δp. The separate one-correction wake failed and IMEX became nonfinite at t=2.06 s. |
| OpenFOAM v2412 and SU2 8.5 | Retained startup, mesh and boundary evidence. OpenFOAM 5 ms `icoFoam` blew up before 1 s. Fine-step variants use a distinct pressure outlet and had load/pressure gaps. SU2 dual-time startup variants failed physical inlet/mass or field agreement tests. Configuration and failure logs are in the compact historical bundle. No same-BVP mission-wide rank. |

### Local parallel and memory work

N1 startup uses real float64 and the same mesh and eight positive output times with physical-core affinity, one MPI rank, one BLAS thread and 1/2/4/6 OpenMP threads. Warm disk JIT is common. Each row is the median of two process-level samples taken in opposite order. CPU time accumulates across worker threads.

| Physical cores | Request wall, s | CPU, s | Speedup | Efficiency |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.597 | 10.199 | 1.000× | 100.0% |
| 2 | 9.931 | 12.113 | 1.067× | 53.4% |
| 4 | 9.326 | 15.794 | 1.136× | 28.4% |
| 6 | 9.237 | 19.993 | 1.147× | 19.1% |

Median factor setup changed from 1.164 to 0.821 s and linear solve time from 0.904 to 0.434 s across the 1-to-6 control. Projection consumed 0.35–0.37 s. Aggregate sampled peak increased with thread count, from 832–854 MiB serial to 924–931 MiB at six cores. Short seeded wake timings included reference reads and host variability, with one four-core admission refusal. They do not establish a complete-run benefit. Cross-thread native maximum absolute differences were below `9e−16` velocity and `9e−14` pressure. Trace, flux and divergence measurements are stored with each worker. One- and two-rank DOLFINx probes recovered the mesh, global P2/P1 numbering and a manufactured cylinder force; the active solver uses COMM_SELF and serial physical diagnostics. Distributed production integration remains gated.

NGSolve TaskManager used 1/2/4/6 threads with full implicit Newton and an explicit UMFPACK inverse. Four-step startup request times were 15.05/39.68/14.45/23.73 s and matched-seed wake request times were 33.77/28.11/25.46/25.73 s including seed preparation. Assembly, residual, direct-factor and solve phases are individually logged. The direct-factor phase and host conditions limit what can be concluded from this short series. There is no matched autonomous NGSolve complete-request timing.

Two independent level-8 worker processes completed two eight-step replicas in 3.12 s, compared with 2.95 s for the fastest single-worker median and 3.23 s for the one-core median. At this short scope the observed rate was about 1.89× the fastest single worker, with both outputs passing offline comparison. Aggregate peak was about 635 MiB. Booked core-hours and CPU-hours, attempt bytes, output rate and refusals are recorded in the package. One thermal-instrumented serial probe ran and the paired follow-up was refused, so sustained contention and thermal throttling are unmeasured. Full validated trajectory throughput remains a Stage 2 question.

Staging projection and diagnostics in a second process reduced the L16 peak from 832 to 622 MiB, a 210 MiB or 25.2% reduction. It preserved bitwise native fields, projected fields, physical rows, dense output arrays/timestamps and the two native velocity histories plus pressure. Combined process wall was approximately 10.91 s versus 11.04 s integrated, with the native intermediate on disk and a single sample per execution mode. L8 parity also passed. Short restart sequence tests verified chronology, and L16 checkpoint equivalence is supported across the two output modes. No full-wake split-memory savings are inferred from this pilot.

Local L32 setup passed at 5 and 2.5 ms, at about 352 MiB. At 5 ms the reduced 1,000 MiB native-only advance cap fired near 1,005 MiB during startup with zero serialized native frames and no qualified checkpoint. At 2.5 ms the native-only advance was refused under the reserve. The archived integrated 2.5 ms case stopped at 3,096 MiB with zero accepted steps and a 2,065 MiB SuperLU output-factor RSS rise. This identifies separate numerical, projection and diagnostic ownership. Peak direct solve at a successful level-32 timestep, the staged level-32 postprocessor and full qualification remain unmeasured. Keep the original three claims distinct: mesh construction, native setup, and accepted flow steps.

### Geometry, GPU and data

The generator reproduced L8/L16/L32 counts 4,148/14,642/55,252 triangles and 19,496/67,539/251,929 scalar DOFs. R1 and R2 have the same oriented boundary polygon and tags with different 14,642-cell interiors. The R1 independent first 32 steps survived with checksums. Neither remesh has a full independent reference. Both NACA incidence smoke tests advanced two nonzero-inlet steps and produced force, Cp and moment output. The radial 15-chord candidates fail the proposed quality gate, with 0.71° minimum angle even on the coarsest. Stage 2 needs shaped unstructured meshes and independent references before training labels. The frozen proposal is deliberately separate from high-Re NASA airfoil benchmarking.

The AMD Radeon RX 6500 has 4,278,190,080 bytes reported VRAM. The existing ROCm 10.1 runtime reproduced float64 sparse operations on both pinned DFG fixtures, with relative differences below `4.2e−17`. Resident GPU medians were 0.252 and 0.370 ms. Transfer-inclusive medians were 4.788 and 7.137 ms, above the corresponding 0.870 and 1.313 ms CPU medians. Explicit device peaks were approximately 15.6 and 23.3 MB for this probe. The installed PETSc 3.25.6 supplies MUMPS, SuperLU_DIST and HYPRE, with CUDA/HIP/Kokkos absent. DOLFINx assembly, MUMPS, SuperLU output and file processing remain CPU phases. NGSolve's installed wheel supplies compatible CUDA functionality for supported operators, without a demonstrated GPU inverse for this mixed block. No GPU rewrite or custom kernel is selected.

An untrained dense mixed-correction graph used 29,944 nodes and 309,462 directed edges. One-core forward medians of 154 and 424 ms at widths 8 and 16 omit solver-step mapping and residual checks. Prior direct graph divergence, coarse autonomous wake error, force sensitivity and fallback economics remain material. Test narrow multiscale pressure/velocity context and constrained reconstruction against the faster complete classical control. Conservative edge updates alone do not impose the global weak-divergence constraint. The velocity trace, pressure datum, Newton correction residual and fallback cost must be measured before any promotion to a learned path.

The solver-neutral contract and lazy native shard prototype encode the saved-time operator, mesh and source identity, and pressure availability. Float32 parent round-trips on the saved startup/wake/late fields stayed well below the proposed mapping error budget after analytical trace reapplication. Raw float32 cast alone exceeded `1e−12` trace tolerance (`5.78e−8` in the wake). Retain float64 reference fields and re-qualify any graph/precision view. The 400 GB available-storage claim and quota expiration are unverified, and the 300 GB ceiling is a planning assumption only.

### Verification and next work

Pinned baseline CPU suite completed with **772 passed and 10 skipped**. After Stage 1 implementation, the updated full-suite attempt was refused, then stopped by the 1 GiB host reserve under renewed admission. The package retains both receipts, the **135 passed** targeted regression log, and the scalar convergence replay. The final scalar relative L2 errors were `4.22122e−2`, `1.07514e−2` and `2.70066e−3`. No production training or remote push was performed.

The priority order is bounded L32 integration and postprocessing on a provisioned CPU, autonomous full NGSolve validation, continuum h/Δt and outflow studies, then full R1/R2 and admissible airfoil references. See `CLOUD_EXECUTION_PLAN.md` for staged resource and restart requirements, `SCIENTIFIC_GATE_STATUS.json` for the machine status and `EXPERIMENT_INVENTORY.json` for artifact scope.

---

# Stage 2 findings and current decision

**NO-GO for a production teacher, training-data generation, the learning pilot, dataset expansion, production training, and deployment.** Stage 2 verified the frozen level-16 DFG discrete reference, advanced bounded level-32 startup and restart, and showed independent FEniCSx/NGSolve startup agreement on two graded NACA 0012 cases. Full-horizon agreement, reference convergence, repeatable production throughput, and generalization remain open.

The scope of each result is stated with its finding. Retained Stage 1 measurements describe the original host and run protocol. Stage 2 replay, rescoring, and new solves provide different kinds of evidence. Times called wall time include only the named request or process. Relative FE field errors are dimensionless unless explicitly displayed as percentages.

# Numerical, geometry, computing, and learning findings


## D1 — Independent Stage 1 audit

The 567 Stage 1 ZIP member digests, the Work ZIP and its ten listed member digests, the nested eight-entry evidence TAR, the frozen reference TAR and the three reference members matched the supplied SHA-256 values. The Stage 1 ZIP also carries byte-identical verified copies of the Work ZIP and level-16 reference TAR. The embedded level-8 reference TAR matched its own SHA-256. The public full-handoff tag points to the scalar implementation on main. The actual Stage 1 execution branch was recovered from the incremental bundle at `5c27c546a6252f04e3e4648b5244f0645023dbd1`, with base `8a17f4ca39fbb5cff465823336e10b0f88310e76`. The step-502 NGSolve producer is `ebb92db825fe3554f1beed4d9545e0ad9b2bfe23`. Neither public scalar HEAD nor the older independent audit revision `d6d1f57` is the Stage 1 handoff implementation. The user checkout was left untouched and the Stage 2 harness stays outside solver source.

The original reference verifier reconstructed 14,642 oriented triangles and 67,539 scalar DOFs and verified the rest state, positive-time pressure chronology, finite fields, prescribed traces and reaction bookkeeping. The released initial run records a dirty source tree, and the parent audit still fails both spatial and temporal gates. Checksum and discrete identity were independently established. The archive remains limited to a discrete reference role.

The FEniCSx worker and NGSolve producer both use Taylor–Hood P2/P1 on affine triangles, backward Euler at the first physical step and BDF2 thereafter. Both apply current-time parabolic Dirichlet values, no slip on the body and walls, and the natural Laplacian conormal outlet. That weak form fixes the pressure datum. The canonical P2 mapping places vertices first and verifies edge DOFs by coordinates. Native momentum residual reactions and surface stress integrals are separate observables. The scorer compares same-time FE mass norms, preserves signed front-minus-rear pressure difference and separates viscous and pressure traction. A Newton correction count alone is inadequate provenance. The source retains the linear solver and preconditioner status, nonlinear residuals, and line-search decisions.

The retained full-horizon N1 fields independently pass both locked sample windows. Wake relative FE velocity and pressure errors are 0.00951% and 0.01002%. Normalized drag/lift/signed pressure-difference RMS errors are 0.000222%, 0.02019%, and 0.00622%. The saved cadence is sparse over the wake. Dense independent phase acceptance still needs a replay. The retained Nstar eight-second summary has no available raw 1,600-step witness. The earlier 1,232-step matched N1/Nstar requests and roughly 1.762× L8 and 1.618× L16 Ryzen medians remain historical, qualified at their recorded scopes. Their timings do not enter cloud speed ratios.

At L16 the staged and integrated eight-step replays matched the native and projected byte seals, physical diagnostic rows, dense output arrays and checkpoint arrays. Process-level maximum RSS was 871 MiB integrated and 611 MiB staged, about a 30% reduction. The staged sum was 19.98 s against 20.17 s inline. The inline request ran first and may include extra first-use overhead, so those wall times provide no paired speedup estimate. Restarting the staged checkpoint for step 9 agreed with uninterrupted integration within 1.62e-13 velocity and 1.12e-13 pressure. Numerical pressures and both previous velocity states were carried in the sealed history. These are short-prefix results.

The step-500 NGSolve signed pressure history reproduced RMS 4.419e-11 and maximum discrepancy 1.996e-10. The separate two-correction step-400 checkpoint was kept with its producer. For full Newton the continuation from step 502 reached 509 before the reserve guard stopped the process. Restarting the sealed step 508 yielded steps 509–516 and t=2.58 s. Both segments passed the locked field/observable/conservation limits over their saved interval. Step 509 was an exact overlap witness in both native field arrays. This extends the supported prefix, while full-duration wake phase and complete matched performance remain missing. The resumed segment ran four corrections per step. Its direct factorization accounted for 36.28 s of 78.76 s worker time.

The CPU suite completed with 702 passed and 86 skipped, including missing optional FEniCSx and GPU support in that interpreter. The targeted FEniCSx native-series and Stage 1 solver suite passed 6 tests. The scalar convergence demo gave relative L2 errors 0.042212, 0.010751 and 0.002701. The complete combined FEniCSx plus Torch test environment was outside this replay; solver source was preserved.

## D2 — Fine-mesh startup and reference uncertainty

| Level-32 N1 case | Native accepted times | Native wall | Offline output wall | Native peak RSS | Output peak RSS |
|---|---:|---:|---:|---:|---:|
| 5 ms | 0.005, 0.010 s | 23.24 s | 43.15 s | 1,008 MiB | 2,737 MiB |
| 2.5 ms | 0.0025, 0.005 s | 15.37 s | 65.88 s | 1,012 MiB | 2,735 MiB |

Both runs used 55,252 oriented triangles and 251,929 scalar DOFs in real float64. The per-step sequence is from rest. The physical-time output rows had exact essential traces, absolute net flux at most 1.09e-18 and weighted weak divergence at most 8.09e-17. First accepted Newton residuals were 9.54e-8 and 2.38e-8 respectively. First numerical factor setup was 6.59 s and 3.97 s. These execution times came from a busy shared quota and are practical smoke timings. They do not compare integrator speed across timesteps. Each native spool occupied 4,030,864 bytes and was rehashed before offline output. The 5 ms checkpoint resumed to step 3 with maximum field differences 2.24e-13 velocity and 2.68e-13 pressure relative to an uninterrupted three-step control. Two initial resource admissions were refused while the filesystem cache occupied cgroup headroom. Readmission after releasing cached local inputs succeeded with the same caps.

At t=0.005 s the L16/L32 fixed-dt diagnostic gave velocity/pressure relative centroid norms of 1.769% / 0.0756%. The L32 fixed-mesh 5 ms/2.5 ms contrast gave 0.986% / 0.0890%. Both use fine-cell centroid weights and mapped FE values. The zero-order distinction between physical domains is recorded through common-area coverage. Manufactured P2 and P1 polynomial interpolation errors were below 2.5e-15 on these queries. The centroid rule is a startup comparison proxy. Near-rest normalization and different polygonal cylinder boundaries contribute to the contrast. Two levels and one common time cannot identify convergence order or bound training-label error. Treat the 0.75% spatial and 0.50% temporal design allocations as open.

At the 0.1 s reporting cadence, the archived outlet reverse-flux maximum was 0.03262 at t=8.0 s, with minimum sampled normal velocity −0.2852 and quadrature-weighted reversed boundary length 0.2297. This independently reproduced late backflow under the original boundary and makes late-time sampling mandatory. A longer channel and any energy-stabilized outlet are separate physical cases. Keep the original natural-conormal geometry and pressure for the DFG refinement ladder.

Admit longer prefixes before advancing a full grid. Preserve native fields and reconstructions separately. Next compare 24 steps at both dt on the same L32 polygon using Nstar and matched N1 and extend only after resource and same-time gates. Use L16/L32 at fixed 5 ms and L32 at 5/2.5/1.25 ms, together with a third spatial resolution or a fixed-boundary remesh ladder at fixed dt. The current worker accepts only 5 and 2.5 ms. Adding a 1.25 ms arm requires a separately versioned protocol and replay. Require original times, cross-mesh score coverage, force history peaks, zero crossings, phase amplitude, outlet traction and an independent converged reference. No fine-grid developed-wake checkpoint was available.

For longer CPU evaluation provision 16 GiB RAM and 20 GiB scratch as a starting estimate from Stage 1. Keep one solve per worker until aggregate peak is measured. At 2.5 ms full native L32 would be 6.45 GB before the projected copies, histories or overhead. The selected overlay cannot retain those combined outputs. Short chunks with checked transfer or provisioned persistent scratch are required. The successful memory measurements justify a local staged trial only when measured available headroom exceeds each cap plus the reserve. Stage 1's approximately 1 GiB local cap and concurrent allocations remain relevant.

## D3 — Same-boundary remeshes and general geometry

R1 and R2 repeat exactly the oriented original cylinder boundary polygon and boundary tags and have independent same-budget interiors. Two independently evolved 5 ms startup steps completed on each for N1 and FEniCSx Nstar. N1 relative FE velocity errors at 10 ms were 1.024e-5 and 1.135e-5. Pressure errors were 4.904e-8 and 4.436e-8. Force, signed pressure difference, essential traces, flux and weak divergence were computed in each native space. R1's independent 32-step history is retained Stage 1 evidence. Neither remesh has a newly verified autonomous wake, independent full reference, or dense phase comparison.

The frozen laminar NACA 0012 case uses chord 1, Reynolds 1,000, radius 15 chords, density 1, kinematic viscosity 0.001, smooth four-unit freestream ramp, no slip on the body and natural Laplacian conormal on downstream facets. Positive incidence rotates the body clockwise about its midpoint against the unchanged freestream. The new Gmsh 4.15.0 generator freezes the same outer 96 panels at both angles and preserves 128 analytically sampled closed-profile body segments per angle, tagged upper/lower. Its grade fields target 0.002 near the body and 0.04 in the wake. The target size is a construction parameter. As-built normal layer spacing and the full h ladder still require measurement. The stage-1 radial meshes failed the proposed quality threshold.

| Incidence | Triangles | Scalar P2/P1 DOFs | Min angle | Min scaled quality | N1 relative velocity / pressure vs Nstar at 0.04 |
|---|---:|---:|---:|---:|---:|
| 0° | 18,198 | 82,451 | 15.24° | 0.387 | 1.66e-6 / 3.41e-7 |
| 8° | 18,394 | 83,333 | 13.98° | 0.295 | 1.63e-6 / 3.44e-7 |

The oriented geometry, one-hole topology and boundary coverage passed the proposed admission. Each FEniCSx arm took two 0.02 steps from rest. The velocity and pressure were finite, imposed traces exact and weighted weak divergence around 1e-15. Drag, lift, quarter-chord moment and separate upper/lower Cp witnesses are preserved. No startup metrics were borrowed from the cylinder. An independent NGSolve FP64 full-Newton startup on the identical meshes and boundary conditions reached 0.04 with two corrections per step. Against FEniCSx Nstar, relative FE velocity discrepancies were 1.069e-13 and 1.064e-13 and pressure discrepancies were 9.83e-16 and 9.74e-16 at 0° and 8°. Load, Cp and pressure arrays are retained. Independent facet quadrature at 0.04 gave absolute net flux below 1.4e-17 across both angles and all three solvers. A paired 0° symmetry run, signed load scales, absolute near-zero floors, dense mass-balance checks, independent full-horizon reference scores, separation and downstream wake profile remain required. Require three spatial and time refinements, then the proposed 40-unit horizon, at least five cycles for periodic phase statistics, and a documented outer-domain sensitivity. Low-Re NACA studies justify testing incidence and wake sensitivity. Their domains/forcing do not provide direct truth for this particular ramp. [Original low-Re study](https://open.metu.edu.tr/handle/11511/38357) · [Stage 1 qualification protocol](#d3-same-boundary-remeshes-and-general-geometry)

This establishes geometrical portability and short solver operation. General-geometry accuracy or autonomous reliability cannot yet be inferred. NACA 2412 and square obstacle runs remain conditional.

## D4 — Parallel execution and accelerators

The selected executor exposed three schedulable CPU IDs and a two-CPU cgroup quota, 8 GiB of cgroup RAM, no configured host swap, and roughly 7.5 GiB free overlay space at intake. There was no exposed NVIDIA, AMD or other GPU compute device. Peak RSS is process high-water or sampled aggregate RSS as identified in the worker receipt. Request time includes setup, solve, projection and saved outputs. Offline acceptance scoring is recorded separately.

| L8 startup arrangement | Median elapsed per group | Median worker CPU time per group | Peak aggregate RSS | Throughput relative to 1×1 |
|---|---:|---:|---:|---:|
| One single-thread worker | 3.702 s | 3.592 s | 317 MiB | 1.000× |
| One two-thread worker | 4.254 s | 4.963 s | 335 MiB | 0.870× |
| Two concurrent single-thread workers | 5.768 s | 9.634 s | 631 MiB | 1.284× |

Two runs per arrangement used the same eight-step waveform and output contract in reverse order, one MPI rank per trajectory and single-thread BLAS. The two-worker run used separate affinity sets. All eight startup requests passed offline scoring against the verified level-8 archive. Serial and two-worker native seals matched bitwise. The two-thread arms had distinct byte seals with comparable errors and passing physical gates. The pair's throughput efficiency was 64.2% of linear scaling. Approximate booked core-hours per prefix from median group wall were 0.00103, 0.00236 and 0.00160, respectively. Each paired prefix consumed about 1.34× the serial CPU-seconds. Benefit is aggregate startup throughput under this quota. No full autonomous rate or independent I/O-contention attribution is established.

The level-4 manufactured partition probe passed on one rank. Both two-rank attempts in this particular DOLFINx 0.10.0 / PETSc 3.25.6 / MPICH 5.0.1 environment terminated with a PETSc-reported segmentation signal on rank 1, including a retry on the OFI TCP transport. This blocks distributed qualification here. It does not invalidate Stage 1's differently provisioned one- and two-rank result. Isolate topology creation, global ID gathering and ownership/reduction separately in a debug MPI build before scaling. The active evolved DFG path uses COMM_SELF.

The CPU PETSc 10,000-unknown manufactured FP64 probe produced a true relative residual of 6.03e-13 and relative solution error 1.05e-12. This is a scalar control. The historical Stage 1 Radeon result was a sparse FP64 component probe and its transfer-inclusive case was slower than the CPU counterpart. GPU Navier–Stokes and GPU graph speedups remain unmeasured here. No CPU capability result establishes GPU availability.

### GPU experiment package

Use the included PETSc capability and graph scripts on a device with published FP64 characteristics and inspect the actual compiler, driver, support libraries and runtime. Select an explicit PETSc AIJ implementation and ensure the device vector types agree. Kokkos can target a host backend, so an implementation string is insufficient evidence. Time synchronized readback plus full request. Provision 16 GiB VRAM and 32 GiB host RAM initially as estimates, then admit based on measured factor/preconditioner and graph allocation. Record GPU peak device memory separately from allocator-managed graph memory. [PETSc 3.26.2 GPU roadmap](https://petsc.org/release/overview/gpu_roadmap/)

Next use the frozen DFG mixed operator fixture, essential trace and true residual checks. Compare the FP64 CPU MUMPS maintenance baseline, explicit GPU sparse Krylov/preconditioner configurations, and any compatible device assembly. Establish mixed-block stability and comparable nonlinear corrections before claiming GPU request speed. Retain host assembly, transfers, linear solve, preconditioner setup, nonlinear residual, output projection and file serialization time separately. cuDOLFINx is an assembly extension with version constraints. It does not make the existing MUMPS or SciPy SuperLU path device-resident. NGSolve's documented GPU matrix-free tutorial demonstrates operator application. A mixed Navier–Stokes solve and compatible preconditioner remain separate work. [cuDOLFINx source](https://github.com/bpachev/cuda-dolfinx) · [NGSolve 6.2.2608 matrix-free GPU tutorial](https://docu.ngsolve.org/nightly/i-tutorials/unit-5.6-gpu/matrixfree.html)

Colab/Kaggle GPU availability and notebook lifetime vary. Store verified chunks after every bounded segment, reclaim scratch only after a checked copy, and use a VM with persistent scratch if the full staged history cannot fit. [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## D5 — Solver roles and numerical comparison

| Role | Decision | Scope |
|---|---|---|
| Gold reference | FEniCSx Nstar provisional discrete reference, independently challenged by equivalent NGSolve | The verified level-16 archive is admissible for implementation comparison. Continuum-level gold status is on hold pending controlled spatial, temporal and outlet uncertainty. |
| Production teacher | No winner admitted. Advance serial staged N1 first under the numerical protocol | This is the lowest-risk performance candidate based on matched historical DFG results and current cloud restart/split feasibility. Guarded Newton or converged Nstar remain alternatives. |
| Independent verifier | Full-Newton NGSolve | The step-516 witness validates the same PDE/discretization over the resumed prefix. Full wake, histories and geometry performance still require qualification. |
| Online baseline | Serial FEniCSx N1 in qualified scope, Nstar convergence control | Use comparable complete requests on matched hardware, including preparation, diagnostics, serialization and tail latency. |

The selected equal-mesh FEniCSx wake experiment integrates four 5 ms steps from the same verified two-state archive history at 6.000 s. This diagnoses local one-correction error on a developed wake. N1 residuals were approximately 1e-6, while Nstar reached about 1e-13. Complete request wall was 18.34 s and 25.66 s respectively (1.40× for this single archive-seeded pair, including seed preparation). Both arms passed the frozen same-time FE and physical limits over this window. N1 velocity and pressure errors were 1.47e-6 and 1.72e-5 in relative FE norm. The N1 scientific waiver on nonlinear residual is meaningful only when matched independent field, force and rollout measures pass. The saved N1 samples and two-state wake window support its current DFG use. The historical one-correction NGSolve wake failed while the two-correction and full-Newton variants have different provenance. Keep algorithmic correction count, tolerances, preconditioner and library efficiency separate.

NGSolve reproduces the discrete original problem on observed prefixes, and full implicit convergence makes it a strong verifier. Direct timing of its eight-step resumed region against another code's from-rest region would mix physical phase, backend, residual tolerance and output policy. Best full validated backend throughput remains open. Fixed one-correction sufficiency beyond the existing DFG scope is unresolved. Compare N1, Nstar and a guarded arm when a wake/remesh or refinement uncertainty gate fails. Freeze a dimensionless residual and mass/trace budget calibrated on independent references. Escalate when residual reduction, linear acceptance, nonlinear progress or physical checks fail. Record correction tail and fallback frequency and include all fallbacks in complete-request latency.

Cross-code comparison classes
- A — Original Taylor–Hood Laplacian/conormal FEniCSx Nstar and full-Newton NGSolve on the same mesh/timestep. FEniCSx N1 is a one-correction approximation evaluated against that discrete target.
- B — A finite-volume comparison could enter this class after an equivalent natural outlet and load definitions are demonstrated with matched physical startup. No retained FVM arm earned this classification for a performance ranking.
- C — Retained OpenFOAM v2412 and SU2 8.5.0 pressure-outlet variants change the boundary model. OpenFOAM's 5 ms trial failed before one second and smaller-step variants had force/pressure gaps. SU2 startup showed inlet/mass and pseudo-time convergence concerns. Removing a pressure offset cannot convert fixed pressure and return-velocity prescriptions into natural traction. Inspect nonorthogonality, mapping, integrated inlet mass and actual boundary data before longer trials. Fluent was unmeasured. [OpenFOAM v2412 outlet conditions](https://api.openfoam.com/2412/group__grpOutletBoundaryConditions.html) · [SU2 8.5.0 configuration template](https://github.com/su2code/SU2/blob/v8.5.0/config_template.cfg)

## D6 — Portable data, capacity and economics

The Stage 1 native-series prototype was exercised on the Stage 2 level-16 eight-step from-rest native spool. It published one static checksummed mesh and four two-frame chunks with a transactional completion manifest. A lazy subset returned exact values and physical times. The grouping guard rejected one split-crossing physical case and one sealed-geometry leak. The diagnostic prefix is explicitly ineligible for training. Production still requires an audited catalogue that verifies complete physical identities, units, solver provenance, pressure datum, force definitions, diagnostics and source seals across backends. The existing exact P2/P1 mapping is the canonical native bridge. Version any graph tensor mapping independently and check graph-to-native reconstruction on all admitted meshes.

Measured L16 diagnostic sizes: 540,312 native bytes/state, 4,322,496 raw bytes over eight positive steps, 3,757,079 compressed chunk bytes, 349,981 deduplicated mesh bytes, 892,286 checkpoint bytes, 1,834 diagnostic bytes and 1,734 manifest bytes. Early-prefix native compression was 1.15×. Do not apply that ratio to late wake, other backends, graph views or a production storage guarantee. Float32 raw casting violated the 1e-12 trace bound in retained samples. Reapplying the exact analytical trace in float64 gave passing sampled field/force/flux/divergence scores. This qualifies the audited sample conversion only.

Field payload per state for L8 / L16 / L32 is 155,968 / 540,312 / 2,015,432 bytes in FP64 and half in FP32. Separate integration steps from stored cadence. Eight seconds has 1,600 solved steps at 5 ms and 3,200 at 2.5 ms. The Stage 1 table text says 1,600 saved states for every mesh. Its 50, 100 and 200 trajectory storage numbers actually match saving L32 at 2.5 ms and the other levels at 5 ms. This is a material planning distinction.

| Campaign | L8 / L16 / L32 | 5 ms all, FP32 GB | L32 2.5 ms, FP32 GB | Mixed cadence combined FP64 + FP32 GB |
|---|---|---:|---:|---:|
| 12 | 8 / 4 / 0 | 2.73 | 2.73 | 8.18 |
| 25 | 15 / 8 / 2 | 8.55 | 11.78 | 35.34 |
| 50 | 30 / 15 / 5 | 18.29 | 26.35 | 79.05 |
| 100 | 60 / 30 / 10 | 36.58 | 52.70 | 158.10 |
| 200 | 120 / 60 / 20 | 73.15 | 105.40 | 316.19 |

Values are decimal GB of uncompressed positive native fields, excluding projected copies, reactions, graph arrays, working scratch, retry evidence, and checkpoints. The mixed 200 case already exceeds the proposed 300 GB ceiling when retaining both precisions. A pilot fits the field-payload scenario if the reported quota is actually available. The service, free quota and expiration were not verified. Drive/Google One storage, Google Cloud Storage and compute entitlements are separate. [Google One storage](https://one.google.com/about/) · [Google Cloud Storage](https://cloud.google.com/storage)

Campaign generation time cannot be inferred from the cloud's eight-step replicas. For budget sensitivity only, assume 0.25 / 0.5 / 4 one-core hours per qualified L8 / L16 / L32 trajectory. This costs 4 / 15.75 / 35 / 70 / 140 one-core hours for the table. Those are planning placeholders, including no verified retry or copy rates. The observed L32 2.5 ms native advancement averaged 4.37 s over two startup steps and yields a naive 3.88-hour integration-only extrapolation. It omits changing wake cost, output, repeated setup and qualification and cannot establish the teacher budget. Historical 608.8 s N1 and 989.8 s Nstar eight-second integration measurements have a different environment and scope. Replace scenario assumptions with validated full request times and rejection statistics before any campaign. Booked hours equal provisioned cores times wall hours. For transfer budgeting, 1 GB at a measured sustained 10 MB/s would take 100 s before hash and retry costs. Actual transfer rate and cloud spend were not measured, and no paid service was used.

For local Linux, CPU VMs, Colab and Kaggle use the isolated pinned solver environment where compatible, run from local scratch, then atomically seal chunks and transfer using the approved persistent provider. Verify destination hashes before deleting scratch. For repeated learning reads benchmark chunk sizes and cache behavior and retain only selected gold references in float64 indefinitely. Keep same physical-case identity across related remeshes, seeds, timesteps, segmentation, and precision views. Split entire physical groups and keep independent geometry and parameter holdouts. Changing BVP or pressure datum requires a new scientific target and suitable reference. Quantization, lossless compression or reorder can be a verified representation migration. A new graph map or changed integration target invalidates affected model artifacts.

## D7 — Defensible PIGNN architecture

The primary hypothesis is a standalone two-level narrow graph rollout with exact essential trace insertion and a mesh-native continuity constraint. Use area-weighted pooling from fine P2 nodes to graph aggregates, directed geometric context and coarse communication to expand the physical receptive field. A separate P1 pressure head retains the natural traction datum and an explicit pressure-availability channel. Use two chronological velocities with physical dt/history control and reconstruct on native mesh DOFs. The untrained transport prototype measures a cheap graph route and exact FE velocity projection as an upper-cost consistency control. Hidden-message antisymmetry is insufficient for mass conservation. A cheaper future nullspace construction or mass-constrained correction needs its own parity and timing measurements. [MeshGraphNets v4](https://arxiv.org/abs/2010.03409v4) · [MultiScale MeshGraphNets](https://arxiv.org/abs/2210.00612)

| L | Untrained median model plus aggregation | Median prepared startup request | Cold setup plus first request | Peak host RSS |
|---|---|---|---|---|
| 8 | 5.6 ms | 31.5 ms | 1.42 s | 347 MiB |
| 16 | 14.0 ms | 108.5 ms | 5.86 s | 752 MiB |
| 32 | See per-stage JSON | 1.05 s | 51.47 s | 2,899 MiB |

Prepared profiling includes features, device transfer where applicable, model including aggregation, native reconstruction, exact FE continuity projection, trace/flux/divergence and force checks, and in-memory compressed serialization. It omits persistent file I/O and runtime fallback. Cold projection factorization dominates L32. The synthetic state intentionally provides no accuracy evidence, and arbitrary untrained pressures can fail physical metrics. Do not turn these substep timings into a 2× speed claim. Measure same-horizon prepared and cold requests with true rollout and matched classical output. Include peak RSS/VRAM and P95, guard checking, failure rate and fallback cost. A GPU port of only the graph retains the CPU projection bottleneck.

Evaluate only two candidates initially. The primary is a native-target standalone multiscale dynamics model constrained by analytical trace and continuity. The secondary is a separately measured delegated fallback when the learned state or uncertainty guard fails. Charge the entire correction or classical solve to fallback latency. The historical dense correction graph and coarse autonomous evolution failed feasibility or accuracy checks, so they remain controls. Geometry-informed operator methods remain research alternatives if the narrow graph lacks long-range pressure or wake phase fidelity. Keep exact pressure datum and Cp/force supervision in training.

Use mass-weighted velocity and pressure objectives and fixed-scale signed pressure-difference and pressure/viscous load histories. Monitor trace, weighted divergence, net flux, signed lift crossings, peak phase and amplitude, rollout energy and tail failures. Fit normalization on train only. A precision-view change requires a checked no-drift conversion. Any changed BVP, pressure datum, teacher target, graph map, cadence/time integration or boundary recipe must receive appropriate versioned identities and invalidate affected normalizers, checkpoints and model acceptance. Preserve immutable float64 native parents.

## D8 — Training and deployment admission

| Gate | Decision | Smallest decisive next evidence |
|---|---|---|
| Numerical teacher | NO-GO for broad use | Independent full level-16 wake under both backends with valid same-time phase and load diagnostics. Resolve h/dt uncertainty and late outlet sensitivity. |
| Initial training data generation | NO-GO | A scoped, independently qualified physical-case family and separate sealed L8/L16 test cases. Diagnostic generation is permitted and was exercised. |
| Small scientific PIGNN pilot | NO-GO | Freeze teacher/error-budget and graph contracts, validate saved fields through user-selected full rollout windows, and pass prepared/cold inference budget. |
| Large dataset expansion | NO-GO | Measure qualified throughput, real label costs, storage and transfer, and a learning curve that supports expansion. |
| Production training | NO-GO | Resolve the prior gates and obtain separate user authorization. No training ran here. |
| CPU deployment | NO-GO | Demonstrate ≥2× median complete-request throughput with accuracy, reliability, fallback and tail-latency gates against a matched qualified N1 control. |
| GPU deployment | NO-GO | Demonstrate synchronized FP64/precision qualification and measured end-to-end benefits on a specified GPU and comparable hardware allocation. |

Provisional pilot once admitted: up to 12 verified L8/L16 trajectories using physically diverse parameter/geometry groups, not time windows counted as independent samples. An exact count is unsupported before coverage and per-case costs are known. The original 8 L8 / 4 L16 allocation is a cap scenario with no L32 requirement. Reserve a whole geometry family and parameter groups before fitting anything. Use predefined priors and held-out uncertainty checks. Stop on continuity or trace violations, wrong load sign or pressure datum, drift over late output, or failure to beat the qualified complete-request budget. Progress to 25, 50, 100 and 200 only when the prior learning curve identifies the next sample allocation. Include confidence intervals across physical cases rather than across correlated time frames.

# Exact diagnostic readings

## Level-16 developed-wake seeded comparison

This comparison starts from identical archive states at 6.000 s and evaluates four subsequent 5 ms steps. The observable columns report normalized RMS errors in the frozen screen. Flux, trace and divergence columns report maxima.

| Arm | Relative FE velocity | Relative FE pressure | Drag | Lift | Signed Δp | Trace | Absolute flux | Weak divergence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | 1.47e-06 | 1.717e-05 | 2.877e-07 | 3.053e-06 | 6.818e-06 | 0 | 1.943e-16 | 1.803e-14 |
| Nstar | 1.32e-13 | 1.008e-12 | 1.002e-14 | 1.338e-13 | 1.643e-13 | 0 | 1.943e-16 | 1.781e-14 |

## Independent NGSolve prefix rescoring

The interrupted interval retained saved frames through step 509. The restarted interval began from the sealed step-508 checkpoint. The repeated step-509 fields agreed exactly. All frozen checks on both saved intervals passed.

| Saved steps | Relative FE velocity | Relative FE pressure | Normalized drag | Normalized lift | Signed Δp | Trace | Absolute flux | Weak divergence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 503–509 | 1.07e-11 | 1.667e-11 | 1.316e-13 | 2.77e-11 | 1.534e-12 | 5.221e-15 | 5.551e-17 | 4.369e-14 |
| 509–516 | 1.101e-11 | 1.664e-11 | 1.268e-13 | 3.21e-11 | 1.541e-12 | 5.288e-15 | 5.551e-17 | 4.425e-14 |

## NACA startup flux

Independent facet quadrature at 0.04 s gives the following signed net fluxes. All configurations had a total prescribed upstream flux of approximately −0.00894 in the case units.

| Incidence | N1 | FEniCSx Nstar | NGSolve |
|---|---:|---:|---:|
| 0° | 1.041e-17 | -1.735e-18 | 1.735e-18 |
| 8° | -1.388e-17 | -1.735e-18 | 1.736e-18 |

## Measurements at a glance

- **Frozen discrete-reference outlet reversal** is available at `plots/reference_outlet_reversal.png` in the research handoff ZIP.

- **Startup and output-processing worker memory** is available at `plots/startup_memory.png` in the research handoff ZIP.

- **Manufactured scalar convergence replay** is available at `results/convergence/convergence.png` in the research handoff ZIP.

# Experiment and evidence ledger

Process-level receipts in the reproducibility package include precise wall and CPU times, exits, limits, sampled memory, and diagnostic output. A refused process has no runtime or memory measurement for the requested workload. Empty optional logs are retained as receipts where applicable.

| Experiment or receipt | Evidence or status | Wall (s) | Peak RSS (MiB) |
|---|---|---:|---:|
| `chain-smoke/steps_0001_0002/integration` | complete | 4.922 | 224.2 |
| `chain-smoke/steps_0001_0002/postprocess` | complete | 4.440 | 206.8 |
| `chain-smoke/steps_0003_0004/integration` | complete | 3.883 | 226.2 |
| `chain-smoke/steps_0003_0004/postprocess` | complete | 4.044 | 207.1 |
| `geometry/case_0` | complete | 9.744 | 488.0 |
| `geometry/case_8` | complete | 9.750 | 470.2 |
| `geometry/case_R1` | complete | 33.491 | 534.1 |
| `geometry/case_R2` | complete | 34.328 | 540.4 |
| `level16/cold9` | complete | 6.902 | 394.1 |
| `level16/inline` | complete | 20.175 | 871.5 |
| `level16/native` | complete | 9.117 | 390.3 |
| `level16/postprocess` | complete | 10.866 | 610.6 |
| `level16/restart9` | complete | 4.991 | 397.0 |
| `level32/cold3_5ms` | complete | 17.153 | 1019.6 |
| `level32/native_2p5ms` | complete | 15.373 | 1011.8 |
| `level32/native_5ms` | complete | 23.241 | 1007.6 |
| `level32/post_2p5ms` | complete | 65.880 | 2734.8 |
| `level32/post_5ms` | complete | 43.153 | 2737.5 |
| `level32/restart3_5ms` | complete | 10.135 | 1007.7 |
| `level32_admission_refused/native_2p5ms` | refused · insufficient memory headroom | — | — |
| `level32_admission_refused/native_5ms` | refused · insufficient memory headroom | — | — |
| `ng-airfoil/workers` | complete | 18.722 | 1143.8 |
| `ng_502_534` | failed · host reserve | 80.158 | 516.3 |
| `parallel/pair_0` | complete | 6.509 | 631.2 |
| `parallel/pair_1` | complete | 5.026 | 629.7 |
| `parallel/serial_0` | complete | 3.816 | 317.3 |
| `parallel/serial_1` | complete | 3.589 | 315.6 |
| `parallel/threads_0` | complete | 4.897 | 335.1 |
| `parallel/threads_1` | complete | 3.612 | 334.9 |
| `restart-ng/ng_508_516` | complete | 80.740 | 511.2 |
| `wake/N1` | complete | 18.342 | 849.3 |
| `wake/Nstar` | complete | 25.663 | 847.3 |
| `frozen_DFG_archive` | cryptographic and original scientific verifier replay | — | — |
| `N1_retained_fields` | independent rescore of saved sample cadence | — | — |
| `N1_Nstar_1232_Ryzen` | historical artifact-verified Stage 1, not newly executed | — | — |
| `Nstar_1600_Raw` | historical summary only, raw missing | — | — |
| `FVM` | historical partial and failed, changed physical boundary | — | — |
| `geometry_topology` | executed frozen mesh quality | — | — |
| `archive_outlet_reversal` | recomputed every twentieth saved frame | — | — |
| `graph_forward` | executed CPU untrained diagnostic | — | — |
| `GPU_DFG` | unmeasured, device not exposed | — | — |
| `dataset_native_prefix` | executed diagnostic only | — | — |

# Research state — Stage 2

**Production and pilot training remain NO-GO.** Cloud work advanced the numerical admission and reproducibility gates, including level-32 staged solves, exact archives, renewed independent NGSolve scoring, same-boundary remeshes, and graded NACA startup. The open gates are predominantly full physical-horizon evidence, discretization uncertainty, and economics rather than solver installation.

## Priorities in order

1. Resume NGSolve full Newton from the new source-matched step-516 checkpoint. Carry forward the 500-step historical pressure history, the Stage 1 step-502 checkpoint, the independently scored new segment, and all parent hashes. Produce dense same-time fields and separate pressure/viscous loads through 8 s. Its approximately 10 s/step continuation rate suggests hours, so run on a persistent CPU VM under a bounded segment cap.
2. Extend L32 N1 and Nstar startup to matched 24-step prefixes. Use separate native and output processes. The 5 ms native third-step restart is verified. Target 16 GiB RAM and 20 GiB scratch first and measure long-run peaks and per-step costs before a full wake.
3. Run controlled fixed-dt spatial and fixed-mesh temporal sequences with shared physical times, fixed boundary polygon sensitivity, unshifted force phase and outlet reversal. A finer temporal arm needs a versioned code and protocol update.
4. Qualify original and R1/R2 autonomous wake, then admitted NACA meshes using same-problem independent references through the case-specific horizon. Start guarded Newton experiments only when a case localizes an N1 quality or stability failure.
5. Resolve the distributed probe fault before MPI benchmarking. Compare paired one-worker and multiworker full validated throughput after teacher admission. GPU work starts with verified device support and the manufactured control, followed by the actual mixed block.
6. Freeze a pilot dataset, sealed splits, versioned native/graph contracts, accuracy and performance budgets. Expand only after measured generalization.

## Preserved evidence

The inventory records experiment classes, raw evidence pointers, failed attempts and open gates. The package has compact source transfer, specifications, independently produced results and selected checkpoints. The large immutable releases can be downloaded by the replay script. Source code from the user's checkout was preserved outside the Stage 2 harness. No remote push, dataset upload or training ran.

# Source and large artifact fingerprints

- Repository `https://github.com/MohnishDhangar/PhysGraphNets.git`
- Public numerical base `8a17f4ca39fbb5cff465823336e10b0f88310e76`
- Recovered Stage 1 branch `5c27c546a6252f04e3e4648b5244f0645023dbd1`
- NGSolve restart worker Git revision `ebb92db825fe3554f1beed4d9545e0ad9b2bfe23`, worker SHA-256 `8bdbc9760ac5edd90cebe317be70f8afd99900c88d6cf1f11055ab23df7b49ea`
- Prior independent audit source `d6d1f57bf8552e5da9f8665ac660c96f2792e026`
- Public main and the two full-handoff tags resolved to `316252034f11812cc69bbef98fbe22e050cbd70e` at intake.
- New Stage 2 standalone harness files are individually fingerprinted in this archive. No modifications to the recovered numerical source were used.
- [Stage 1 full release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage1-handoff-full)
- [Original Work release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/work-handoff-complete)
- [Immutable level-16 DFG TAR release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/reference-dfg-level16-dt0.005-v1)
- The reference and Work raw N1 files remain in releases. The package's `scripts/fetch_inputs.sh` pins release hashes and `protocols/reference-members.sha256` pins reference contents.

# Replay and continuation

All instructions use Linux x86-64. Make a new working tree with sufficient scratch. Different package versions and runtime resources require a new environment receipt.

```bash
export HANDOFF="$(pwd)"
export ROOT="/absolute/path/to/new/research-run"
mkdir -p "$ROOT/results" "$ROOT/reference"
sha256sum -c "$HANDOFF/SHA256SUMS"
git clone -b reference-dfg-level16-dt0.005-v1 \
  https://github.com/MohnishDhangar/PhysGraphNets.git "$ROOT/research"
git -C "$ROOT/research" bundle verify "$HANDOFF/source/PhysGraphNets_Stage1.bundle"
git -C "$ROOT/research" fetch "$HANDOFF/source/PhysGraphNets_Stage1.bundle" \
  refs/heads/research/stage1-dfg:refs/heads/research/stage1-dfg
git -C "$ROOT/research" checkout --detach 5c27c546a6252f04e3e4648b5244f0645023dbd1
git -C "$ROOT/research" worktree add --detach "$ROOT/ng-source" ebb92db825fe3554f1beed4d9545e0ad9b2bfe23
bash "$HANDOFF/scripts/fetch_inputs.sh" "$ROOT/inputs"
tar -xf "$ROOT/inputs/physgraphnets-dfg-level16-dt0.005-reference.tar" -C "$ROOT/reference" \
  level16_dt0.005/trajectory.npz level16_dt0.005/manifest.json artifact_audit.json
(cd "$ROOT/reference" && sha256sum -c "$HANDOFF/protocols/reference-members.sha256")
```

Set `FULL_STAGE1=1` when downloading to include the 1.88 GB consolidated Stage 1 archive. Verify its member SHA-256 using `scripts/verify_zip.py RELEASE_SHA ZIP_PATH`. It carries the Level 8 TAR for independent startup throughput scoring. Work-release nested inputs carry the original cross-code producers and scores.

Use a CPU Conda environment created from `environment/fenics-tested-linux-64.explicit.txt`. If the runner cannot build from the explicit lock, solve with Conda's conda-forge channel, `python=3.12 fenics-dolfinx=0.10.0 mpich petsc=3.25.6=real* scipy pytest`, and export the resolved versions. The tested environment has `DOLFINx 0.10.0`, `PETSc 3.25.6`, `MPICH 5.0.1`. The separate NGSolve venv uses `pip install -r environment/stage1-ngsolve-requirements.txt numpy==2.5.5 scipy==1.18.1`. Add Gmsh 4.15.0 for mesh generation. The graph profiler uses a compatible separately installed Torch and was tested with the executor's CPU Torch.

```bash
export PYTHONPATH="$ROOT/research/src" UCX_TLS=self MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export P="$ROOT/fenics/bin/python"
export NG="$ROOT/ng/bin/python"
export REF="$ROOT/reference/level16_dt0.005/trajectory.npz"
(cd "$ROOT/research" && "$P" - "$REF" <<'PY'
import json, sys
from pathlib import Path
from physgraph.experiments.flow_m3_reference import verify_reference
config = json.loads(Path('configs/experiments/flow_n1_m3_level16.json').read_text())
print(json.dumps(verify_reference(config,Path(sys.argv[1])),indent=2))
PY
)
unzip -p "$ROOT/inputs/PhysGraphNets_Work_Handoff_Complete.zip" n1_crosscode_rerun_result.npz > "$ROOT/n1_result.npz"
"$P" "$ROOT/research/scripts/replay_stage1_dfg.py" "$REF" "$ROOT/n1_result.npz" "$ROOT/results/n1-rescore.json"
"$P" "$ROOT/research/scripts/replay_stage1_dfg.py" "$REF" "$ROOT/n1_result.npz" "$ROOT/results/float32.json" --float32
"$P" "$HANDOFF/scripts/run_dfg_suite.py" "$ROOT" "$P" level16
"$P" "$HANDOFF/scripts/run_dfg_suite.py" "$ROOT" "$P" level32
"$P" "$HANDOFF/scripts/run_dfg_suite.py" "$ROOT" "$P" wake
"$P" "$HANDOFF/scripts/run_dfg_suite.py" "$ROOT" "$P" parallel
"$P" "$HANDOFF/scripts/score_stage2.py" refinement "$ROOT/runs" - "$ROOT/results/refinement.json"
"$P" "$HANDOFF/scripts/score_stage2.py" backflow "$REF" - "$ROOT/results/backflow.json"
"$P" "$HANDOFF/scripts/dataset_probe.py" "$ROOT/runs/level16/native/request" "$ROOT/runs/diagnostic-dataset" "$ROOT/results/dataset.json"
```

Keep projected output on a volume with >=1 GiB reserve and separately check the request-directory total. The postprocessing launcher writes projected files under the request tree. The postprocessing receipt's local disk monitor counts its own monitor/receipt tree, so reserve projected-file space proactively. For longer DFG work the included `continue_dfg.py` stages one from-rest segment per invocation, validates history hashes, then atomically publishes a chain record. A four-step, two-segment L8 replay was exercised. Keep failures intact and create a fresh attempt or recover it explicitly. Neither the 8 s L32 application nor asynchronous storage has been exercised. Include >=16 GiB RAM and >=20 GiB scratch as initial provisions before promoting L32.

```bash
"$P" "$HANDOFF/scripts/continue_dfg.py" "$ROOT/research" "$P" "$ROOT/l32-campaign" \
  --level 32 --dt .005 --target 1600 --segment-steps 16 --wall-s 240
"$NG" "$HANDOFF/scripts/run_ng_segment.py" "$ROOT/ng-source" "$NG" \
  "$HANDOFF/checkpoints/ngsolve_step000516.npz" 516 532 "$ROOT/runs/ng_516_532"
"$P" "$HANDOFF/scripts/score_stage2.py" ng "$ROOT/runs/ng_516_532/request" "$REF" "$ROOT/results/ng_517_532.json"
"$NG" "$HANDOFF/scripts/graded_airfoil.py" "$HANDOFF/protocols/airfoil_mesh.json" "$ROOT/runs/graded-naca"
"$P" "$HANDOFF/scripts/run_geometry_suite.py" "$ROOT" "$P" "$HANDOFF/scripts"
"$NG" "$HANDOFF/scripts/ng_airfoil_startup.py" 8 "$ROOT/runs/graded-naca" \
  "$ROOT/runs/geometry/case_8/request/Nstar.npz" "$ROOT/runs/ng-airfoil8"
```

Advance the complete-run segment targets only after the earlier bounded gates and after provisioned runtime/scratch checks. The included node/edge geometry test and PETSc scalar probe can be run on GPU with a compatible Torch or GPU-enabled real float64 PETSc respectively.

```bash
"$P" "$HANDOFF/scripts/petsc_device_probe.py" "$ROOT/results/petsc_cpu.json" --backend cpu
# Run on a compatible GPU machine with explicit CUDA-enabled PETSc and record its driver/VRAM.
"$P" "$HANDOFF/scripts/petsc_device_probe.py" "$ROOT/results/petsc_cuda.json" --backend cuda
"$TORCH_PY" "$HANDOFF/scripts/profile_multiscale.py" "$ROOT/results/graph_l16_gpu.json" --device cuda --level 16
```

Do not treat the manufactured scalar matrix as the mixed DFG workload. See [D4](#d4-parallel-execution-and-accelerators) for the remaining GPU profile phases, [D7](#d7-defensible-pignn-architecture) for the training hypothesis and [D8](#d8-training-and-deployment-admission) for stopping rules.

# Artifact map

- `EXPERIMENT_INVENTORY.json` lists each new or historical evidence record.
- `SCIENTIFIC_GATE_STATUS.json` records the status of each qualification gate.
- `results/` holds field scores, benchmark records, test logs, memory receipts, and failure logs.
- `checkpoints/` contains sealed DFG level-8, level-16, and level-32 states and NGSolve steps 502, 508 and 516.
- `source/` contains the prerequisite-bound Git bundle and source fingerprints.
- `scripts/`, `protocols/` and `environment/` hold the replay, experiment and runtime specifications.
- `SHA256SUMS` verifies the contents of the original research package.

This report consolidates the completed Stage 1 handoff and the already executed Stage 2 investigation. No additional simulation, GPU benchmark, or training run was executed to prepare the report.
