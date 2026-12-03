# Revised Stage 3C: capped GPU numerical feasibility

**Status:** proposed research plan. No GPU execution occurred in this assessment. PIGNN/FVM freezes remain in force. The current RX6500 hybrid approach is not approved for production adoption; its algebraic correctness evidence is retained.

## Objective and go/no-go rule

Determine whether a supported GPU implementation can reduce qualified numerical CFD or physical-projection cost with acceptable maintenance and memory requirements. A documented nonadoption decision is a successful research outcome. Do not require a full GPU CFD port merely to finish the stage.

Prefer a same-machine CPU/GPU comparison using the fastest qualified CPU configuration and identical accepted output. If hardware differs, report the result as a platform comparison and include the CPU allocation; do not call it pure algorithmic acceleration. No paid resource booking or price assumptions are authorized here.

**Proposed promotion criterion, frozen before timing:** at least 20% lower complete-request wall time (speedup ≥1.25), or a separately declared material memory/throughput benefit that enables otherwise infeasible qualified work. Require all scientific checks. Smaller benefits may be recorded but do not automatically justify a new maintained solver stack. Report cold and prepared requests, setup/build amortization, transfers, scoring/output and recovery. Test three alternating process-level comparisons for a promoted candidate, then one complete autonomous matched pair as preliminary evidence. Replicate the full pair before claiming a stable production gain.

## C0 — perform the algebra design on CPU first

Use Stage 3A's sealed startup and wake Jacobians and add a bounded L32/wake operator sample when Stage 3B produces it. Do not generate another trajectory just to reconstruct an already supplied fixture. Recover explicit free velocity/pressure index maps and verify matrix/vector hashes. The wake operator is significantly nonsymmetric and its pressure-pressure block is zero.

Controls: current CPU MUMPS, the original failed hybrid ILUT configuration for historical comparison, and at most two justified block candidates initially. No broad unreported optimizer sweep.

Candidate 1: FGMRES with block triangular/Schur factorization, velocity block approximately solved with supported AMG or inner Krylov, and a transient-aware pressure approximation. In the mass-dominated limit the Schur operator resembles `(dt/alpha) B M_u^{-1} Bᵀ`; in the diffusion-dominated limit pressure-mass behavior matters. A combination of pressure Laplacian and pressure mass inverse actions can be a starting hypothesis. Derive signs, scaling and auxiliary boundaries for this operator; it is not a universal drop-in formula.

Candidate 2: LSC or PCD only with an explicit implementation rationale and documented auxiliary boundary/nullspace treatment. PCD is attractive because it uses scalar auxiliary solves, but natural outlet conditions cannot be copied from a closed-cavity example. A preconditioner boundary is not a physical pressure boundary. If inner solves vary, use a flexible outer Krylov method.

Acceptance on frozen systems must include the original CPU solver's true-residual criterion or a scientifically justified equally strict comparison, unscaled and RHS-relative residuals, velocity/pressure block residuals, coefficient and FE-norm error, iteration count, memory and total setup+solve time. The old `||r||/max(1,||b||)` gate alone is not sufficient relative-convergence reporting for small RHS. Test more than one RHS/operator regime before promotion.

Stop a candidate on nonconvergence, invalid pressure/nullspace assumptions, memory breach or material failure of the unchanged operator checks. Do not soften the accepted physical solution to obtain a speed result. A CPU block method that is much slower may still merit GPU research only if a measured operation-level cost model shows credible recovery; record that hypothesis explicitly.

## C1 — hardware and installation, bounded

Use actual available supported hardware, not an assumed Kaggle GPU. Record PCI/device identity, available and total VRAM, driver/toolkit, architecture, FP64 support, memory bandwidth, CPU quota/affinity, host RAM/scratch, session lifetime and backend build options. A100/H100 or MI210-class devices are plausible FP64 choices if accessible; 16 GiB VRAM/32 GiB host RAM are planning allowances, not demonstrated minimum requirements.

Preserve the CPU environment. Build or obtain a pinned GPU PETSc/petsc4py stack in isolation. The DOLFINx extension must match its PETSc ABI. Prefer an already-supported container when the environment permits it. Do not assume Docker is allowed inside a Kaggle notebook. cuDOLFINx documents a DOLFINx 0.10.0/CUDA12 stack, but its actual image digest, MPI/runtime pairing and required forms must be tested. NGSolve device examples do not establish AMD or mixed-inverse support.

Suggested research cap: two hours for installation/capability work on a supported existing allocation; one documented remediation for an identified incompatibility. If essential operations remain unavailable, report BLOCKED with build logs and stop that platform. Do not rebuild the entire numerical environment repeatedly inside ephemeral sessions.

Use a scalar manufactured check only to validate a *new* installation. Then move immediately to actual mixed operators. Reject silent CPU fallback; record matrix/vector types and trace preconditioner/coarse-solve operations. Do not claim device residency from a CUDA/HIP matrix type alone.

## C2 — GPU algebra with realistic reuse

Port only CPU-accepted candidate operations using supported libraries. Keep static connectivity and reusable vectors on device; update values when the physical operator changes. Explicitly measure:

- context/JIT initialization and cold first request;
- CSR structure upload and value-only updates;
- RHS/history transfers and result readback;
- preconditioner construction, symbolic/numeric updates and reuse;
- resident SpMV, triangular/AMG operations, Krylov reductions and synchronization;
- host assembly, hidden host stages and allocator/VRAM peaks.

Synchronize timings and use host-observed end-to-end wall measurements. A norm barrier adds work; report it consistently rather than calling it pure SpMV. Test a short *sequence of changing operators* and relevant refresh cadences; repeating one fixed matrix 128 times is only an amortization diagnostic. Preserve exact residual/field checks after every solve. Record failure cost.

The local eight-application transfer break-even is a retained observation, not a universal requirement or a timestep prediction. Re-measure only for the new platform/operation. GPU ILU triangular application does not imply GPU-native factorization. Verify every required phase against traces and the chosen library build.

Proposed cap: four hours for at most two block candidates after installation succeeds. At that point choose promotion, a single specifically justified follow-up, or nonadoption. Do not defer a losing decision indefinitely by moving costs outside the timer.

## C3 — separate projection track

This track can proceed independently of the nonlinear GPU timestep. The constant consistent-mass KKT projection is a better reuse candidate than a changing mixed Jacobian, but CPU amortization is the baseline to beat.

First test the source-audit hypothesis on CPU: original vs normalized residuals; near-roundoff RHS; weighted continuity; correction mass norm; trace and force changes; direct parity. Evaluate a predeclared absolute+relative rule and a certified already-feasible fast path. An unchanged field can be accepted only under an explicit error bound/validated contract; never remove a physical constraint because the solve is expensive. This concerns numerical output projection, not PIGNN experiments.

Then compare persistent direct CPU factorization, CPU iterative Schur/KKT, and supported device Schur/KKT. Use consistent mass in the target operator. A diagonal mass may precondition it; replacing the target metric is a separate method. MINRES requires a symmetric operator and a symmetric positive-definite preconditioner; use an appropriate flexible method if inner actions violate those assumptions. Do not insert a mean-pressure gauge into the open-boundary physical problem.

Inputs: already retained startup and developed-wake fields, deliberately divergent nonzero-trace controls, and L32/NACA samples when available. Test multiple RHS without rebuilding fixed structure; record factor memory and batch/chunk effects. Promote only when direct-control fields, trace, weighted continuity and observable checks pass across the admitted regimes. The Stage 3A one-arm pass is insufficient for general adoption, and three normalized-residual rejections do not rule out corrected iterative design.

Proposed cap: four hours of targeted investigation excluding any already-authorized reference computation. If no advantage or memory-enabling result emerges, preserve CPU direct output and record the limitation.

## C4 — assembly and prepared timestep, conditional

Only after algebra/projection has a credible whole-request cost model, inspect supported GPU assembly. Compare original CPU and GPU residuals, Jacobian entries/actions, essential-BC elimination, quadrature and geometry maps using the exact forms. Keep current-time traces and Newton correction sign. Do not mix reduced quadrature, changed convection or precision into a backend comparison.

The four-core full L16 record has only about 48.3% in preconditioner setup+solve, giving an ideal solve-only ceiling near 1.93× before overhead. Use current complete phase measurements to recalculate the bound for each target workload. If unsupported CPU work and transfers already make the promotion target impossible, stop before integration engineering.

Integrate passing components into a separate numerical backend with the original N1/Nstar controls and unchanged physical target. Run bounded prepared startup and developed-wake windows from valid histories, then a from-rest progression. Retain all residual/trace/flux/force/pressure checks. These windows establish local behavior, not autonomous accuracy.

Proposed cap for the first integrated prototype: one working day on an existing admitted environment. A full custom kernel suite, new FE family, solver-framework migration or extensive matrix-free rewrite requires a new scoped decision; those are not hidden requirements of this stage.

## C5 — autonomous promotion

Require a qualified same-machine CPU control and sufficient output capacity. Run one complete L16 trajectory with identical mesh/dt/initial state/output and compare dense same-time fields, signed loads/probes, peak/event timing, trace/flux/weak divergence and nonlinear/linear residuals. Charge setup, all transfers, output and fallback/recovery. Preserve a verified CPU fallback, but count every use of it in GPU performance.

Only extend to L32 if measured memory/throughput makes the extension worthwhile and Stage 3B supplies the scientific comparator. Only extend to NACA after its reference/target is qualified; cylinder success is not geometry portability proof. Replicate promising complete comparisons before adoption. Do not present future graph-training acceleration as a benefit measured by this numerical stage.

## Closure categories and deliverables

| Outcome | Meaning |
|---|---|
| ADOPT WITH SCOPE | Qualified full-request benefit on stated hardware/build/cases, with regression and fallback contract |
| COMPONENT ONLY | Projection or another standalone numerical component qualifies; mixed timestep remains CPU |
| DO NOT ADOPT | Correct but uneconomical, or numerical candidate fails within a sound test protocol |
| BLOCKED | Required hardware/backend/build or reference unavailable; no broad scientific conclusion |
| DEFER | Larger scope is not justified by current cost/benefit or scientific dependencies |

Deliver capability matrix, pinned build/container identity, exact fixtures and maps, CPU/GPU source/config identities, original and scaled residuals, field/observable comparisons, synchronized timing decomposition, VRAM/host/scratch evidence, all failed attempts, scope-specific adoption decision and portable reproduction commands. Report platform limitations separately from algorithmic failures. A supported FP64 GPU is an experimental resource, not evidence of speed by itself.
