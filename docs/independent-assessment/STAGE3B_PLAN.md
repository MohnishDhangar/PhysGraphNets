# Revised Stage 3B: restartable CPU scientific qualification

**Status:** proposed execution specification, not executed on Kaggle. Read [ASSESSMENT.md](ASSESSMENT.md) first. Preserve PIGNN and FVM freezes. No paid resources or external private-data upload follows automatically from this document.

## B0 — evidence and execution contract, before long computation

Use the verified Stage 3A transfer commit `4ec8028fd3fad3883db24a9d2c2b954085a6dc57`, its prerequisite source and exact NGSolve producer `ebb92db825fe3554f1beed4d9545e0ad9b2bfe23`. Do not clone the release tag and assume it contains these experiments. Use Stage 2 for the mesh/protocol/reference links and original source dependencies. Retain immutable inputs.

Recover the 146 large field files listed in Stage 3A `ARTIFACT_TRANSFER.json` where relevant; verify existing hashes. Prioritize L32 steps 1–88, L16 full native/projected output, and NACA predecessor coverage. If they cannot be recovered, distinguish a valid continuation checkpoint from a complete evidentiary trajectory. Resume the chain when scientifically useful, while reporting missing intervals. Rerun only an interval or full independent witness that the final scientific claim actually needs.

Create a full run contract containing:

- Physical case ID, geometry coordinates/tags/hash, rho/nu, inlet/ramp/initial state, outlet weak form, dimensionality and pressure datum/availability.
- FE spaces, native DOF/basis maps, precision, integrator, exact integer step and dt representation, nonlinear/linear acceptance, preconditioner refresh policy.
- Force estimator and sign, normalization, pressure probes, quarter-chord/moment convention, native/projected field identity, sampling policy and scoring version.
- Numerical source tree fingerprint, wrapper hash, package/build lock, MPI ABI, CPU/thread configuration, input/reference/parent checkpoint digests.
- Output schema, expected byte counts, attempt ID, parent segment and completed-step range. Separate numerical method identity from environment provenance; a deliberate compatible backend change needs a new recorded branch and parity evidence.

Checkpoints must include the current accepted velocity/pressure and previous velocity at the correct physical times, with pressure absent at rest. Refuse mismatched mesh, dt, boundary/ramp, viscosity, source contract, field layout or checksum. Never bootstrap a claimed autonomous trajectory with future reference states.

### Required narrow engineering changes

These are future work, not changes made by this assessment:

| Existing limitation found in source | Required change before dependent experiment |
|---|---|
| DFG `geometry` only allows .005/.0025 | Explicitly version and test .00125; retain BE first step and BDF2 history rules |
| DFG `score` only accepts immutable L8/L16 references at .005 | Add controlled streaming same-mesh and validated cross-mesh/cross-dt scoring, with physical-time checks |
| NACA `advance` hardcodes .02 and caps at 2000 | Version dt and horizon; preserve old default and regression witnesses |
| NACA checkpoint identity omits some physical/source settings | Add full contract comparison and schema version; do not silently reinterpret old checkpoints |
| Raw spools append before final publication | Atomic segment manifest with byte counts and hashes; reject torn velocity/pressure pairs |
| Old plans use local absolute paths | Discover configured inputs once; resolve paths via manifest; stop on ambiguous duplicates |
| CPU selection reads topology/affinity without quota-aware scheduling | Admit by the minimum of affinity/topology/quota and aggregate memory/disk, not visible IDs alone |
| Force names can conflate estimators | Store explicit boundary-conormal, weak-reaction and symmetric-stress IDs |

Tests must include deliberate contract mismatch, interruption before/after a checkpoint, incomplete spool, restart overlap, positive orientations, nonzero trace, force convention and physical-time alignment. Run required repository checks for numerical changes; report optional dependency skips. Do not broadly refactor solvers.

## B1 — actual Kaggle admission

Use a private CPU notebook with accelerator None. Enable network only for verified dependencies/inputs when needed. Keep FEniCSx/PETSc and NGSolve in separate pinned subprocess environments. Do not mix a pip petsc4py binary with an unrelated conda PETSc/MPI. A lock describes the original tested environment, not proof that installation will succeed on Kaggle today.

Record CPU model, visible topology, process affinity, actual cgroup v1/v2 hierarchy and ancestor quotas, RAM limits/current use, swap, filesystem sizes/free space, notebook/session time limit and saveable output allowance. Read `/proc/self/cgroup` and mountinfo rather than assuming all limits live at `/sys/fs/cgroup` root. Record package imports, PETSc scalar/index types and external backends, MPI library version and NGSolve inverse support. Do not request four threads if the effective quota is two.

The official documentation advertises 20 GB saved working space and a staff announcement describes 12-hour CPU sessions; actual runtime/account limits govern. Do not assume 30 GB RAM or four real cores. [Notebook documentation](https://www.kaggle.com/docs/notebooks), [runtime announcement](https://www.kaggle.com/product-feedback/302908).

Proposed initial guards:

- One scientific worker; one BLAS/OpenMP thread until measured otherwise.
- At least 3 GiB effective RAM reserve for the notebook/environment, plus a measured worker bound. L32 native ~1.03 GiB and direct output ~2.74 GiB are previous process peaks, not total-machine admission guarantees.
- Stop and seal before effective RAM/disk reserve is consumed; no OOM-driven trial-and-error. Count page cache, descendants, and temporary output. Avoid summing shared RSS after fork as if it were entirely private memory; retain PSS/cgroup observations where available.
- Proposed total internal deadline: min(9 hours, verified platform limit minus 1 hour). Deduct setup time. Stop accepting new segments at least 45 minutes before that deadline, increasing the margin if measured scoring/export costs require it.
- Proposed durable-output ceiling: min(14 decimal GB, verified save allowance minus 4 GB). This is a conservative initial policy, not a platform guarantee. Add peak temporary compression and input copies to the budget.
- First target-machine segment is an environment/restart calibration, not a repeat scientific finding. No promotion if it cannot produce a sealed result and survive fresh-session reload.

Admit a segment only when `1.5 × measured segment estimate + measured seal/score time` fits remaining wall allowance and predicted output plus checkpoint/temporary storage fits the output ceiling. Use recent worst observed cost rather than startup average when entering a new physical regime. A late-wake KSP/iteration increase triggers readmission, not an assumption of constant cost.

## B2 — durable segmentation and recovery

Separate *checkpoint frequency* from *process lifetime*. A persistent worker can checkpoint every few minutes or configured accepted steps while retaining factors and mesh maps. Initially use a roughly 5-minute maximum-loss target, calibrated to actual step cost; also checkpoint at physical milestones and segment boundaries. Keep two verified generations. Never overwrite the only resumable state.

Each segment directory contains `run_contract.json`, `parent.json`, step/diagnostic JSONL, native FP64 field chunks, prescribed projected output if required, checkpoints, telemetry, scorer result and `COMPLETE.json`. Write the completion manifest last by atomic rename after flushing, hashing and checking counts. An interrupted attempt remains immutable and incomplete; resume into a new attempt directory from the latest sealed checkpoint. Do not append an uncertain tail to a complete segment.

For L32, paired native+projected state payload is 4,030,864 bytes per step. Thus 256 steps require about 1.032 GB and 512 about 2.064 GB before extra output. Start with one already-supported small calibration segment, then increase to 128–256 steps if measured bounds permit. Those are proposed chunk sizes, not mandatory new smoke runs. Longer processes and chunks can amortize setup; do not rebuild the expensive projection factor at every checkpoint.

A full 2.5 ms arm needs approximately 12.899 GB of these arrays, while a 1.25 ms arm needs 25.798 GB. Split arms and long chains across saved notebook versions. Keep previous outputs mounted read-only under `/kaggle/input`; write only current-session deliverables under `/kaggle/working`; use temporary scratch for environments and disposable processing. Do not recopy the entire accumulated chain into every output version. Do not reduce accepted output cadence to fit without a separately reviewed contract change.

**Persistence acceptance:** finish a short run, save a version, start a fresh session, attach the saved output, verify all hashes, and resume with overlap compared to an uninterrupted control. Save & Run All is a fresh execution with explicit starting inputs, not continuation of interactive RAM. A local checkpoint alone does not guarantee survival after an unsaved session disappears. Stay well inside session limits and verify saved versions before proceeding to the next segment.

## B3 — independent NGSolve closure first

Starting point: `raw/ng-516-524-exact/request/checkpoint_000524.npz` from Stage 3A. Verify its contract and exact producer. Keep the one-thread UMFPACK full-Newton control. The independently rescored 517–524 witness passes; do not rerun it unless needed as a target-environment restart overlap.

Advance to step 1600, t=8, in admitted segments. A planning estimate from the eight local steps is roughly 1076×(44.63/8) seconds, about 1.67 hours of similarly scoped work; the earlier Work rate implies about 2.94 hours. Neither is a Kaggle forecast. Measure a real segment and use it for admission; developed wake and scoring can cost more.

Retain every accepted step's native fields, signed pressure difference and forces, nonlinear and linear residuals, Newton/damping counts, trace, flux, weak continuity and timing. Compare at identical times against the frozen reference. Track outlet reversal and late-time events. Do not silently change predictor, tolerances or inverse midway through the reference chain.

Closure has two statements: (i) an autonomous from-rest chain reaches t=8 with verified checkpoint ancestry; (ii) independent field/observable comparison is complete over specifically listed times. Early mostly-pressure-only evidence does not become dense field coverage just because later segments are dense. Recover early raw fields or explicitly budget one required full witness only if the scientific claim needs it. Failed nonlinear acceptance stops the chain; preserve the last accepted state and investigate before changing its identity.

## B4 — L32 full dynamics and uncertainty

Do not repeat the completed 24-step local controls. Use valid N1 step-88 checkpoint ancestry at the matching dt where coverage is available. Continue 5 ms first into the wake and through t=8 with direct output acceptance. Keep dense diagnostics; monitor iteration/factor behavior and physical failures throughout. A seeded local Nstar comparison may diagnose an emerging error, but cannot replace a full independent autonomous control.

Qualify one full L32 Nstar control at 5 ms and compare fixed N1 on the same BVP/mesh/time grid. If N1's error consumes the teacher budget, use a separately versioned guarded adaptive-Newton candidate or Nstar teacher; retain the failed N1 result. Do not spend on full NGSolve at L32 by default when L16 cross-code and same-source L32 checks already isolate the relevant question.

Then perform controlled temporal refinement, initially 5→2.5 ms on L32 and the prepared .00125 path if needed for uncertainty/order. A three-dt L16 study can be a cheaper pilot, but it does not prove L32 temporal convergence. Every new-dt trajectory starts from rest or a proved compatible history of that same method; interpolating a coarser trajectory is not an autonomous fine-dt reference.

For space, create a fixed-polygon nested hierarchy or validated common-domain comparison. Reuse existing physical results only where geometry, dt, formulation and quadrature are genuinely comparable. Separate polygon refinement from interior refinement. Three systematically related spatial resolutions are needed for observed-order claims; no mandatory full Cartesian h×dt grid. Stop expanding when differences are dominated by a diagnosed other error or the available resources cannot resolve the claim.

Compute mass-weighted velocity and pressure errors with validated common-domain integration, time-resolved signed forces/probe differences, peak/event timing, trace/flux/weak divergence, regional wake and near-body norms, and representation error. Explicitly report near-rest absolute errors. Preserve the existing historical ceilings; apply the separately frozen tighter reference/teacher budget from the assessment as an initial proposal. Do not describe those budget numbers as experimentally established error bounds.

## B5 — outlet and remesh decisions

Evaluate kinetic-energy boundary transport and near-body/wake sensitivity in t=6–8. Keep the original DFG benchmark unchanged. An extended-domain case preserves local mesh quality and physical forcing but has a different case ID. Compare common physical subdomains and observables. Introduce an energy-stable boundary variant only if the evidence or intended external-flow scope warrants it; its labels remain separate.

Select one R1/R2 remesh in advance using quality/grading contrast and existing coverage, not the one with the most favorable result. Run an autonomous same-polygon wake comparison against its converged control and the common-domain reference. Proceed to the second only to test a remaining layout risk or substantiate the intended scope. Remeshing is not general-geometry proof.

## B6 — NACA qualification

Start from the sealed 0° and 8° step-48 checkpoints with the original physical contract and verified ancestry. Preserve 20 ms as a control. Before long runs, close force signs/moment origin/Cp datum and reflected-mesh symmetry checks; these are meaningful missing tests, not another two-step startup demonstration.

Advance the 0° control beyond the ramp, then prioritize 8° through t=4,10,20,40. Treat 40 as a review point. Use a predeclared steady-window trend criterion or settled-cycle amplitude/period/mean criterion; increase duration if the evidence remains transient and the budget permits. Distinguish long-term statistics from unshifted same-time trajectory accuracy. At near-zero lift/moment use justified absolute coefficient floors.

Run the most informative same-mesh Nstar/N1 comparison and an independent NGSolve witness over the claimed duration. Use actual near-wall normal spacing and separation/wake resolution, not cell counts alone. Perform controlled dt refinement .02/.01/.005 and a systematic spatial/geometry ladder where needed; add a 22.5-chord-domain comparison only as a distinct domain-sensitivity arm, preserving near-field mesh design. The exact ladder is frozen after cost calibration and before qualification results; no broad angle sweep.

If steady flow is not established or oscillations have not settled, report the horizon limitation. Do not force a literature shedding frequency, shift time to conceal phase error, or use high-Re turbulent data as truth. NACA2412, square obstacles and additional parameter families remain deferred.

## B7 — sustained CPU economics after the science is stable

On the actual CPU venue compare 1×1, 1×2 and 2×1 first; 1×4 or 2×2 only if quota and memory support them. Retain laptop evidence rather than rerunning its screens. Use complete already-qualified diagnostic trajectories, matched output and validated scoring. Alternate order; target three matched groups for the promising options, label fewer preliminary. Record the full range and failures; do not estimate p95/p99 from three trials.

Report complete wall, cold/setup/integration/postprocess/scoring/export, process CPU-hours, provisioned CPU-hours, accepted trajectories/hour, aggregate RAM/cache/scratch and rejected jobs. Count persistent export if it is part of the service contract. Select latency and throughput configurations separately. Do not extrapolate L8 results to L32 without a representative admitted measurement.

## Notebook and package implementation specification

This assessment supplies the plan, not tested executable Kaggle notebooks. The subsequent implementation should produce thin notebooks around the same CLI workers:

| Notebook | Role | Required exit artifact |
|---|---|---|
| `00_environment_validation.ipynb` | Resolve inputs, install isolated locks, inspect resources, exercise restart and save/reload | Signed/hash-identified environment and persistence receipt; admission decision |
| `01_ngsolve_continuation.ipynb` | Exactly one compatible continuation campaign | Sealed segments and chronological independent-score coverage |
| `02_level32_qualification.ipynb` | One selected mesh/dt/arm per configured campaign | Native/projected chunks, restart states, residual/force/accuracy ledger |
| `03_naca0012_qualification.ipynb` | One case and defined milestone interval | Loads/Cp/native fields and stationarity/convergence decision |
| `04_reference_convergence.ipynb` | Validate maps and score controlled h/dt/domain arms | Uncertainty evidence, estimator IDs, unresolved components |
| `05_parallel_throughput.ipynb` | Admit and benchmark the small scheduler candidate set | Matched complete-request/throughput results and failures |

User workflow: create private inputs and attach verified packages/reference; import environment notebook; select CPU and input paths; run admission and save/reload test; import only the selected campaign notebook; configure case/checkpoint/target through its configuration cell; Save & Run All; verify saved output and attach it in a fresh next session. Never paste the natural-language research prompt into a Python cell. No embedded tokens and no automatic public dataset creation.

Final Stage 3B handoff must include source bundle/prerequisites, exact environment locks, actual Kaggle receipts, run contracts, immutable segment inventory, hashes and reachable artifact locations, all failures, score coverage, uncertainty and scientific gate decisions, teacher/comparator recommendation and continuation commands. A complete manifest should make it possible to identify missing evidence without rerunning the solver.
