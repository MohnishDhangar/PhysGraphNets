# CODING-AGENT HANDOFF — Implement the next flow PIGNN milestone

**Project:** `MohnishDhangar/PhysGraphNets`  
**Starting code:** `research/flow-acceleration-review-20261128` (audit base `33383548f9f40d33450273c3d997a8783dd6e16c`; verify branch HEAD on arrival).  
**Read first:** `AGENTS.md`, `docs/architecture.md`, `docs/pignn_mesh_contract.md`, `docs/technical_decisions.md`, `docs/validation/17_common_mesh_model_screen.md`, `docs/validation/18_research_review_20261128.md`, `docs/validation/19_independent_pignn_audit_20261128.md`, `configs/experiments/flow_model_screen.json`, and `configs/qualification/cylinder_oseen_refinement_01.json`.  
**Operating objective:** Deliver the *first reproducible, well-tested engineering milestone* toward an offline-trained, mesh-general **physics-informed graph surrogate** for 2D incompressible transient flow. The target is **accepted complete-request time** faster than the best accuracy-qualified numerical method, not a model-only stopwatch. Accuracy and conservation take priority over raw inference speed.

> You are an implementation agent. Make code changes and run tests in a new working branch. Do not edit the existing validation reports as if their prior results were new results. Do not run an unbudgeted 3,200-step or five-trajectory full qualification job. Stop and report blockers precisely. You may not report passed tests or physical improvements you have not measured.

## A. What is established and where to look

- The historical ~17.5 h single run / ~44.2 h whole qualification estimates were **startup extrapolations** from the old repeatedly refactored MUMPS/BDF2 path (`fem/flow_linear_solver.py`, `fem/navier_stokes.py`, `experiments/flow_stream.py`), not measured level-16 runtimes. `fem/split_flow.py` and `experiments/cylinder_split.py` prepared/reused scalar Oseen operators to deliver a **measured 41.43 min full level-32 8 s run**, which passed published summary/peak-time checks only. Level-16 full Oseen was 11.44 min and failed peak lift at 10.04% error; independent all-time BDF2 and refinement qualification are outstanding.
- `models/flow_model_screen.py`, `training/flow_model_screen.py`, `experiments/flow_model_screen.py`, `evaluation/flow_model_screen.py` and `tests/test_flow_model_screen.py` implement a bounded **level-8**, two-window CPU screen. Fine Oseen plus native mass-orthogonal velocity projection passed 1.93/2.44 s startup/wake; fine BDF2 passed 10.65/24.13 s. Direct local graph took 0.99/1.03 s but failed pressure, velocity, lift, divergence/other accuracy gates. These are *local architecture adaptations*, not reproduction of stock NVIDIA/DeepMind/PhyMPGN/CFD-GCN models.
- The present screen uses **2 training geometries, width 16, 6 epochs, and teacher-forced one-step labels at 0.02 s**. `ScreenGraphNetwork.forward` does not explicitly multiply increment by `dt`. `laplace_rk2` is not a physically discretized Laplace–Beltrami operator. The prepared `FlowGraph` knows the outlet pressure nodes but `impose` only fixes velocity; determine scheme-specific pressure datum before changing behavior. Coarse reconstruction alone was ineffective because coarse wake initialization/evolution was already inaccurate.
- Existing reusable infrastructure: `fem/stokes.py` (`taylor_hood_space`), `fem/flow_operators.py`, `fem/flow_transfer.py` (`field_mass`, interpolation), `fem/velocity_projection.py`, `evaluation/flow_model_screen.py` (`ScreenChecks`, FE-relative field and observable tests), `io/flow_archive.py`, `io/manifest.py`, mesh/case definitions, and test fixtures. Avoid duplicating validated FE mathematics or replacing an independent reference with a learned prediction.
- Study public patterns **as inspiration**, not blind dependency installation: [NVIDIA PhysicsNeMo vortex shedding](https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/vortex_shedding_mgn) (128 latent, 15 stages, u/v/p output), [DeepMind MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets), [BSMS-GNN](https://github.com/Eydcao/BSMS-GNN), [PhyMPGN](https://github.com/intell-sci-comput/PhyMPGN), [Kim et al. solver-in-the-loop closure](https://arxiv.org/abs/2307.13533). Do not add PhysicsNeMo, CUDA, Triton or an external GNN package without an explicit, recorded dependency/phase decision. Preserve the no-GPU baseline.

## B. Scope: implement now, defer later

**Implement during this milestone (M1):**

1. An explicit, tested **general tagged flow mesh/P2-P1 state contract** and dataset/trajectory split manifest for known and unseen meshes; do not attempt universal PDE families or arbitrary unsupported 3D geometries.
2. A configurable, deterministic, **stronger direct encode–process–decode graph** with residual message-passing, physical feature normalization, an explicit time-step update, exact essential velocity trace, native P1 pressure output, and physically valid pressure handling.
3. A minimum reproducible **teacher-forced + short unrolled training pipeline**, with FE-aware supervised and optional physics losses, finite-gradient tests, checkpoint metadata and strict train/validation isolation.
4. An independent **evaluation runner** that reuses existing `ScreenChecks`/FE norms and the prepared Oseen/BDF2 controls; reports accurate *failed* outcomes as failures. Include a bounded CPU smoke run on existing small meshes and time-stage profiling. Add an inexpensive same-geometry remesh and held-out-geometry split check if data permits; otherwise implement the contract and mark lack of data explicitly.
5. Documentation, manifest/schema, exact commands, artifact locations and a concise M1 results report including all attempted runs and failures.

**Defer unless M1 evidence warrants a separate reviewed phase:** prolonged/full level-32 unrolled learning, mass-orthogonal projection every time step for all cases, BSMS multi-scale, differentiable coarse Oseen closure, GPU training/kernel work, cross-PDE/3D generalization, and a claim of ≥2× qualified speedup. You may sketch and profile a projection integration without committing a full new solver. Full Oseen numerical qualification is a distinct experiment requiring its own resources and frozen protocol.

## C. Implementation work packages and acceptance tests

### WP0. Inventory, safety and protocol pinning

1. Start from a clean working tree; inspect `git status`, current tests, optional dependencies and the precise commits. Create a feature branch, e.g. `feature/flow-pignn-m1-contract-rollout` (do not overwrite research branch or main).
2. Confirm `pyproject.toml` currently lists numpy/scipy/matplotlib, with Torch used by optional screen modules; use optional imports guarded for non-Torch baseline. Before adding any GNN/physics/dependency, write a short ADR in `docs/` explaining scope and why the existing optional Torch path suffices. There should be no new mandatory GPU or ML dependency.
3. Freeze/reuse `configs/experiments/flow_model_screen.json` without modifying its previous result interpretation. Pin the input archive/checkpoint SHA, geometry IDs, boundary tags, P2/P1 DOF ordering, pressure availability and exact requested times. Do not train or tune on the held-out DFG evaluation trajectory or its independently archived BDF2 states. If the original reference archives are unavailable, build a tiny synthetic/training fixture and **do not** label it scientific validation.
4. Write down the scheme-specific pressure convention: Oseen is specified as a **zero outlet trace** in `configs/qualification/cylinder_oseen_refinement_01.json`; independent monolithic BDF2 may use a different natural traction/gauge convention. Determine what can be compared directly, including pressure datum, pressure differences and outflow formulation. Do not unconditionally pin all pressure arrays to zero at the outlet.

**WP0 evidence:** a short recorded decision plus inventory of accessible data and references. The M1 run cannot proceed to numerical ranking if any input/reference identity is ambiguous.

### WP1. State, mesh and graph adapters

Preferred modules, unless a cleaner existing extension avoids duplication:

- `src/physgraph/datasets/flow_pignn.py`: `FlowMeshSample`, `FlowState`, chronological trajectory reader and split builder. Honor native P2 velocities and P1 pressures; specify pressure at t=0 as absent or synthetic only when valid; validate frame times/units and area/orientation/tag consistency.
- `src/physgraph/models/flow_pignn.py`: `FlowGraphBatch` / `MeshGraphFlowNet`; a thin physical adapter should not depend on CLI or FEniCSx being installed for pure-Torch unit tests.
- `tests/test_flow_pignn_contract.py`: tiny CPU mesh/traces, curved-hole cylinder, unsupported tags/orientation, pressure basis/DOF shape, exact BC values at more than one time, deterministic graph construction, permutation equivariance for appropriately relabeled vertices, disconnected/invalid mesh refusal, and no label leakage.

Inputs should include dimensionless relative edge displacement, edge length, local element/dual volume or representative `h`, boundary type/normal or mask, physical `dt`, viscosity/`Re`, inlet/forcing controls, and normalized `u_t`, `p_t` with availability indicators. Keep edge geometry invariant under translation and mesh relabeling. Normalizers must be fit **only to training examples**, saved and hashed with checkpoints. Retain physical values for boundary imposition; never normalize them into a learned penalty.

**WP1 gates:** exact essential velocity trace (numerically exact to the stated tolerance); physically consistent pressure basis; no random vertex-ID dependence; graph feature finiteness; train/test identity disjointness.

### WP2. A defensible direct MGN-style core

Implement a residual encoder/processor/decoder with distinct node and edge features, per-step residual node/edge updates, configurable width/depth, and a pressure head whose P1 values are not inadvertently interpreted as independent P2 unknowns. Provide at least two capacity settings:

- **CPU CI/smoke:** width 16–32, depth 2–3, tiny domain and very short horizon.
- **Development candidate:** width 64–128, depth 8–15, run only with approved budget; record the exact effective parameter count and processor depth. Do not claim performance parity with official PhysicsNeMo because names resemble each other.

Advance velocity using a physical derivative: `u_next = essential_trace(u_t + dt * f_theta(...), t+dt)`; for pressure predict a well-defined gauge-adjusted P1 field or pressure increment with the correct discrete time interpretation. Make model behavior with varying `dt` explicit, enforce that a `dt=0` physical velocity update does not spontaneously advance it (after boundary times are held equal), and test all returned values for finiteness. If using a graph Laplacian, derive/test a genuine physical discrete operator via appropriate FE/cotangent/element data; do not call a hidden-feature difference a physical Laplacian.

Add `tests/test_flow_pignn_model.py`: tensor and state shapes, finite forward/backward, `dt` behavior, exact essential conditions, pressure projection/gauge tests consistent with WP0, deterministic state_dict load, and permutation equivariance. Include a test on two differently connected meshes of the same admissible geometry without assuming identical predictions before training.

### WP3. Training objectives and controlled rollout

Preferred `src/physgraph/training/flow_pignn.py` with an explicit training config, fixed seeds, bounded number of cases/epochs/horizon, logged loss components, guarded NaN/Inf failures, and a checkpoint containing model and optimizer versions, RNG, input geometry hash, normalization/training split ID and best validation metric. Add `tests/test_flow_pignn_training.py`.

Start with a supervised teacher-forced control so regressions are attributable. Then add an `unroll_steps` option (e.g. 2, 4, then 8) trained using **its own prior predictions**. Prevent gradient leakage through independent reference construction. Train loss candidates (each ablated):

`L = w_u * ||u - u_ref||^2_(M_P2) + w_p * ||p-p_ref||^2_(M_P1,gauge) + w_div * ||B u||^2_(M_P1^-1 or documented lumped surrogate) + w_force * ||[C_D,C_L,dp] - ref||^2_(published scales) + w_res * ||discrete momentum/continuity residual||^2_(documented units)`.

Here the pressure mass norm must respect the **reference's gauge/outlet convention**, and the weak divergence/force functionals should use validated FE objects. A differentiable FE term must have a test comparing its value against a standalone NumPy/SciPy implementation and checking autograd by finite difference on a very small mesh. Do **not** add residual terms merely for appearance: if physically defined residuals cannot be verified in M1, implement velocity/pressure/unroll first and report the physics loss as **pending**, not as physics-informed success. The essential trace should remain exact even when its loss weight is zero.

Data split rules: whole trajectory and physical geometry identities disjoint between train and scored test; do not split adjacent frames from the same run across train/test. Define separately (i) known-geometry new remesh and (ii) unseen obstacles / BC or viscosity. Use the existing two development cases only as a bounded smoke; propose (do not unbudgetedly generate) a larger multi-geometry, Re/h/dt-stratified dataset once M1 paths are functioning. Log label-generation runtime and data bytes as **offline** costs.

### WP4. Exact evaluation, latency and controlled ablations

Preferred `src/physgraph/evaluation/flow_pignn.py` and `src/physgraph/experiments/flow_pignn_dev.py`, with `scripts/run_flow_pignn_dev.py` **only orchestrating** the package and `configs/experiments/flow_pignn_dev_v1.json` recording every decision. Reuse existing testable evaluation code rather than reimplementing FE norms or forces.

For every attempt retain:

- Full native P2 velocities and native P1 pressures at **identical physical times**; explicit initial pressure availability and no reference truth reinitialization within rollout (unless the test is clearly labeled a diagnostic).
- FE mass relative velocity and pressure errors, normalized drag/lift/pressure-difference RMS histories, wall/cylinder/inlet velocity maximum error, net flux and weak divergence. Report maxima/quantiles and time-resolved errors, not only final frame MSE.
- Timer stages (use monotonic clock and synchronize accelerator if ever added): input read, mesh/map/feature construction, checkpoint load, numerical solve or forward rollout, projection/repair, checks, archive/output, fallback. Separate cold single request and persistent-worker amortized replay; raw measurements, median and p95 when sample size supports it. Include peak RSS, precision, CPU model and pinned threads.
- Arms on the same case: persistence, previous screen network, native coarse Oseen/interpolation (if data/solver available), improved direct MGN, optionally direct+unroll/physics ablation, fine Oseen and fine Oseen+projection, monolithic BDF2 independent reference. Do not run the expensive arms automatically in `pytest`.
- A **fast accuracy gate first**, speed rank only passing arms. Use locked level-8 screen limits: each field ≤0.05 FE-relative; each force/pressure observable ≤0.05 normalized RMS; exact boundary ≤1e-12; flux ≤0.00205; weak divergence ≤0.02; **at least 2× median full online time** in both the startup and seeded-wake short windows relative to fastest accuracy-qualified numerical arm. Mark any change from screen conditions or sample composition as a *new* experiment, not a retroactive win. Report p95/fallback separately for deployment judgement.

**Important:** a seeded developed-wake replay at t=6 s is not an eight-second cold-start surrogate run. Level-8 speed does not establish level-16/32 performance, and an untrained model's timing does not count as solver success. Profiles at levels 8/16/32 may use a **few-step** inference-only scalability diagnostic and must be labeled such, with no accuracy claims. If projection setup/solve takes more time than the graph saved, report that honestly.

### WP5. Integration and handoff

Add a `docs/validation/20_flow_pignn_m1_results.md` report (or next available numbered report if path already exists) with: exact commit/config hash, environment and CPU, reproducible commands, identity split, training budget, all run rows and errors, unknowns, test results, qualitative failure modes and whether the 2× gate passed. Record *pending* and *skipped* cases with reasons. Keep the prior historical screen immutable. If `docs/validation/20_...` collides with existing docs, choose a new unique name.

Do not commit checkpoint weights, huge datasets, generated `outputs/`, credentials, or sensitive data. Store tiny deterministic fixtures under `tests/fixtures` if needed and permitted. Add a brief architecture decision describing why native P2/P1 was retained and why multiscale/coarse hybrid was deferred or advanced.

## D. Test and execution contract

Run these from the project root with the project's supported environment and report each outcome; tests are part of the deliverable, not aspirational:

```bash
python -m pytest -q tests/test_flow_model_screen.py
python -m pytest -q tests/test_flow_pignn_contract.py tests/test_flow_pignn_model.py tests/test_flow_pignn_training.py
python -m pytest -q
python scripts/mesh_convergence.py --sizes 8 16 32
```

Add one configurable, deterministic *short* CPU smoke command of your own, such as:

```bash
python scripts/run_flow_pignn_dev.py --config configs/experiments/flow_pignn_dev_v1.json --smoke --output /tmp/physgraph_flow_pignn_m1
```

This proposed command is a **deliverable interface to implement**, not a command known to exist before M1. Limit smoke steps/epochs and wall time in config; avoid expensive numerical reference regeneration by default. Capture exit code, requested/actual steps, wall time, measured error (if reference is available), seed and manifest hashes. Add fixtures for missing optional dependencies where appropriate, and use `pytest.importorskip('torch')` only for truly Torch-dependent tests; it must not mask contract/test failures in a configured Torch environment. Never update reference files to fit a prediction.

If the standard mesh convergence demo or full suite cannot run due missing FEniCSx/MUMPS/other optional environment, report exact error and run every available non-optional and new targeted test. Do not claim it passed. Do not silently change numerical tolerances to create green tests.

For a **numerical full-run proposal**, separately state estimated CPU-hours, output GB, test isolation, retained numerical histories, and protocol hash. Obtain a decision before launching several long trajectories; the current task is the bounded engineering milestone.

## E. Acceptance checklist (all required for M1 completion)

- [ ] Checked read-only baseline and preserved `main`, research reports and frozen screen config.
- [ ] Mesh/graph flow state contract distinguishes P2 velocity, P1 pressure, pressure availability, outlet convention and exact essential traces.
- [ ] Feature/normalization design is physically scaled, invariant to node relabeling, and fitted only on training identities.
- [ ] Time-step-aware residual message-passing core, explicit `dt` semantics, deterministic CPU test, serialization.
- [ ] Bounded trainer with documented loss formula, optional verified FE physics residual, multi-step own-prediction unroll, identity-disjoint validation, finite gradients.
- [ ] Native same-mesh FE and force evaluator and full-request timer with independently archived truth; failures are recorded, not filtered away.
- [ ] Paired baseline/ablation observations (even if every graph is rejected) with precise steps, hardware, median and sample-size caveats.
- [ ] Unit tests, full `pytest`, mesh convergence demo and CPU smoke attempted; outcome/evidence logged.
- [ ] New versioned experiment config and M1 results/ADR; no generated large artifacts committed.
- [ ] Clear next go/no-go recommendation: (i) increase direct-model data/unroll, (ii) try Kim-style **coarse solver-in-loop closure** if wake evolution remains limiting, or (iii) try **BSMS** if accuracy is adequate but message-passing depth/latency fails at level 32.

## F. Final response required from the coding agent

Return a concise change summary with paths and commit/PR links, actual tests run and their pass/fail counts, a reproducibility manifest, bounded benchmark table with error/latency (or explicit missing-data blocker), newly observed accuracy/physics bugs and a ranked next experiment. State explicitly whether **any** PIGNN met the accuracy and 2× speed gates; if not, say **not qualified**. Keep numerical qualification and general-mesh runtime unresolved until measured.
