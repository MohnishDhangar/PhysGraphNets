# INDEPENDENT ALTERNATE AUDIT — PhysGraphNets flow PIGNN and general-mesh roadmap

**Date:** 28 November 2026  
**Status:** Independent desk/code audit and implementation recommendation; **not** a numerical qualification, new training run, or reproduction of external benchmarks.  
**Compared against:** `docs/validation/18_research_review_20261128.md` and `docs/validation/17_common_mesh_model_screen.md`, on `research/flow-acceleration-review-20261128` at `33383548f9f40d33450273c3d997a8783dd6e16c`.  
**Purpose:** State what is known, identify the real bottlenecks, distinguish measured outcomes from extrapolations, rank public building blocks, and define a testable flow-surrogate implementation plan.

## 1. Executive verdict and what the headline times actually measure

1. **The historical 40+ hour result is chiefly a numerical-workflow problem, not evidence that a 16-cell/level mesh is intrinsically that expensive.** The initial level-32 monolithic MUMPS trajectory was *extrapolated* at ~17.5 h from startup; the ~44.2 h estimate referred to several refinement and independent replay runs together. Neither is a measured single level-16 trajectory. The old code rebuilt/refactored coupled systems at Newton/time-step boundaries and re-created work at archive chunk boundaries.
2. **The replacement numerical solver already removes most of that bottleneck.** The measured full level-32 scalar Oseen run is **41.43 min** for 3,200 steps over 8 s, one CPU thread, 55,252 triangles, P2 velocity with 223,644 reported velocity DOFs, P1 pressure with 28,285 DOFs, ~1.20 GB peak RSS, and ~6.11 GB output. It passed the published *single-trajectory* summary and peak-time checks. It is **not yet fully qualified**: independent all-time BDF2 and the specified space/time refinement histories remain to be completed. Level 16 took **11.44 min** but failed the published peak-lift gate (10.04% relative error).
3. **The first graph surrogate is faster but not a solution yet.** On a held-out level-8 short-window common-mesh test, direct MeshGraphNets-*style* graph rollout took 0.99/1.03 s (startup/wake), compared with 1.93/2.44 s for the fastest accuracy-qualified fine Oseen with velocity projection; the graph **failed accuracy**. Startup FE-relative errors were about 48% velocity and 96.9% pressure, with ~91.1% wake lift-history error. Consequently, it has **zero qualified speedup** under the protocol.
4. **The laptop is a secondary contributor.** The architecture/solver and training designs explain the dominant gaps. A one-to-four-thread pilot improved 19.14 s to 16.75 s, only ~12.5%. A local Radeon pilot was slower than CPU because assembly/factorization and transfers remained. Hardware matters once a profiled, correctly formulated computation exists.
5. **No defensible full-level-32 or arbitrary-mesh PIGNN runtime prediction exists yet.** The trained graph has only been screened for two eight-frame level-8 windows, not a cold 8 s trajectory nor independent remeshes and held-out obstacle shapes. At the same output cadence, graph setup, 400 learned steps (if a 0.02 s stable step is justified), full P2/P1 output, projections and disk I/O must be measured rather than inferred from subsecond windows.

**Decision:** Keep the prepared Oseen/projection solver as the immediate engineering baseline. Develop a **direct, mesh-native, time-step-aware, boundary-exact graph model with unrolled training and true FE physics/observables**, then test a **coarse-solver-in-the-loop closure** and **multiscale graph** only if controlled evidence supports them. Do not replace numerical references or promise a universal speedup.

## 2. Evidence ledger and provenance

| Evidence | Value | Scope and interpretation |
| --- | --- | --- |
| Legacy MUMPS level-32 path | ~17.5 h | Startup-rate **extrapolation** for a single 3,200-step trajectory; not an executed full run |
| Earlier ~44.2 h claim | ~44.2 h | **Extrapolated aggregate** for a multi-run refinement/independent study; not one level-16 mesh |
| Prepared Oseen level 16 | 11.44 min | Measured full trajectory; peak lift 10.04% error, **failed** |
| Prepared scalar Oseen level 32 | 41.43 min | Measured full 8 s / 3,200-step CPU trajectory; published summary and peak time **passed**, refinement pending |
| Full level-32 runtime profile | 59.7% solve/factor refresh | 40.3% remains in assembly, checks, setup, output, and other work; see Amdahl estimate below |
| One- vs four-thread CPU | 19.14 vs 16.75 s | Bounded matched pilot, not whole-run scaling |
| Fine BDF2, level-8 short windows | 10.65 / 24.13 s | Accuracy-passing startup / seeded-wake replays, not full trajectory |
| Fine Oseen + velocity projection | **1.93 / 2.44 s** | Fastest **accuracy-qualified numerical** arm in the common-mesh screen |
| Fine Oseen without projection | 1.59 / 2.09 s | Faster but failed wake weak-divergence limit; cannot serve as passing baseline |
| Direct graph | 0.99 / 1.03 s | Failed field/force/physics gates; **not a valid qualified speedup** |
| PhyMPGN-*style* local graph | 1.61 / 1.62 s | Failed; does not evaluate the official upstream model or checkpoint |
| CFD-GCN-*style* coarse reconstruction | 1.45 / 1.45 s | Failed; cannot be treated as a published upstream result |
| Coarse Oseen + interpolation | 0.93 / 0.95 s | Failed; coarse wake already 36.7% FE velocity error at seeded 6 s |
| Exact-seed coarse diagnosis | 2.82% velocity, 3.11% pressure, 25.7% pressure-difference error | Diagnostic used restricted fine history, hence is **not** a deployable runtime result |

Sources of the in-repository measurements: [flow acceleration study](16_flow_acceleration.md), [common-mesh model screen](17_common_mesh_model_screen.md), and [research review](18_research_review_20261128.md). This audit inspected code and documented results; it **did not execute** another full cylinder trajectory, train an upstream network, or independently verify archived outputs.

## 3. Root-cause analysis: solver latency

### 3.1 Legacy solver: the largest historical cause

- `src/physgraph/fem/flow_linear_solver.py` (`mumps_solve`) creates a PETSc matrix, KSP/direct LU configuration and MUMPS solve machinery per call; repeated coupled Newton Jacobians are expensive.
- `src/physgraph/fem/navier_stokes.py` assembles/refactors large coupled P2/P1 saddle systems during BDF2/Newton evolution.
- `src/physgraph/experiments/flow_stream.py` previously recreated solver state at output chunks, throwing away prepared work. This is not a simple Python loop micro-optimization: direct sparse factorization cost and architecture of reuse dominate.
- `src/physgraph/fem/split_flow.py` and `src/physgraph/fem/oseen_projection.py` instead split the update, keep operators/state alive across chunks, and reuse a scalar momentum factorization for both velocity components where valid. The actual measured improvement is consistent with this diagnosis; scheme differences must **not** be mistaken for a mathematical equivalence proof.

**Upper bound from the measured profile:** If solve/factor time were accelerated by a factor `s` but the other 40.3% did not change, approximate time is `41.43 min * (0.403 + 0.597/s)`. At `s=4`, this is **22.9 min**, still only ~1.81× faster; obtaining 2× end-to-end speedup through that component alone requires `s > 6.15`. Faster sparse kernels, a GPU, or more cores must therefore be judged by *complete request* time, not kernel throughput.

**Numerical controls to retain:** persistent operators/factors, supported pressure datum, current residual, consistent BDF2/Oseen initial histories, exact nonzero trace, timestamped P1 pressure, finite-element force integration, and the independent BDF2 reference. Do not silently change pressure gauge to make a learned prediction score better.

### 3.2 Present graph model: the largest accuracy causes

| Current source/choice | Consequence | Corrective experiment |
| --- | --- | --- |
| `configs/experiments/flow_model_screen.json`: two train cases, width 16, 6 epochs, 0.02 s labels, two narrow training windows | Extremely low data, capacity and temporal coverage for wake dynamics; good for a screen, not robust trajectory learning | Identity-separated multi-geometry trajectories, developed wakes and controlled capacity/depth ablations |
| `src/physgraph/models/flow_model_screen.py`: one edge-message pass and shallow MLPs | Small local receptive field; pressure and cylinder force couple distant regions | Deep residual encode/process/decode blocks; later bi-stride multiscale after one-scale control |
| Direct `forward(..., dt)` adds increment without explicit `dt` scaling | Trained operator is tied to sampling interval; no consistent variable-step generalization | Predict a derivative or dimensionless increment and multiply by physical `dt`; test `dt→0` behavior |
| Branch named `laplace_rk2` adds hidden-feature differences | Difference of latent states is **not** the physical Laplace–Beltrami operator | If selected, use tested cotangent/FE-mass/mesh-gradient discrete operators and prove constant-field consistency |
| `src/physgraph/training/flow_model_screen.py`: teacher-forced one-step velocity/pressure MSE | Low one-step loss can conceal compounding rollout, divergence, force and pressure-difference failure | Scheduled unrolling, rollout loss, FE mass norms, weak divergence, integrated force/pressure losses |
| `FlowGraph.impose`: essential velocity enforced, but `outlet_pressure` not used | Possible pressure-datum mismatch/instability; requires scheme-specific audit | Verify reference pressure conventions first. Enforce applicable outlet trace or gauge, not a universal `p=0` assertion |
| Coarse-conditioned decoder trained on coarse Oseen states | Coarse evolution itself misses the wake; post-hoc decoder cannot reliably repair state/history | Train closure **in** coarse rollout, penalize downstream forces, compare against native coarse without learned correction |
| Model produces high-order velocity and P1 pressure but lacks intrinsic incompressibility enforcement | Cheap neural rollout needs a costly or approximate physics repair to pass weak-divergence gate | Start with exact trace; benchmark mass-orthogonal projection and a bounded divergence-cleaning alternative **including cost** |

These are code-grounded explanations and prioritized hypotheses, not proof of a unique causal contribution. Profile and ablate changes independently before attributing improvements.

## 4. General-mesh runtime: what can and cannot be inferred

For any mesh `G=(V,E)` with `N=|V|`, edge count `E`, width `d`, processor depth `L`, and `K` accepted surrogate steps, approximate online cost is

`T_request = T_input_mesh/FE_maps + T_graph_build + T_checkpoint_load + K*(T_GNN + T_constraints + T_physics_repair + T_diagnostics) + T_field_export + T_fallback`.

Dense MLP-style message passing has an illustrative cost of `O(K L (N+E) d^2)`; scatter/gather overhead and memory traffic, CPU vs GPU placement, mesh preprocessing, global projection solves, and P2/P1 lifting can dominate this simple bound. A numerical fallback destroys the apparent speedup unless its frequency is recorded. An *amortized* checkpoint load is only valid for a specified persistent-service request scenario.

The tested level-16 and level-32 cylinder meshes have 14,642 and 55,252 triangles (3.77×); node/edge counts and output volume similarly grow but precise GNN scaling has **not** been measured. A learned `dt=0.02 s` would need 400 accepted updates over 8 s versus numerical 3,200 at `dt=0.0025 s`, **only if** 0.02 remains stable, conserves necessary quantities, and passes force/field history gates after a cold 8 s rollout. The level-8 screen starts the wake from archived numerical history and therefore cannot answer this.

Test three distinct forms of generalization:

1. **Same PDE, known shape, unseen remesh:** independent triangulations with changed connectivity, density, grading and vertex ordering; not mere subsampling of the same graph.
2. **Same PDE, unseen shape:** held-out cylinder centers/radii, then more general obstacles with inlet/outlet/wall tags and mesh holes; stratify by Reynolds number and boundary data. Distinguish this from a solver for an arbitrary new PDE.
3. **Resolution/extrapolation:** levels 8, 16 and 32 with the same physical time grid; measure memory and p50/p95 complete-request wall time, field and observable errors at **every sampled time**, and safe fallback frequency. Test only geometries admitted by the mesh contract; 3D, higher-order imports, mixed materials, and radically new physics are not promised.

**Break-even must be against the fastest accuracy-qualified classical control**, which is presently projected fine Oseen on the short-window screen, not the slowest BDF2. Keep hardware, precision, output cadence, initial state and measurement boundaries identical. Training/data-generation costs should be reported separately along with a per-case amortization scenario, never hidden.

## 5. Public implementation comparison and adoption policy

GitHub metadata below was retrieved **28 November 2026**. Stars/forks are repository-wide community signals, **not** solver accuracy, throughput or quality of a pressure-gauge implementation; the NVIDIA and DeepMind repositories host many unrelated projects. In particular, do not compare their published different PDEs/hardware/datasets to the in-repo level-8 CPU screen as though they were the same benchmark.

| Project | GitHub stars / forks (retrieved date above) | Relevant implemented idea | Fit / caution | Recommendation |
| --- | ---: | --- | --- | --- |
| [NVIDIA PhysicsNeMo MeshGraphNet vortex shedding](https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/vortex_shedding_mgn) | 3,482 / 855 (whole framework) | Velocity **and pressure**, edge/node features, 128 latent, 15 message-passing stages; example trains on 8 A100 GPUs for 25 epochs | Different DeepMind dataset and GPU budget, not a ready-made native Taylor–Hood DFG solver; Apache-2.0 framework | **First architecture/training reference**, adapt ideas in existing package, not wholesale dependency |
| [DeepMind MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) | 15,313 / 2,913 (whole monorepo) | Original encode–process–decode, rollout, normalization/noise, mesh-derived graph | Original cylinder target/interface is not the project's P2 velocity + P1 pressure + traction/force contract; Apache-2.0 repository | Core conceptual baseline and reproducibility model |
| [BSMS-GNN](https://github.com/Eydcao/BSMS-GNN) | 71 / 13 | Bi-stride multiscale mesh topology and longer-range exchange | Extra preprocessing and potential cross-boundary erroneous edges; README discusses 2024 revision and incomplete functions; Apache-2.0 | **Second-stage multiscale ablation** if deep one-scale fails receptive-field tests |
| [PhyMPGN](https://github.com/intell-sci-comput/PhyMPGN) | 10 / 5 | Discrete Laplacian/physics encoding, boundary padding, integrator-in-the-loop | Different flow family, Reynolds numbers and computational setup; GitHub license metadata absent (README has MIT badge; verify actual legal terms) | Borrow tested *operators and losses*, not raw local `hidden[src]-hidden[dst]` as Laplacian |
| [CFD-GCN](https://github.com/locuslab/cfd-gcn) | 133 / 37 | A coarse numerical solve feeding learned fine reconstruction | Official task is steady compressible airfoil with SU2; coarse solve may consume online budget; license metadata absent | Only after coarse trajectory quality is fixed |
| [neuraloperator / GINO](https://github.com/neuraloperator/neuraloperator) | 4,005 / 951 | Geometry-aware operators on variable geometries | Additional library/representation and training burden, not guaranteed smaller latency than graph | Later cross-geometry comparator; MIT |
| [GraphGalerkin](https://github.com/Jianxun-Wang/graphGalerkin) | 61 / 20 | Weak-form Galerkin physics for graph learning | Different examples and GPL-3.0 license; adaptation/legal review needed | Mathematical reference, not a first dependency |

Other research worth reading: [MeshGraphNets, Pfaff et al.](https://arxiv.org/abs/2010.03409); [BSMS-GNN, Cao et al.](https://proceedings.mlr.press/v202/cao23a.html); [PhyMPGN, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/b83fae17d73b079b1b98ab200276db9f-Paper-Conference.pdf); [physics-informed MeshGraphNets](https://publikationen.bibliothek.kit.edu/1000171666/156010686) (thermal FE, not evidence of incompressible transient speed); [GraphGalerkin](https://arxiv.org/abs/2107.12146); [CFD-GCN](https://proceedings.mlr.press/v119/de-avila-belbute-peres20a.html); [Kim et al., solver-in-the-loop unstructured closure](https://arxiv.org/abs/2307.13533); [GINO](https://papers.neurips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html); [PETSc KSP documentation](https://petsc.org/release/manual/ksp/).

**Published upstream performance, carefully separated from our protocol:** PhyMPGN's [ICLR 2025 appendix, Table A.12](https://proceedings.iclr.cc/paper_files/paper/2025/file/b83fae17d73b079b1b98ab200276db9f-Paper-Conference.pdf) reports **17.57 s per cylinder-flow trajectory** for RK2 with **14.4 h of training**; Euler reports 8.98 s / 5.2 h, and RK4 34.99 s / 39.3 h. Its trajectories comprise 2,000 steps in a different Reynolds-number/mesh setup, trained with four RTX 4090 GPUs and evaluated on a single GPU. Table A.8 gives PhyMPGN cylinder MSE `2.14e-4`, `3.56e-2`, `1.25e-1` across the paper's three Reynolds-number groups, versus MGN `1.73e-1`, `2.17e-1`, `8.88e-1`. These are **paper-defined MSEs**, not native P2/P1 FE error, DFG drag/lift gates, or an end-to-end CPU comparison. The PhysicsNeMo example documents 128 hidden units, 15 stages, 8 A100 training devices and 25 epochs; its README does **not** establish an end-to-end DFG mesh timing comparable to ours. These differences, not a simplistic "published models are accurate and ours is slow" inference, should determine whether an upstream method is transferrable.

**Most useful combination:** NVIDIA/DeepMind for the strong **direct rollout baseline**, Kim et al. for **training corrections through their numerical rollout** when a coarse solve is genuinely useful, BSMS for **large-mesh receptive-field efficiency**, and PhyMPGN for properly discretized **physics encoding**. Keep all results on your own DFG pressure/force protocol; upstream paper timings are only contextual because they use different hardware, meshes, step counts and success definitions.

## 6. Proposed architecture: native-P2/P1 flow PIGNN, not a PINN per query

**Scope** is offline-trained, online-inference 2D incompressible transient flow on supported tagged triangulations, not per-new-mesh optimization. Keep a persistent numerical fallback and independent checks. Do not add an entire framework or accelerator-specific dependency before a documented phase decision.

1. **Canonical mesh/physics adapters:** Use `taylor_hood_space`, `FlowOperators`, `ScreenChecks`, `field_mass`, `field_interpolator`, and existing importer and case definitions. Track velocity P2 nodes, pressure P1 vertices, edge support, cell orientation/area, inlet/wall/cylinder/outlet tags, time-dependent Dirichlet trace, physical scales, viscosity and Reynolds number. Reject unsupported geometry or missing tags. Avoid encoding absolute vertex indices as features.
2. **State and output contract:** Maintain native `u_t` at P2 nodes, `p_t` at P1 nodes, and BDF2/one-step history needed by the selected model, with true timestamps and pressure availability. Lift/interpolate pressure only inside the encoder as required; return native P1 output. Set exact prescribed *velocity* values by construction; confirm pressure-gauge equivalence to the evaluation scheme before any outlet handling. Preserve force probes/definitions.
3. **Graph core:** Residual encode–process–decode with normalized physical relative edges (`dx,dy,|dx|, local h, area or dual mass, boundary geometry`) and state/control features (`u,p,dt,nu,Re,body load,BC type/time`); test 2–4 processors on CPU smoke and 8–15 with width 64–128 as separate budgeted candidates. Predict `du/dt` and compatible pressure update, explicitly apply `dt`. Benchmark true COO scatter overhead and an optional coarse latent level before claiming scale.
4. **Physics-informed training:** Teacher forcing is warm-up, not the objective. Add unrolled multi-step FE-mass velocity/pressure errors, properly normalized pressure datum, discrete weak divergence, mass/flux, boundary/initial consistency, and cylinder conormal drag/lift/pressure-difference history; weight losses with ablations and finite gradients. Build any differential/weak operator from physical FE matrices rather than hidden-message differences. A physics residual does not prove a stable long rollout. Use clean train/validation/test identities.
5. **Optional projection and hybrid:** Benchmark the existing mass-orthogonal velocity projection with exact traces on *every emitted frame* or whenever a specified policy calls it. Charge projection setup/solves and archive cost; compare against non-projected graph. If this erases speed, explore a less costly proven correction or train a closure inside the prepared coarse Oseen integrator, retaining an independent fine BDF2 reference.

## 7. Acceptance gates and falsifiable experiment matrix

**Locked short-window gates:** `configs/experiments/flow_model_screen.json`: FE-relative velocity and pressure each ≤0.05; normalized drag/lift/pressure-difference history RMS each ≤0.05; max prescribed-boundary error ≤1e-12; max net flux ≤0.00205; max weak divergence ≤0.02; ≥2× median online wall-time improvement **in each window** over fastest accuracy-qualified classical arm. Use at least the configured repeats, and add p95 no worse as a separate production decision criterion when repeats permit stable estimation.

**Independent numerical qualification:** `configs/qualification/cylinder_oseen_refinement_01.json`: levels 8/16/32, three level-32 timesteps, level-32 full independent monolithic BDF2 comparison at every solved time; published summary ≤3%, peak time ≤0.05 s, finest normalized histories ≤5%, independent field RMS ≤5%. The full 41.43-min Oseen run does **not** satisfy all these gates yet. Do not run the five long trajectories inadvertently in a unit-test suite.

**Suggested controlled experiments** (do not promote a variant without all applicable gates):

| Phase / arm | Proof sought | Comparator and failure signal |
| --- | --- | --- |
| A. Frozen fast numerical comparator | Reproduce projected Oseen short-window accuracy and timing with pinned inputs | BDF2; detect protocol drift and performance regressions |
| B. Direct MGN-style baseline | Stable rollout at native P2/P1, clean geometry splits; one model across meshes | Persistence, native coarse, projected fine Oseen; observe pressure/force/divergence |
| C. Add FE physics and unrolling | Quantify impact of each loss on long-horizon wake and conservation | Same architecture/data/budget with physics terms ablated |
| D. Coarse closure (conditional) | Repair coarse **evolution**, not only last-frame interpolation; preserve observables | Native coarse and direct graph, end-to-end costs including coarse solve |
| E. Bi-stride multiscale (conditional) | Better level-16/32 latency/receptive field without cross-hole edges | Same direct core, wall-time, memory and held-out meshes |
| F. Final general-mesh gate | Unseen remesh, unseen shape, cold-start full 8 s; no reference leakage | Independent BDF2 outputs, fastest accuracy-qualified classical, p50/p95 incl fallback |

Use a per-run JSON manifest with revision, config and input/checkpoint hashes, train/test identities, precision, hardware/threads, software versions, physical horizon, output cadence, peak RSS, wall-time decomposition, all errors, pass/fail decisions and failure/recovery status. Persist raw rows; never rank on training-set timings or cherry-picked frames. Exclude generated archives/checkpoints/`outputs/` from git.

## 8. Immediate execution order and stop conditions

1. First implement an **immutable common contract and tests** around mesh tags, P2/P1 lifting, pressure datum, physical `dt`, exact velocity traces, temporal grids, and permutation invariance. Build a pure data loader for archived independent numerical truth; make geometry/trajectory IDs auditable.
2. Implement a stronger **direct graph baseline**, training/rollout interfaces, checkpoint metadata, deterministic CPU tiny-mesh smoke, and independent FE evaluation; do **not** copy the complete PhysicsNeMo stack.
3. Add **FE loss and multi-step unroll** with gradient tests, then run a bounded development comparison against the current screen. First improve *accuracy*. A model that is 0.5 s but fails lift/pressure has no accepted solver value.
4. Profile each stage at levels 8/16/32 and report both model-only and request-inclusive time; isolate cost of global velocity projection. Run a cold full-horizon prediction only after bounded screen success. Consider multi-geometry and multi-resolution training capacity separately from CPU inference constraints.
5. If the direct model cannot pass long-range wake/pressure tests, branch to **solver-in-the-loop coarse closure**; if it passes but scales poorly, branch to **BSMS multiscale**. Both are experiments with independent stopping rules, not assumptions of success.

**Engineering stop conditions:** unsupported tagged mesh/pressure convention; unreviewed new model/GPU dependency; train/test geometry leakage; nonfinite state or gradient; failed exact trace/datum; output archive mismatched to the reference timeline; an apparent speedup that omits mesh setup, pressure projection, checks, output or fallback; and any use of numerical truth during prediction beyond the explicitly permitted initial condition. No learned model is qualified or general-mesh fast until these conditions and the accuracy-first gates are satisfied.

For an executable agent handoff, see [`docs/flow_pignn_coding_agent_prompt_20261128.md`](../flow_pignn_coding_agent_prompt_20261128.md).
