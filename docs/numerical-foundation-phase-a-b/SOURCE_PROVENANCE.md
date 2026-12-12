# Source and evidence ledger

The [pinned roadmap](https://github.com/MohnishDhangar/PhysGraphNets/tree/9837449e64960faef480147aaae8e70173d0295d/docs/roadmap-2d) is a design input. The Full archive is the execution witness. The historical [Stage 3A](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage-3a-handoff), [research](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage-3-research-handoff) and [teacher](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/PhysGraphNets_CFD_Teacher_Qualification_Findings_2026-12-11) release tags alone do not identify the worker code. In particular, the first and third tags resolve to 3162520, whereas the public Stage 3 research handoff resolves to aca75e1.

This branch starts at remote main 316252034f11812cc69bbef98fbe22e050cbd70e. The original working checkout 41327aa had untracked research ZIPs, closeout files and reports but no tracked modifications. It remains separate. The clean local qualification/ellipse-lift worktree at 4dac16471fbecb4dafebe60df36580b7ef7b5d85 descends from 3162520 through the numerical release, teacher and ellipse qualification branches. A wholesale merge would import unrelated changes including neural work and historical binaries. Commit 2ed9664 brings across the CPU teacher and its transitive dependencies. The numerical evidence does not depend on a remote 4dac164 ref.

The [source manifest](source_manifest.json) records SHA-256 for 16 archives, 10,162 internally listed files checked by streaming, and per-component digests. Counts include copies across handoffs. All 333 Python files in the historical src tree were compared with the R32-layout/source snapshot. The sole content delta is teacher/trajectory.py. The patch adds the canonical probes, degree-two basis check, per-step audit, observations journal, dense load split, refresh and timing counters. No equation, tolerance or accepted-state update changes. Seven files present in both trees differ from the snapshot and remain byte-identical to main. These are the scalar PIGNN dataset, training and experiment files, cylinder study, ROCm profiling and a separate Navier–Stokes verification module, listed in the manifest. Snapshot modules outside the required path remain in the historical worktrees.

## What runs

Paths below are relative to src/physgraph. Digests are executed SHA-256 prefixes. Each retained path has the same name here, with full hashes in the manifest. All rows refer to 4dac164 with the single observer delta above.

| File | SHA-256 prefix | Earlier use | Present verification and disposition |
|---|---|---|---|
| teacher/case.py | 9c4928e57830c9 | Ellipse controls | Reconstructed physical ID. Use explicit DT |
| teacher/mesh.py | 4ca75385814892 | F/R parent meshes | Strict MSH reader retained. Historical generation only |
| fem/stokes.py | 8ba31e6e7cefa1 | P2 sites | Native DOFs and polynomial checks |
| fem/split_flow.py | f0e58714d260d5 | DOLFINx storage | Keep layout and boundary prescription. Split evolution is a different method |
| fem/prepared_bdf2.py | c0e15ec09151c8 | Implicit residual | Keep mixed form |
| fem/coupled_oseen.py | d3be35b0035225 | BE/BDF and GMRES | Retain time setup, linear acceptance and natural pressure space |
| fem/nonlinear_wake.py | 503344b4db5f3d | N1 and Nstar | Authoritative step. Bitwise F32 prefix witness |
| teacher/diagnostics.py | be21879ce24c43 | Signed loads and integrity | Recomputed from native arrays |
| teacher/traction_audit.py | 3a36a9a602bf1d | Lift investigation | Independent Cartesian gradient and moment control |
| teacher/trajectory.py | b0a86c6604c002 | Executed F/R 1.25 ms | Keep observer and v1 frame reader. New segmented writer in foundation/trajectory.py |
| experiments/stage3b/seals.py | cad8c62dd1152f | v1 checkpoints | Keep atomic records and file verification |
| experiments/stage3b/geometry.py | aa583494f81ff3 | Stage 3B affine split | Reuse refine with new edge witness |
| experiments/stage3b/scoring.py | 0b6b46cc4b6975 | Historical intersection rule | Reuse Overlay on disjoint candidate tiles |
| teacher/labels.py | 30e7c0818e2b26 | Evolved and query readers | Preserve kind checks, add pinned intake |
| teacher/score.py | 2bf17b61f10f2f | Legacy total screens | Historical only. Use foundation/scoring.py and assessment.py for these reference screens |

## Recovery map

| Record | Recovered basis | Scope of new evidence |
|---|---|---|
| Stage 1 | 5c27c54 and Stage1_Handoff | Manifest verified, independent NGSolve environment located |
| Stage 2 | abfcc19, docs/PhysGraphNets_Stage2_Scientific_Handoff.zip | Extracted under stage2-evidence.zip, hash inventory verified |
| Stage 3A and 3B | Stage3A_Handoff, cf4f582 Stage3B_Kaggle | Archive inventory and later scoring controls |
| Stage 3C | 43706cd, Stage3_Closeout | CPU/GPU receipts only. No GPU replay |
| Numerical release | 13b4ac6, aca75e1 and compact release archive | Reconstructed benchmark CSV and status table |
| Teacher and ellipse | 51d4541, c3fb44b and qualification archives | Verified members and original 20 ms native control |
| Lift, Q32 and V32 | 4dac164 and lift worktree | Reintegrated FP64 corrected fields |
| F32 clock sequence and probes | Dedicated 5 ms, 2.5 ms, probe and 1.25 ms ZIPs and extracted directories | 5 ms source restored from the native directory, later fields from Full |
| R32 independent layout | Full SHA-256 7ee94921f5f90c821146111fa70cbc5f5a5368f901b84b2830985f5eca247e70 | 200 frames plus 2,001 dense samples |

The historical scripts require environment variables pointing into local sibling trees, apply overrides outside case.json and include reporter-specific time windows. Earlier 2.5 ms instrumentation lacks the later dense velocity probes. The split-flow JIT cache uses a fixed writable /tmp location. Use an isolated single-user Linux session. The solver imports DOLFINx, PETSc, MPI and UFL lazily and needs a real PETSc build with MUMPS. The base pip dependencies alone cannot execute it. No solver was copied out of a notebook. The restored evaluation/flow_pignn.py is a byte-identical copy of the 4dac164 numerical score and paired-latency helper, imported by experiments/flow_graded_coarse.py. It contains no model implementation. No training or inference was run. Historical NACA symmetric stress, pressure-constrained Oseen, split/projection, benchmark-only GPU code and experimental delivery remain separate. The standalone NGSolve witness and FEATFLOW are independent controls with specific supports. No equivalence to those methods on an ellipse is assumed.
