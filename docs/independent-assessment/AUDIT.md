# Audit, source trail and reproduction

## What was actually done

1. Read all 828 lines of the supplied 137,867-byte dossier, in sequential nontruncated sections, including historical appendices.
2. Retrieved Stage 3A release metadata through GitHub and its binary through the direct release URL. Independently hashed it and all 1,100 listed archive entries.
3. Independently hashed the retained pinned Stage 2 ZIP and all 268 listed entries. Inspected its reports, protocols, source identity, scorer, meshes/results register and checkpoints. Stage 3A includes the same Stage 2 archive identity.
4. Verified the Stage 3A incremental Git bundle against an existing prerequisite repository, reconstructed an isolated checkout at `4ec8028fd3fad3883db24a9d2c2b954085a6dc57`, and inspected its diff from Stage 1. Confirmed release-tag/source-revision distinction through the GitHub ref API.
5. Inspected Stage 3A report, CPU/GPU/L32 result records, gate status, transfer register, execution plans, source identity, selected receipts/logs, full L16 score, projection failures, selected restart/checkpoint formats, and exact solver/scoring/projection source paths.
6. Independently recomputed matrix residual/asymmetry quantities and ran one new bounded small projection diagnostic. No CFD timesteps were advanced.
7. Independently rescored the retained eight NGSolve fields at t=2.585–2.620 with the original FE scorer and rehashed its reference trajectory. The re-score used approximately 271 MiB peak RSS.
8. Independently evaluated divergence of the two retained L32 step-88 checkpoints. No direct factorization, projection replay, or CFD advancement was performed for this check.
9. Consulted primary solver/platform documentation and original numerical/airfoil research. Documentation assertions are separately labeled in the assessment; current PETSc web pages may describe 3.26.x while the recorded project binary is 3.25.6.
10. Prepared documentation and reproduction evidence only. No production numerical source, PIGNN, OpenFOAM or SU2 implementation was changed. No paid resource was used. Actual Kaggle/GPU execution and the new proposed numerical variants remain untested.

This is an independent selective scientific audit, not exhaustive replay of every bundled experiment. A full source review of every repository file was not claimed. The omitted raw sequences prevent a new all-step rescore of every reported result.

## Inputs

| Input | SHA-256 |
|---|---|
| Stage 2 ZIP | `eb167d7e58f15b633f9810cbb7d00ebd25fac70df97cc0825ea1b793e4e9d7e0` |
| Stage 3A ZIP | `5d7e63764bf4874fca839be160b62203b9cd56d483fbbb37587709033979b991` |
| Stage 3A Git bundle | `a5f080f59f401941ca08ca54f450fe811d8d865eb873175a3358b74646011b45` |
| Frozen L16 trajectory, rehashed while rescoring | `18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2` |
| Stage 3A eight-field NGSolve witness | `99606ae84d1c161a234670b8575082e354b2fb81077b1d56101b1a1537197461` |

Reference release: <https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/reference-dfg-level16-dt0.005-v1>. The large reference TAR was not newly downloaded or rehashed in this assessment; its extracted trajectory was rehashed. Do not confuse that scope with previous stages' TAR verification.

## Source locations inspected

All paths in this table refer to the recovered Stage 3A commit unless stated otherwise.

| Path | Audit relevance |
|---|---|
| `src/physgraph/fem/nonlinear_wake.py` | N1/Nstar predictor, correction sign, line search, residual tolerances, history commit |
| `src/physgraph/fem/coupled_oseen.py` | Right-GMRES/MUMPS and true linear residual control |
| `src/physgraph/fem/velocity_projection.py` | Original direct consistent-mass KKT and separate diagonal-mass method |
| `src/physgraph/fem/iterative_velocity_projection.py` | RHS normalization, MINRES, block preconditioner and rejection criteria |
| `src/physgraph/evaluation/flow_model_screen.py` | Actual boundary-conormal force and frozen score definitions |
| `src/physgraph/evaluation/flow_wake_lift.py` | Distinct volume weak-reaction method, pressure forces and event diagnostics |
| `src/physgraph/evaluation/airfoil_flow.py` | Symmetric physical-stress loads, moment and pressure normalization |
| `src/physgraph/experiments/stage1_dfg.py` | Allowed dt, restore checks, staged output and factor setup |
| `src/physgraph/experiments/stage3a.py` | CPU placement, score coverage, reference restrictions and aggregation |
| `src/physgraph/experiments/stage3a_airfoil.py` | Mesh identity, hardcoded dt/horizon, checkpoint identity and histories |
| `src/physgraph/experiments/stage3a_petsc.py` | Device capability controls, MUMPS vs unpreconditioned GMRES distinction, residual scaling |
| `src/physgraph/experiments/flow_cold_frames.py` | Fixed-width spools, pressure chronology and incomplete-output checking |
| `src/physgraph/experiments/stage1_evidence.py` | Saved-field FE re-score |
| Stage 2 `scripts/score_stage2.py` | Centroid-only nonmatching norm diagnostic and bounded-prefix scope |

The original `AGENTS.md` was read. No new solver dependencies or numerical modifications were made. The full solver regression suite was not rerun, because this assessment changes documentation and isolated audit scripts only. Prior suite counts in the package remain artifact-reported, not tests run here.

## Reproduction of new checks

Use the original tested FEniCSx environment lock from the handoff, or record an explicitly different compatible NumPy/SciPy environment. The observed audit runtime used NumPy 2.5.5 and SciPy 1.18.1. The checks themselves do not import GPU libraries or execute CFD timesteps. The replay script expects the recovered numerical source, Stage 3A ZIP and original reference trajectory as explicit inputs.

```bash
# In a checkout containing the prerequisite commit:
git bundle verify /path/to/PhysGraphNets_Stage3A.bundle
git fetch /path/to/PhysGraphNets_Stage3A.bundle refs/heads/research/stage3a-numerics
# Use a separate worktree or checkout; preserve current work.
git worktree add --detach /path/to/stage3a-audit-source 4ec8028fd3fad3883db24a9d2c2b954085a6dc57

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 180 \
  /path/to/fenics-environment/bin/python evidence/reproduce_checks.py \
  --source /path/to/stage3a-audit-source \
  --stage3a /path/to/PhysGraphNets_Stage3A_Handoff.zip \
  --reference /path/to/level16_dt0.005/trajectory.npz \
  --output /path/to/new-audit-results
```

Check resource admission before replay: one thread, under approximately 1 GiB observed peak for the most memory-intensive check, plus host/environment headroom; selected extracted assets are small relative to the archive. The 180-second timeout is a proposed safety ceiling, not a predicted runtime on every machine. The script refuses unexpected hashes and a different numerical source commit. It creates only its explicit output directory and extracted audit inputs. It does not install packages, modify the numerical repository, advance a trajectory or upload data.

Recorded evidence:

- [Archive checks](evidence/stage3a-integrity.json) and [Stage 2 checks](evidence/stage2-integrity.json).
- [Matrix/projection diagnostic](evidence/diagnostic-results.json).
- [Independent NGSolve re-score](evidence/ng-independent-rescore.json).
- [Retained L32 divergence check](evidence/l32-divergence-audit.json).
- [Evidence and file manifest](evidence/assessment_manifest.json).

Small differences in floating-point reductions across compatible environments are possible. Compare scientific tolerances, source identities and physical quantities; do not equate differing last bits with an invalid trajectory.

## Remaining evidence gaps

The original machine's omitted large-field list remains a recovery task. Full independent NGSolve t=8, full L32 wake/reference refinement, NACA developed-flow/refinement, actual Kaggle persistence, GPU timestep performance and broad geometry applicability remain open. The revised plans identify the smallest useful next experiments; no missing result was fabricated or extrapolated into a completed finding.
