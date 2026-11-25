# Scalar PIGNN starting state

The original local checkout was clean on `pignn/multigeometry-recovery-20261117` at `41327aa`. GitHub main already contains the source, configs, scripts, tests and CPU-Torch smoke workflow at `316252034f11812cc69bbef98fbe22e050cbd70e`. No PIGNN source changes were untracked or modified. Local-only evidence consists of ignored run directories, checkpoints, plots and source archives. The research branch `research/scalar-pignn-showcase-20261125` was created in a fresh local clone of the published commit. It has no inherited generated recovery outputs or terminal capture. The original checkout and archived experiments are retained.

## Discrete physics and qualification

- `src/physgraph/losses/weak_form.py` constrains Dirichlet nodal values before evaluating the free-row residual. The mass objective is a scaled lumped-mass residual quadratic. The potential is the signed elementwise FEM energy divided by the physical scale, with the normalization factor recorded in the implementation. Its gradient equals the existing energy-dual loss gradient. The independent FEM assembler supplies reference fields for evaluation.
- `training/pignn.py` minimizes the mean configured physics objective and chooses the smallest mean mass residual on development samples in the latest cycle. Training and selection both have label class L0. `experiments/pignn_study.py` rejects missing or malformed cells. The locked evaluator checks unique names and physical identities, overlap against every resolved variant and nonempty numerical limits.
- A cell is one seed and one resolution evaluated over every declared case at that resolution. Relative errors are ratios of variational P1 norms against independent FEM on the same mesh, averaged per case. Seeds 0–4 controlled initialization. Square `n` specifies elements per side before the triangle split. Other families use `n` radial rings plus `8n` circumferential subdivisions or outer-edge subdivisions as specified by the factory. Equal `n` does not imply equal DOFs.
- The archived gate includes mean **and max** relative L² (0.05 / 0.10) and H¹ seminorm (0.20 / 0.40), with prescribed nodal deviation at most 1e-12 and exactly zero observed in the archived raw fields. The new brief calls max diagnostic-only in one section. This study retains the existing maxima as gates and reports other maxima as diagnostics. The locked evaluator also applies its existing family and category checks. [Frozen development config](../../configs/experiments/pignn_potential_validation_20261125.json)

## Historical scientific evidence

The manufactured CPU FEM foundation covers the four geometry families including graded squares, and prior independent FEniCSx comparisons are documented. The most recent two L0 objectives each passed 0/15 validation cells. Mean mass / potential errors at `n=7` were L² 0.25438 / 0.22744 and H¹ 1.32394 / 1.31245. Both missed at seen resolutions as well. Class C previously passed only the coarse gated resolution in a five-seed correction study. The older raw multi-resolution model missed every seed in a separate locked test. The newer 25 November locked protocol has no predictions or labels in its prior cycle. Historical metadata for physical-identity overlap uses specifications only. [Previous measured study](../pignn_potential_validation_20261125.md) · [Prior transfer study](../pignn_mesh_transfer_recovery_20261117.md) · [Prior recovery](../pignn_recovery_results_20261117.md) · [Restricted square result](../gnn_repairs.md)

Tier definitions and the two-round escalation are adopted in the new development protocol. A Tier 1 characterization does not authorize a change to the primary L0 track.

## Fresh-clone replay

The clean-clone smoke and the complete potential seed-0 run reproduced all stored prediction arrays bit for bit and all archived validation rows exactly. The seed-0 `n=3` mean L² / H¹ was `0.19616509291679549 / 0.6845882108398343`. Both replay manifests record `git_dirty=false`. The baseline branch's source was used through `PYTHONPATH=src` with the installed CPU/FEniCSx Python 3.12.13.

```bash
python scripts/run_pignn.py --config configs/experiments/pignn_potential_smoke_20261125.json --output "$RUN/replay_smoke"
python scripts/run_pignn.py --config "$ARCHIVE/validation/elementwise_potential/seed_0/config.json" --output "$RUN/replay_potential_seed_0"
python -m pytest -q
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/phase0_convergence"
```

The fresh clone returned **581 passed and 10 skipped** in 132.27 seconds and **36 passed** without Torch in 7.16 seconds. The sine FEM run reproduced the archived L² values 0.042212 / 0.010751 / 0.002701 and H¹ values 0.194378 / 0.097926 / 0.049056.
