# Scalar PIGNN boundary-lift diagnosis and fix

The graph model enforced prescribed values nodewise while leaving the interior largely insensitive to a global change in those values. For the diffusion–reaction problem, u→u+a requires g→g+a and f→f+ca with fixed diffusion, reaction and outward conormal. The original selected models, given this physical perturbation with a=1.375, reproduced a signed mass-weighted mean of just 2.93% of the shift on free nodes at n=7. Mean relative mass RMS shift error was 97.08%. That probe used 20 development identities and three seeds. Over all 240 development case–resolution–seed predictions, the repaired model had a worst absolute shift error of 1.33e-15. The mixed-reaction regression test also checks the independently solved FEM difference and weak residual invariance.

The opt-in boundary lift centers the prescribed trace by its length-weighted mean and centers the forcing by the corresponding reaction contribution. Free nodes receive a length-weighted inverse-distance extension of the centered P1 trace. The learned correction is multiplied by an envelope vanishing at the Dirichlet boundary. The operator and objectives use the original physical field. This reconstruction uses geometry and prescribed data only, with no FEM solve or solution label in inference or training. The lift adds two node inputs and 32 parameters. Legacy default features, checkpoint behavior, gates and the sealed protocol are preserved.

## Matched CPU development result

Both arms used the original 100 training identities at n=3/5, 20 development identities at n=3/5/7/9, seeds 0–2, 90 Adam updates and the same bounded L-BFGS polish. The original score, mean normalized weak mass residual, selected both arms. These are raw L0 predictions. No correction steps or PDE solves enter the model forward path. Independent FEM references were used only for accuracy reporting.

| Resolution | Original mean L² / H¹ | Lifted mean L² / H¹ | Lifted polished terminal L² / H¹ | Selected cells passed |
| --- | --- | --- | --- | ---: |
| 3 | .14252 / .95265 | .08793 / .45829 | .05688 / .28846 | 0/3 |
| 5 | .16889 / 1.28842 | .09708 / .49730 | .06289 / .34525 | 0/3 |
| 7 | .18002 / 1.55125 | .10235 / .51872 | .06809 / .38522 | 0/3 |
| 9 | .18625 / 1.78030 | .10588 / .53262 | .07150 / .41310 | 0/3 |

The matched lift reduced selected mean H¹ by 66.6% at n=7, with no n=3 regression. All 12 selected cells and all polished terminal cells still failed the original limits. Dirichlet error was exactly zero. The remaining error spans the families. At n=7 the polished mean H¹ by family was .3471 cylinder, .3613 graded square, .3972 annulus, .4066 square and .4139 airfoil. Airfoil had the largest mean L² at .1390. Because the intervention adds a lift, feature centering and a vanishing envelope together, the matched accuracy effect applies to the combined implementation.

| Seed | Selected epoch | Selected H¹ n=3 / 5 / 7 / 9 | Polished terminal H¹ n=3 / 5 / 7 / 9 | Fit s |
| --- | ---: | --- | --- | ---: |
| 0 | 10 | .55564 / .60622 / .63749 / .65649 | .27256 / .34367 / .38828 / .42004 | 51.42 |
| 1 | 30 | .38509 / .42622 / .44721 / .46202 | .27031 / .32443 / .37564 / .41032 | 49.18 |
| 2 | 30 | .43415 / .45947 / .47145 / .47935 | .32252 / .36764 / .39174 / .40894 | 46.77 |

## Why development still fails

The frozen score favored epochs 10, 30 and 30. On the same 80 development meshes, terminal Adam lowered mean H¹ for every seed, while the score increased from 7.426/7.568/6.965 to 8.755/10.114/10.481. In a retrospective diagnostic the normalized signed FEM potential ranked terminal Adam better for all three seeds. For a fixed problem its additive FEM optimum cancels across checkpoints, so the potential difference is a normalized discrete energy-error difference. Its observed ranking supports a dev-only selection ablation. The advancement rule and selection score were unchanged in this run. Terminal fields still failed the accuracy gates, so adjusting selection alone does not resolve the remaining fit and generalization gap.

## Reproduction and verification

Runs started on the clean branch at `6783a8e`, with CPU float64, Python 3.12.13 and Torch 2.10.0+cpu. The lifted fit and its preparation/evaluation took 172.01 s in total and used 601,260,032 bytes peak process RSS. The fit cap remained 100 s per seed.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
python scripts/run_pignn_boundary_lift.py --config experiments/scalar_boundary_lift.json \
  --archive "$ARCHIVE" --round3 "$ROUND3" --output "$RUN/study"
python -m pytest -q -rs
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/convergence"
```

The existing experiment CLI also completed a lift-enabled potential smoke with mass-residual selection. Full CPU/FEniCSx tests returned 595 passed and 10 expected skips. A no-Torch environment passed 36 base checks. Sine FEM L² was .04221224/.01075142/.00270066 and H¹ was .19437753/.09792576/.04905618 at n=8/16/32. The locked protocol checksum matched. No locked predictions or labels were opened.

The output directory is `outputs/scalar_boundary_lift_20261125.0JIbOQ`. It contains case rows and checkpoint hashes in `study/lifted/manifest.json`, all seed/resolution/family and boundary cells in `cells.csv`, a retrospective score replay and a comparison figure. The evidence index `SHA256SUMS` has SHA-256 `46cd2d88f0fe45ca53e0d3141004576845a2268ca4c19f95c075ca9b3f78f416`.

A metadata erratum for Round 3 affects reporting only. The weak-form free-DOF field contains index positions. Its length is the count. The wider/interleaved/curriculum manifests reported their sum. The current batched probe records the length, and Round 3 archives are preserved.
