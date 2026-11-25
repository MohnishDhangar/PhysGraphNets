# Approved scalar Ritz locked qualification

**QUALIFIED.** The one-time raw L0 evaluation passed all 20 seed–resolution cells and every required aggregate. It evaluated 20 independent physical identities on 80 meshes, with 400 case–seed–resolution predictions. The previous holdout remains sealed.

## Locked results

Each row covers 100 predictions, from 20 cases and five seeds. Worst values are maxima over those individual predictions.

| Query n | Mean relative FEM L² | Worst L² | Mean relative FEM H¹ | Worst H¹ | Seed cells passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | .008878 | .026699 | .063268 | .166577 | 5/5 |
| 5 | .004508 | .012456 | .039461 | .177608 | 5/5 |
| 7 | .006139 | .025942 | .050546 | .214830 | 5/5 |
| 9 | .007940 | .035795 | .062964 | .245778 | 5/5 |
| All | .006866 | .035795 | .054060 | .245778 | 20/20 |
| Limit | .050000 | .100000 | .200000 | .400000 | Every cell |

Every prescribed nodal error was exactly zero, against the 1e-12 limit. All six shift categories and all four canonical geometry groups passed. The five reported mesh-family subgroups and seven exact boundary-mode subgroups also passed. The hardest H¹ case was the annulus geometry shift at n=9, seed 4, with relative error .245778. The largest L² error was .035795.

| Shift category | Mean L² | Worst L² | Mean H¹ | Worst H¹ | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| New instance | .007342 | .023044 | .063324 | .144733 | Pass |
| Mixed amplitude | .006800 | .035795 | .041411 | .110530 | Pass |
| Coefficient and forcing | .007097 | .026698 | .035584 | .077507 | Pass |
| Geometry | .004925 | .012656 | .084538 | .245778 | Pass |
| Mesh grading | .008663 | .018626 | .074529 | .166577 | Pass |
| Combined | .007690 | .012476 | .051459 | .092788 | Pass |

The result qualifies raw label-free FEM-relative accuracy at the trained resolutions and finer queries at n=7 and n=9 within the tested mesh families and shift distributions. For square and graded-square queries the input moments come from the fixed n=5 observation mesh. Curved families use their query mesh. The evaluation includes no numerical correction or current-case solve in the model. Independent CPU FEM supplied the reference labels used for error calculation. Unseen-family transfer and acceleration were outside this protocol.

## Approval, advancement and evidence

The user approved protocol `cfaa145f4061`. Approval and the frozen protocol were committed at `7dc453c`; the complete qualification ran at clean revision `b13f7b5`. The exact protocol digest was `cfaa145f40614ab459fc9b98ff31513d9d41c57acc8e01c953310c3996d73beb`. The adapter dry run reproduced all 400 historical development rows exactly. The fresh fit completed 2,600 Adam updates and 80 bounded L-BFGS steps for each seed. The frozen mean weak-potential score selected Adam epochs 900 / 1350 / 950 / 1850 / 1300. The fitted checkpoints then reproduced all 400 development rows exactly and passed all 20 advancement cells. The freeze recorded the source, exact training config, manifests, selected epochs and five checkpoint hashes before the one-time execution receipt was written.

The CPU float64 fit took 259.02 s, development replay 39.86 s and the locked evaluation 14.26 s, including construction of independent FEM references. Locked evaluation used 448,000,000 bytes peak process RSS. These timings describe this run. The locked execution used Python 3.12.13 and Torch 2.10.0+cpu.

The full suite returned 600 passed and 10 expected skips. The no-Torch base subset returned 36 passed. The sine FEM errors were L² .04221224/.01075142/.00270066 and H¹ .19437753/.09792576/.04905618 at n=8/16/32. The old evaluator and previously locked protocol were unchanged.

The archived result is in `outputs/scalar_ritz_qualification.vhQjXa`. It contains all 400 case rows, 52 aggregate cells, a figure, manifests, the exact approved protocol, the one-time receipt and the five checkpoint hashes. Verify `SHA256SUMS` from that directory. Its own digest is `b2de1130fb43d0b1ed67024acfe04524ea2987c99932ac6b8b8390065af24ad9`. The result manifest digest is `a39bb5b6e4756d8b1ea9ac7ff450e41b9464583e67a10cd2c47b4780ad7b1b6f`.

### Historical commands

These commands record the executed sequence. The approved locked protocol is consumed; review the archived result and checksums.

```bash
export GIT_OPTIONAL_LOCKS=0 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
python scripts/qualify_pignn_ritz.py plan --run "$RUN" --archive "$ARCHIVE"
python scripts/run_pignn_ritz.py --config "$RUN/final_config.json" --archive "$ARCHIVE" --output "$RUN/fit"
python scripts/run_pignn_ritz.py --config experiments/scalar_variational_basis_observation.json \
  --archive "$ARCHIVE" --checkpoints "$RUN/fit/manifest.json" --output "$RUN/development"
python scripts/qualify_pignn_ritz.py freeze --run "$RUN" --archive "$ARCHIVE"
python scripts/qualify_pignn_ritz.py evaluate --run "$RUN" --archive "$ARCHIVE"
python -m pytest -q -rs
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/convergence"
```

[Approved protocol and preflight](08_qualification_approval.md) · [Development design and research sources](07_variational_basis.md)
