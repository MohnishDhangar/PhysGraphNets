# Round 3 decision

**Stop after R3-C. Tier 1 reached. Development validation failed. Final qualification was not run.** The largest improvement in selected mean relative FEM H¹ at n=7 was 15.3%, from ten to 100 training identities, against the required 50%. All selected development cells failed. The limits remained mean/max relative FEM L² 0.05/0.10, mean/max relative FEM H¹ seminorm 0.20/0.40, and maximum prescribed nodal error 1e-12. Prescribed nodal errors were exactly zero.

The supervised polished endpoints passed 6/6 training cells and 0/12 development cells. The label-free equivalents passed 5/6 training and 0/12 development. That result selected R3-C. Both classes improved on training with prolonged optimization and failed to generalize. [Ceiling results](04_round3_ceiling.md)

## Controlled R3-C results

All comparisons are L0, use the 20 unchanged development identities and seeds 0–2, and match 90 Adam updates with a bounded terminal L-BFGS polish. The frozen mean normalized mass residual selects checkpoints. The 100-case comparison reuses the B3 L0 arm. The wider probe holds family and boundary categories fixed while broadening forcing, coefficients and supported geometry parameters. Its normalizer uses the same policy fitted on its own training inputs. Both curriculum arms use the same ten examples and normalization, with 30 updates at each of n=3, 5 and 7. Only the order changes. n=9 remains the unseen resolution for these two arms.

| Candidate | Matched reference | n=3 mean H¹, reference → candidate | n=7 mean H¹, reference → candidate | n=7 reduction | Continue |
| --- | --- | --- | --- | ---: | --- |
| 100 identities | 10 identities at fixed broad mixture | 1.1713 → .9527 | 1.8307 → 1.5513 | 15.26% | No |
| Wider inputs | Same 10-case reference | 1.1713 → 1.1331 | 1.8307 → 1.7100 | 6.59% | No |
| Curriculum | Interleaved, exposure-matched | 1.1695 → 1.1144 | 1.7927 → 1.7979 | −0.29% | No |

The comparison averages the three seed means. The advance rule requires at least 50% reduction at n=7 and no regression at n=3. Each selected development cell in the three new diversity variants failed the original accuracy limits.

| Variant | Seed | Selected epoch / stage | Fit seconds | Mean development L²/H¹ n=3 | n=5 | n=7 | n=9 |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| Wider | 0 | 70 / Adam | 8.61 | .1639/1.1052 | .1816/1.4165 | .1921/1.6773 | .1980/1.9021 |
| Wider | 1 | 80 / Adam | 8.57 | .1830/1.2078 | .2066/1.5391 | .2145/1.7893 | .2159/1.9964 |
| Wider | 2 | 40 / Adam | 8.81 | .1584/1.0863 | .1821/1.4024 | .1939/1.6636 | .2007/1.8908 |
| Interleaved | 0 | 50 / Adam | 7.41 | .1896/1.2454 | .2040/1.5471 | .2127/1.8138 | .2174/2.0488 |
| Interleaved | 1 | 30 / Adam | 7.92 | .1579/1.0824 | .1857/1.4354 | .1997/1.7106 | .2073/1.9425 |
| Interleaved | 2 | 40 / Adam | 7.90 | .1687/1.1806 | .1979/1.5462 | .2136/1.8536 | .2225/2.1227 |
| Curriculum | 0 | 90 / Adam | 7.73 | .1704/1.1330 | .1992/1.4674 | .2153/1.7666 | .2248/2.0329 |
| Curriculum | 1 | 40 / Adam | 7.33 | .1612/1.1439 | .1971/1.5492 | .2147/1.8689 | .2242/2.1436 |
| Curriculum | 2 | 90 / polish | 7.25 | .1561/1.0663 | .1925/1.4161 | .2166/1.7583 | .2345/2.1007 |

All models used 4,849 parameters and stayed below the 32 s fitting cap per seed per variant. Wider/interleaved/curriculum elapsed times were 38.83/37.32/36.31 s, with peak process RSS 542,253,056/572,755,968/571,166,720 bytes. The review CSVs contain training and development, all original gate terms, and grouped family and boundary metrics.

## Interpretation and tier status

- **Tier 1 reached.** Independent FEM, failure anatomy, matched L0/L2 ceilings and the controlled diversity screen support a reproducible negative result. The train-to-development gap remains substantial under both objectives. Early checkpoint selection and a large low-frequency component further characterize the failure.
- **Tier 2 not reached.** Every selected L0 candidate failed on development at trained resolutions.
- **Tier 3 not reached.** Finer development resolutions failed. An unseen-airfoil claim requires a protocol with an airfoil-free development cohort.
- **Tier 4 not reached.** The class C Jacobi probe improves errors while remaining above the gate. Galerkin-PCG comparisons remain withheld pending an SPD repair.

H1 is supported for training fit and remains insufficient for generalization. H2 had a small benefit in the archived round and was not repeated here. H3 remains inconclusive as a primary cause because supervised development also failed and Galerkin-PCG requires an SPD repair. H4 remains plausible as an inductive-bias limit given the low-frequency error. H5 was exercised only as class C Jacobi smoothing. H6 has direct evidence of a partial size effect and a smaller range effect. The exposure-matched curriculum did not improve n=7. H7 remains untested beyond the existing model’s ability to fit the ten cases. The evidence supports writing Track D. Switching the primary track requires separate approval. No hybrid or solver-acceleration claim is supported. [Track D outline](../research/track_d_outline.md)

## Reproduce and inspect

The result-producing checkout was clean at `73a7841`. Use the ceiling CPU environment and fresh destinations.

```bash
for variant in wider interleaved curriculum; do
  python scripts/run_pignn_round3_diversity.py --config experiments/scalar_round3_diversity.json \
    --archive "$ARCHIVE" --variant "$variant" --output "$RUN/$variant"
done
(cd "$RUN" && sha256sum -c SHA256SUMS)
python scripts/report_pignn_round3.py --run "$RUN" --checksums "$RUN/SHA256SUMS" \
  --output "$RUN/review"
```

Each new variant emitted three `COMPLETE 90` lines. The checked exports include `budgets.csv`, `cells.csv`, `cases.csv`, `comparisons.csv`, and `development_h1.png`. Manifests and checkpoint hashes retain environment, source fingerprint, config hashes, seeds, times and identity-level errors. The original lock and evaluator were diff-verified and the lock checksum matched. [Integrity results](03_round3_integrity.md) · [Future protocol draft](round3_locked_protocol_draft.md)

The capped ceiling did not produce a matched 1,000- or 4,000-update result. The larger pool was tested at the pre-piloted 90-update target with normalization fixed to the first ten training identities. The diagnostic ladder saves Adam, selection and RNG state and has no dedicated resume command. The standard trainer and evaluator are unchanged. The sealed test, five-seed training and paid compute were unused.

## CPU verification

Run with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg` in the same CPU/FEniCSx environment.

```bash
python -m pytest -q -rs
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/convergence"
```

At `73a7841` the full suite returned **592 passed, 10 skipped in 133.52 s**. The fresh-audit replay regression at `e27ce9f` brought the full result to **593 passed, 10 skipped in 129.76 s** with the same command. One skip is the simulated missing-FEniCSx path because FEniCSx is installed. Nine require an explicitly enabled real GPU run. A separate Python environment confirmed Torch was absent, then ran **36 passed in 10.73 s** with these arguments.

```bash
python -m pytest -q tests/test_mesh.py tests/test_elliptic.py tests/test_poisson.py tests/test_io.py \
  tests/test_mesh_import.py::test_roundtrip_orientation_materials_and_reference_patch \
  tests/test_mesh_import.py::test_gmsh_noncontiguous_ids_and_tags
```

The no-Torch checks cover exact nonzero prescribed values, mixed conormal sign and positive CCW triangle areas. At n=8/16/32 the sine FEM relative L² errors were 0.04221224/0.01075142/0.00270066 and H¹ seminorm errors were 0.19437753/0.09792576/0.04905618. The respective 16→32 refinement orders were 1.993 and 0.997.

The Round 3 archive is `outputs/scalar_round3_20261125.TlQHiU`. Its 53-file `SHA256SUMS` has SHA-256 `c1673f04408dc6800a4d79e2a31c819dfa2438507d0db39b02198b0f91c1c812`. The review exports and convergence evidence have a separate `REVIEW_SHA256SUMS`. The repository commits contain source, configuration and Markdown documentation.
