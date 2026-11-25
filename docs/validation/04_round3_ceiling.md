# Round 3 ceiling and fixed-mixture comparison

The ceiling decision is **R3-C diversity**. The same 16-wide, two-block general-global architecture passed both training cells in each of the three supervised polished endpoint fields. It passed zero of 12 development cells. Label-free polished endpoint fields passed five of six training cells, and zero of 12 development cells. More training steps helped fit the training set substantially while leaving a large cross-instance gap. The frozen mean normalized mass-residual selection rule often retained earlier checkpoints, so the terminal capability probe and the selected checkpoint result answer different questions. In each arm, selected checkpoints passed zero of six training cells and zero of 12 development cells.

## B1/B2 ten-case ceiling

Both arms use seeds 0–2, the same ten identities at n=3 and 5, the same 20 development identities at n=3, 5, 7 and 9, and the same family, broad boundary and mesh resolution weights. Selection uses the original label-free criterion and earliest tie. L2 optimizes the sum of squared relative discrete FEM L² and H¹ errors on training only. L0 optimizes the signed normalized weak potential without labels. Float64 CPU Torch 2.10.0+cpu ran on Python 3.12.13. Adam used LR 0.003. Each measured budget clones the Adam state for up to four strong-Wolfe L-BFGS iterations, with an eight-closure limit. Intermediate milestones leave the Adam trajectory intact.

| Arm | Seed | Adam updates | Frozen-selected epoch | Fit seconds | Polished training L²/H¹ at n=3 | n=5 | Polished development L²/H¹ at n=3 | n=5 | n=7 | n=9 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |
| L0 | 0 | 980 | 700 | 94.18 | .0176/.1187 | .0256/.1905 | .1515/.9808 | .1718/1.2735 | .1845/1.5373 | .1936/1.7796 |
| L0 | 1 | 1,000 | 40 | 93.13 | .0160/.1201 | .0266/.1838 | .1553/1.0276 | .1840/1.3654 | .1979/1.6538 | .2063/1.9052 |
| L0 | 2 | 1,000 | 150 | 94.82 | .0171/.1181 | .0200/.1677 | .1320/.9141 | .1581/1.2412 | .1716/1.5203 | .1809/1.7729 |
| L2 | 0 | 960 | 700 | 94.21 | .0070/.0695 | .0142/.1153 | .1405/.9460 | .1654/1.2397 | .1770/1.4848 | .1845/1.7045 |
| L2 | 1 | 986 | 100 | 94.10 | .0067/.0664 | .0119/.1145 | .1439/.9657 | .1817/1.3468 | .1972/1.6696 | .2072/1.9491 |
| L2 | 2 | 980 | 930 | 94.02 | .0071/.0681 | .0107/.1074 | .1301/.8761 | .1604/1.2022 | .1772/1.4961 | .1881/1.7600 |

Each table value pair is the mean of the casewise relative FEM errors. The unchanged gates also use maximum errors and the prescribed nodal error. All prescribed nodal errors were exactly zero. Seed 1 L0 failed the n=5 training cell at the polished endpoint because max H¹ was 0.4833 against 0.40, despite mean 0.1838. Every seed in both arms completed 100 and 250. Two L0 seeds reached 1,000 and none of the L2 seeds reached it. No seed reached 4,000 within the 100-second fitting cap, so there is no matched comparison at those nominal budgets. The per-budget table distinguishes planned milestones from capped observations. Peak process RSS for L0/L2 was 562,327,552/552,656,896 bytes, including framework and diagnostics. The aggregate elapsed times were 297.12/295.72 s.

At the matched 100- and 250-update budgets, polished train H¹ improved much faster than development H¹. Values average the original per-seed, per-resolution cell means.

| Arm | Train H¹ at 100 | Train H¹ at 250 | Development H¹ at 100 | Development H¹ at 250 |
| --- | ---: | ---: | ---: | ---: |
| L0 | 0.9096 | 0.4360 | 1.7028 | 1.5459 |
| L2 | 0.7285 | 0.3259 | 1.5466 | 1.4323 |

The R3-C decision concerns the capacity of the model to fit this training cohort and its failure to generalize. The observed gap does not isolate dataset coverage from inductive bias. The strong decline in training H¹ under both losses also leaves optimization and conditioning relevant at short budgets. The dev failure persists even using the supervised objective and the polished endpoint.

## B3 ten versus 100 at fixed mixture

A 12-update wall-time pilot on the 100-case pool measured about 0.85 s per update under concurrency, plus development scoring. It set a conservative matched target of 90 for both arms and both pools. All 12 runs reached 90 under the existing cap. Each of 20 strata received exactly 0.05 weight in both pools, by five mesh families, Dirichlet-only versus mixed, and n=3 or 5. Within mixed strata the conormal subtypes can differ by size. The normalizer is fit once on the same ten original training identities for both sizes. Development identities and weights, label rules, architecture and optimizer are fixed. Runs on 100 cases used approximately 60–64 fitting seconds per seed, versus 11–12 for ten; at equal Adam updates they process ten times as many training examples.

| Arm | Size | Seed 0 development H¹ n=3/5/7/9 | Seed 1 | Seed 2 | Development cells passed |
| --- | ---: | --- | --- | --- | --- |
| L0 | 10 | 1.2569 / 1.5597 / 1.8267 / 2.0615 | 1.1132 / 1.4975 / 1.7927 / 2.0406 | 1.1438 / 1.5344 / 1.8727 / 2.1813 | 0/12 |
| L0 | 100 | .9578 / 1.2924 / 1.5527 / 1.7767 | .9463 / 1.2648 / 1.5148 / 1.7359 | .9538 / 1.3081 / 1.5863 / 1.8283 | 0/12 |
| L2 | 10 | 1.1398 / 1.4828 / 1.7759 / 2.0312 | 1.1244 / 1.4859 / 1.7913 / 2.0515 | 1.0999 / 1.4457 / 1.7601 / 2.0448 | 0/12 |
| L2 | 100 | .8997 / 1.2237 / 1.4867 / 1.7144 | .9171 / 1.2429 / 1.5027 / 1.7300 | .9160 / 1.2496 / 1.5093 / 1.7344 | 0/12 |

For selected fields the mean n=7 H¹ decreased from 1.8307 to 1.5513 in L0 and from 1.7757 to 1.4996 in L2. It remained far above 0.20. Neither arm passed any selected training cell at this budget. The comparison supports a modest useful effect of adding cases at fixed broad mixture. It cannot establish the long-training ceiling of the 100-case cohort.

## Reproduce and inspect

Run from a clean checkout of `3a645eb` for B1/B2 and `e043506` for B3. Set `ARCHIVE` to the checksum-verified previous showcase output and `RUN` to a fresh output directory. Set `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg` and use the CPU Python 3.12 environment. At those historical revisions, supply the original checked integrity manifest from the Round 3 archive. The current branch also accepts a fresh complete audit generated from the same clean checkout and configuration.

```bash
for arm in L0 L2; do
  python scripts/run_pignn_round3.py --config experiments/scalar_round3.json \
    --archive "$ARCHIVE" --integrity "$RUN/integrity/manifest.json" \
    --arm "$arm" --output "$RUN/ceiling_$arm"
done

for arm in L0 L2; do
  for size in 10 100; do
    python scripts/run_pignn_round3.py --config experiments/scalar_round3.json \
      --archive "$ARCHIVE" --integrity "$RUN/integrity/manifest.json" \
      --arm "$arm" --pool-size "$size" --target 90 --output "$RUN/mixture_${arm}_$size"
  done
done
```

The measured arms ran concurrently. Wall-limited update counts can vary with host load. Key lines are `L0 10 0 BUDGET_EXHAUSTED 980`, `L0 10 1 BUDGET_EXHAUSTED 1000`, and all B3 lines end in `COMPLETE 90`. The full tables include training and development, per case, per seed, at each reached budget and each checkpoint stage with all gate terms and failures. B1–B3 fit manifests retain an inherited metadata issue where `free_dofs` counts mask entries, including prescribed nodes. The CSV export omits that column for those runs. The error computation and all gates use the appropriate boundary masks. R3-C records the actual free count.
