# Public scalar Ritz inference and matched-accuracy CPU benchmark

The public CPU path passed all 400 archived development rows and all 20 seed–resolution cells. On the fresh benchmark both timing scenarios met all accuracy gates. The measured speed benefit varied by mesh family. Raw Ritz was faster than the existing sparse FEM path on average for the three curved families. Sparse FEM was faster for square and graded-square cases.

## Public API

```python
from physgraph.core.torch_runtime import cpu_runtime
from physgraph.inference.ritz import RitzPredictor

with cpu_runtime(1):
    model = RitzPredictor.load(checkpoint_path, expected_sha256)
    field = model.predict(mesh, problem, family="annulus", boundary_mode="inner_neumann")
```

Supply a float64 `Mesh2D`, an `EllipticProblem`, the trained family and boundary mode, and the checkpoint digest. The field is a one-dimensional float64 NumPy array in the original query ordering. The predictor verifies checkpoint bytes before loading and validates the state and transform dimensions. It uses physical inputs and trained weights only.

Square and graded-square queries use the qualified tensor-square contract. The API can construct the observation mesh at `n=5` from the query grading, or validate a supplied `observation_mesh` against that contract. The optional `grading` parameter supplies the exponent explicitly. Curved families use their query mesh and its qualified boundary tags. The trained transform keys determine which family and boundary modes are available.

`prepare` and `predict_prepared` reuse a complete problem. For changing volume forcing, `prepare_forcing` caches the geometry, test quadrature, fixed operator, boundary lift and learned response. Pass each new forcing callable to `predict_forcing`. Changes to geometry, diffusion, reaction, prescribed Dirichlet data or Neumann data require new preparation. Sparse FEM uses the same permitted reuse for the prepared comparison, including caching its sparse factorization.

## Development parity and demo

Parity was pinned in the benchmark JSON before execution at absolute tolerance `1e-12` and relative tolerance `1e-10`. The archive contains error rows rather than raw development fields. Nodal parity was checked against the earlier replay path with the same five verified checkpoints.

| Quantity | Maximum absolute difference |
| --- | ---: |
| Nodal field against legacy replay | 2.66e-15 |
| Archived relative FEM L² | 5.72e-16 |
| Archived relative FEM H¹ seminorm | 2.46e-15 |
| Archived normalized weak residual | 8.55e-14 |
| Archived prescribed nodal error | 0 |

The new CLI demo ran a mixed airfoil problem at `n=7` with 448 nodes and 784 triangles. It saved a raw field with prescribed nodal error zero and normalized weak residual 0.55086. The explicit independent reference option measured relative L² 0.00772 and H¹ 0.04151. Reference computation is timed separately.

## Measured CPU results

The benchmark at `cf8d628` used the checksummed configuration `194f3eee…861d8` and resolved plan `373e23d9…8d238`. It excluded 163 canonical training, development and protected identities before generating its fresh inputs. The cold case set contains 15 identities, three per mesh family. The prepared experiment uses ten of those fresh base operators and four nonzero forcing changes per operator, with fixed coefficients and boundary values. Both scenarios cover query resolutions 3, 5, 7 and 9. All five model seeds were measured and there were three trials per workload. Independent casewise SciPy solves were executed for scoring after the timed workers. The timed FEM results agreed with those references to within 4.01e-14 relative H¹.

| Scenario | Predictions | Seed–resolution cells | Mean / worst relative L² | Mean / worst relative H¹ | Prescribed max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 300 | 20/20 | .00689 / .03362 | .04678 / .12034 | 0 |
| Prepared, four RHS | 800 | 20/20 | .00667 / .03408 | .04970 / .12400 | 0 |

Every reported family, boundary, and resolution subgroup passed the same gates. The held-out results remain historical evidence; the experiments used fresh benchmark inputs and the archived development replay.

The total column is the mean of per-workload medians across the three trials. For prepared execution each trial divides its complete cost by four fields. Component columns are means over the individual trials. The raw timing CSV includes each workload, each RHS time and the full timing spread; the summary gives median and 95th percentile as well.

| Scenario | Method | Setup ms/field | Prediction or solve ms/field | Total ms/field | Worker peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold | Raw Ritz | 31.94 | 0.54 | 32.30 | 346.1 MB |
| Cold | Sparse FEM | 83.71 | 0.63 | 84.28 | 66.5 MB |
| Prepared, four RHS | Raw Ritz | 8.39 | 2.05 | 10.31 | 345.0 MB |
| Prepared, four RHS | Sparse FEM | 11.03 | 1.88 | 12.77 | 79.8 MB |

The workload-average advantage was **2.61× cold** and **1.24× with four changing RHS**. In the cold comparison, the evaluated Ritz path spent 24.20 ms per field on operator preparation and 6.19 ms loading and verifying the checkpoint. FEM spent 82.38 ms per field on assembly and reduction. The prepared FEM update was faster once setup was paid. It also won the amortized `n=3` comparison, at 3.41 versus 5.35 ms per field.

| Mesh family | Ritz / FEM cold ms per field | Ritz / FEM prepared ms per field |
| --- | ---: | ---: |
| Square | 15.19 / 9.23 | 4.24 / 1.63 |
| Graded square | 14.96 / 9.25 | 4.37 / 1.64 |
| Annulus | 23.80 / 67.55 | 7.42 / 10.31 |
| Cylinder | 82.58 / 266.80 | 27.65 / 39.66 |
| Airfoil | 24.96 / 68.55 | 7.87 / 10.63 |

These results describe the existing Python element assembly and sparse direct solve on this workload. The cold measurement starts in a resident worker after imports with no loaded checkpoint or prepared case. It includes per-case checkpoint verification and loading, mesh creation, operator preparation, prediction and reconstruction. The OS file cache remains in its normal state. The prepared comparison charges model loading and both methods' setup. Accuracy scoring and figure generation occur after timing. The run used one CPU thread on an AMD Ryzen 5 5600H with Linux, Python 3.12.13 and CPU Torch 2.10.0. Each estimator/scenario uses an isolated worker. The final high-water RSS uses Linux `VmHWM` after process exec, including imports and field-archive writes. A pilot showed that `getrusage` inherited the launcher's peak in this environment, so the timing suite was repeated with the corrected RSS measurement.

## Reproduction and artifacts

Use the installed Python environments from the outer checkout. `QUAL` is the qualification artifact directory, `ARCHIVE` is the scalar showcase archive, and `RUN` is a fresh ignored output directory. Run the commands from the research checkout.

```bash
export GIT_OPTIONAL_LOCKS=0 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
CFG=configs/experiments/pignn_ritz_cpu_benchmark.json
(cd "$QUAL" && sha256sum -c SHA256SUMS)
python scripts/benchmark_scalar_ritz.py parity --config "$CFG" --qualification "$QUAL" --archive "$ARCHIVE" --output "$RUN/parity"
python scripts/benchmark_scalar_ritz.py benchmark --config "$CFG" --qualification "$QUAL" --archive "$ARCHIVE" \
  --parity-manifest "$RUN/parity/manifest.json" --output "$RUN/benchmark"
python scripts/predict_scalar_ritz.py --config configs/experiments/pignn_ritz_api_demo.json \
  --checkpoint "$QUAL/fit/seed_0.pt" --sha256 "$SEED_0_DIGEST" --reference --output "$RUN/demo"
python -m pytest -q -rs
python scripts/mesh_convergence.py --sizes 8 16 32 --output "$RUN/convergence"
```

The full suite at `5b4a6d7` returned **604 passed and 10 expected skips**, four more passes than the qualification run. One skip exercises the missing-FEniCSx path and nine require an explicitly enabled real GPU. The no-Torch base subset returned **36 passed**. The sine FEM relative L² errors were .04221224/.01075142/.00270066 and H¹ errors were .19437753/.09792576/.04905618 at n=8/16/32. The later RSS and figure changes were exercised by the fresh parity and full benchmark at `cf8d628`.

Evidence is archived in `outputs/scalar_ritz_cpu_benchmark.9c5gzp`. The final results are `parity_final/manifest.json` and `benchmark_final/manifest.json`. The benchmark subdirectory contains the exact resolved timing plan, all 1,100 accuracy rows, 1,800 timing groups, grouped gates, the figure, and isolated-worker field and timing archives.
