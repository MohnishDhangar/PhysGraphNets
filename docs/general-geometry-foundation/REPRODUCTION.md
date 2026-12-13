# Reproduce and inspect C0

Run commands from the repository root on `development/general-geometry-foundation`. The [experiment manifest](evidence/experiment_manifest.json) records the mesh, graph, CPU and storage revision and a supplementary revision that added independent time-linear controls. Only the analytical definition and its test were added between them. For a quick check, the compact verifier uses only Python's standard library and tracked files.

```bash
D=docs/general-geometry-foundation
python "$D/verify.py" -v
(cd "$D" && sha256sum -c SHA256SUMS)
git diff --name-status cb5828d83f6eac927233017adc4b6a78286c1b4f..HEAD
```

Seven compact checks cover source and notebook pins, file inventory, per-mesh topology and errors, layout screens, historical data receipts, leakage, storage and CPU accounting. The checksums protect against accidental corruption relative to a trusted commit. The verifier does not reproduce private trajectories or establish the origin of a later campaign.

## Environment

Use a dedicated CPU environment with the project's NumPy, SciPy, Matplotlib and pytest. No changes to the historical numerical environment are needed. The measured environment used Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.11.2. The CPU algebraic control additionally used the existing [FEniCSx environment](../../configs/environments/fenicsx.yml), DOLFINx 0.10.0, PETSc 3.25.6 and MUMPS 5.8.2. Full details and thread settings are recorded in [meshes.json](evidence/meshes.json) and [cpu.json](evidence/cpu.json).

Use a separately installed Gmsh 4.15.2 executable on PATH or set `GMSH` to its absolute path. The CLI writes only to fresh destinations. Inspect free space first. The experiment runner retains 25 GB and checks for 128 MB extra at entry. Use a larger working margin for private data. The following commands are serial. If using a dedicated executable, replace the command lookup with its actual path.

```bash
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 UCX_TLS=self
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export GMSH="$(command -v gmsh)"
unset PHYSGRAPH_GPU_TEST
df -h .
python -m pytest -q tests/general -o junit_family=legacy --junitxml=outputs/c0-pipeline.xml
python -m physgraph.general meshes outputs/c0-mesh --gmsh "$GMSH"
python -m physgraph.general cpu outputs/c0-cpu
python -m physgraph.general compatibility outputs/c0-compatibility.json
```

The focused run records the two-clock export results as JSON control properties in its JUnit report. Compare the regenerated per-fixture records with [the analytical receipts](evidence/analytical.json). The compatibility command needs the A/B commit in local Git history. For a shallow clone fetch the reviewed branch first. A candidate B2 commit, if known, can be supplied via `--campaign` with its full local SHA. See [intake limitations](COMPATIBILITY_WITH_PHASE_B2.md).

`meshes` runs 33 external requests twice, ten in-memory variants and four small stationary mixed solves. Review `outputs/c0-mesh/evidence/cases.csv` first. The geometries, quality distributions, stage statuses and errors are in `meshes.json`. Each pair in `comparisons.json` is keyed by its right layout. The left side is A, except that D uses D0. Timings and environment metadata change across machines. Retain the command, method, software, input and output digests and errors when replicating. Do not replace the archived results automatically.

## Historical sample and I/O

This optional step requires a local read-only A/B working tree of numerical **artifacts**, including `F32/graph.npz`, `R32/graph.npz`, the two H1 graph files and both H1 `pilot` and `full` roots with complete segment chains. A Git checkout alone does not contain these. Set `AB_WORK` to that existing output root. For the optional HDF5 and Zarr rows expose h5py 3.16.0, Zarr 3.4.2 and their dependencies in a separate benchmark environment. Missing backends are explicitly classified.

```bash
python -m physgraph.general history outputs/c0-history --work "$AB_WORK"
```

The adapter checks the historical run, graph, source and chain hashes. It re-exports just 12 FP64 frames into temporary storage and closes each bounded I/O trial. Deliberate truncation is confined to disposable trial files. Only the JSON summaries are retained by this command. The published [static example](evidence/sample_topology.json) is the `manifest.json` produced by `static` on the pinned F32-H1 graph and `from_channel(Channel(SPEC))`. Its digest must match [the native window metadata](evidence/sample_metadata.json). The [projection](STORAGE_BENCHMARK.md) is recomputable from documented inputs without any private field.

## Repository regression and the freeze

The inherited suite includes tests that run neural training and inference, including NumPy implementations even without optional Torch. The explicit [deselection list](numerical-pytest.txt) excludes those entry points. Collect the full suite and run all applicable controls in the same existing environment. Existing tensor-based numerical tests used already available packages. New modules require no neural dependency.

```bash
D=docs/general-geometry-foundation
python -m pytest -q --collect-only
export PYTEST_ADDOPTS="$(cat "$D/numerical-pytest.txt")"
python -m pytest -q
unset PYTEST_ADDOPTS
python scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/c0-final-demo
python scripts/compare_fenicsx.py --resolutions 4 8 --output outputs/c0-final-fenicsx
python docs/numerical-foundation-phase-a-b/verify_delivery.py --history
(cd docs/numerical-foundation-phase-a-b && sha256sum -c SHA256SUMS)
```

[Recorded results](evidence/regression.json) on `d7a026b584023a6b6146846f3bbee62014b68bd5` include 76 focused tests passed. The repository collected 714 tests. Of these 629 passed, 10 skipped and 75 were deselected, with no failures. Nine skips require physical GPU opt-in. One exercises a missing dependency that was installed. No unfiltered neural test run was performed. There were UCX network-interface warnings under local sandboxing. The one-rank controls completed.

The sine demo reproduced the archived rows exactly. Relative L2 errors were 0.04221224, 0.01075142 and 0.00270066. Relative H1 seminorm errors were 0.19437753, 0.09792576 and 0.04905618. These are unit-square regression results. The independent FEniCSx comparison passed all 32 cases at resolutions 4 and 8 with maximum nodal difference 2.95×10⁻¹³. The A/B verifier reproduced its ten spatial decisions and all 79 historical checksums matched.

All four structural schemas were additionally checked with jsonschema 4.26.0 against 55 resolved geometries, one topology, one trajectory and two partition examples, resolving the geometry schema locally. The structural check complements runtime admission and byte checks.

The inherited [push workflow](../../.github/workflows/numerical.yml) includes a neural smoke job. The publication commit uses [GitHub's skip directive](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs) to honor the freeze. The workflow file and all existing test sources remain unchanged. No PR or merge is part of this delivery.
