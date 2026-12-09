# Run the Stage 3C component experiments

## Kaggle

1. Download the notebook from the feature branch. Create a Kaggle notebook, choose **File → Import Notebook** and select the downloaded `.ipynb`. [Stage3C_Kaggle_GPU.ipynb](../../notebooks/Stage3C_Kaggle_GPU.ipynb)
2. In Settings select an available NVIDIA GPU and enable Internet. Choose **Run All**. Online mode requires zero attachments. The notebook downloads the pinned code and both original release files, and verifies their hashes.
3. Read the first cell to see the actual allocation. The later probe exercises FP64 sparse matrix multiplication and a Schur factor application. A CUDA import or a GPU name alone is insufficient. The notebook uses a Python 3.11–3.13 Linux environment, pip with the `--python` option, and a host NVIDIA driver compatible with CUDA 12. The setup searches host and isolated NVIDIA library directories and tests real FP64 sparse operations. If a user-space library is missing, it installs the pinned 12.6 stack once and repeats the probe. A failed second probe saves a diagnostic ZIP and stops before replay. The numerical wheel versions are pinned. CPU direct replay uses SuperLU and additionally MUMPS where the active environment provides it.
4. Choose **Save Version → Save & Run All**. On the saved version's **Output** tab, open `stage3c-results` and download **PhysGraphNets_Stage3C_Results.zip**. Return that ZIP, including any blocked or failed receipts. A successful notebook exit means the experiment was recorded. Inspect each receipt's status for numerical acceptance.
5. If the session ends, attach the previous saved output to a fresh instance of the same notebook. It can also find a previously attached results ZIP. Stage receipts are atomic. Compatible passed tasks are eligible for reuse. A different GPU UUID, CPU allocation, library or numerical source fingerprint triggers a fresh comparison. Recovery is at the fixture/track boundary. A session lost before Kaggle saved its output must repeat its unsaved tasks.

### Offline inputs

Attach the original three ZIP files below as a Kaggle dataset. If Kaggle expands archives automatically, append `.bin` to each ZIP filename before uploading. The notebook accepts either spelling and verifies the original bytes.

- `PhysGraphNets_Stage3A_Handoff.zip` supplies the matrices and native fields. [Stage 3A release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/stage-3a-handoff)
- `PhysGraphNets_Stage3C_Analysis_Inputs.zip` supplies the scored Stage 3B evidence. [Stage 3B analysis release](https://github.com/MohnishDhangar/PhysGraphNets/releases/tag/Stage-3C-Analysis-Input)
- `Stage3C_Runtime.zip` contains the pinned source tree and wheel requirements. [Download the runtime](https://raw.githubusercontent.com/MohnishDhangar/PhysGraphNets/c9a25e001357097ff4b3eaabaf517c45c14929b0/docs/stage3c/Stage3C_Runtime.zip)

Include a folder named `stage3c-wheels` in the dataset. On Linux x86-64 with the same Python minor version as the Kaggle kernel, populate it with the command below. The NVIDIA driver must still be present on the GPU machine. Include both requirements files when building the offline wheelhouse.

```bash
python -m pip download --only-binary=:all: -d stage3c-wheels -r configs/environments/stage3c-kaggle-cuda12.txt -r configs/environments/stage3c-cuda12-libraries.txt
```

## Shell entry points

From a clean checkout of the feature branch, use a single-thread CPU numerical environment. Use the stage3c CUDA lock in a separate environment on a compatible NVIDIA host. Set `ASSETS` to a directory containing the two original release ZIPs.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MOD=physgraph.experiments.stage3c
OUT="$PWD/outputs/stage3c"
CACHE="$PWD/outputs/stage3c-fixtures"
python -m "$MOD" probe --out "$OUT"
python -m "$MOD" intake --out "$OUT" --cache "$CACHE" \
  --stage3a "$ASSETS/PhysGraphNets_Stage3A_Handoff.zip" \
  --stage3b "$ASSETS/PhysGraphNets_Stage3C_Analysis_Inputs.zip"
for stage in mixed projection; do
  python -m "$MOD" "$stage" --backend cpu --out "$OUT" --cache "$CACHE"
  python -m "$MOD" "$stage" --backend cuda --out "$OUT" --cache "$CACHE"
done
python -m "$MOD" report --out "$OUT"
```

Use `--fresh` on a timed task for a new process-level observation. Keep independent result directories when comparing environments. Both CPU controls and device candidates must satisfy the physical/parity gates on the same allocation. A single replay cannot establish sustained GPU throughput or autonomous CFD accuracy.

## Validation in the implementation workspace

- `python -m pytest -q tests/test_stage3c.py tests/test_stage3a.py tests/test_stage3b.py tests/test_velocity_projection.py` passed all 13 tests.
- The numerical suite below passed 108 tests and skipped 33 optional cases in the base runtime. The FEniCSx/MUMPS runtime passed 21 tests and skipped one Torch-dependent case in its subset. Counts overlap. ML training and inference suites were outside the experiment.
- `python scripts/mesh_convergence.py --sizes 8 16 32` completed. On the 32 × 32 sine case the relative L2 error was 0.00270066.
- The online source and archive checks, the numerical CPU replay and the CPU-only notebook path are independently reproducible. [CPU assessment](CPU_ASSESSMENT.md)

```bash
python -m pytest -q tests/test_stage*.py tests/test_velocity_projection.py \
  tests/test_stokes*.py tests/test_mesh*.py tests/test_flow_mumps.py \
  tests/test_prepared_cylinder_flow.py tests/test_navier_stokes.py \
  tests/test_flow_outlet_consistency.py tests/test_flow_wake_phase.py tests/test_rocm*.py
# In the FEniCSx CPU environment
python -m pytest -q tests/test_stage3c.py tests/test_flow_mumps.py \
  tests/test_prepared_cylinder_flow.py tests/test_flow_outlet_consistency.py
```

The notebook was also executed end to end with the original assets attached under their offline names and an isolated NumPy 2.2.6 / SciPy 1.16.3 environment. It produced three passed CPU receipts, three unavailable-CUDA receipts and a CRC-verified ZIP. A fresh output directory restored all three successful CPU tasks from that ZIP. CUDA hardware validation is pending.
