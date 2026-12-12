# Private CPU execution and recovery

**Evidence boundary.** Three valid notebooks are under [notebooks/numerical-foundation](../../notebooks/numerical-foundation/). The validation cells were exercised on Linux with local equivalents of the input and working mounts. The bootstrapped environment read a real 64-step prefix. Kaggle hardware, session limits, mounted file behavior, cold compiler and sustained solver throughput are NOT_TESTED. No Kaggle or GPU execution is claimed. Local production uses the same package. Do not run a second complete copy of a recovered trajectory.

## Prepare inputs once

Use the same revision on both machines. The private files created locally are outputs/ab-study.zip and outputs/ab-runtime.zip under the development worktree. The former includes both mesh files, case template, packaged source and an inventory of the runtime. The latter contains micromamba and the exact conda packages from the existing cache. Keep these offline artifacts private. Never attach a home directory, credentials or a generic archive of your working tree.

On a new Linux machine follow [reproduction](REPRODUCTION.md) through mesh generation. Make sure all packages in the explicit Linux lock are present in the micromamba cache. Then build the inputs and their matching notebook pins. A different micromamba binary changes the runtime inventory. Always use the three notebooks generated with your inputs.

```bash
python -c "from physgraph.foundation.offline import bundle,Path; bundle(Path('outputs/ab-runtime.zip'),Path.home()/'.local/share/mamba/pkgs',Path('configs/environments/fenicsx-linux-64.explicit.txt'))"
python -m physgraph.foundation notebooks --out outputs
```

The build uses fresh destination filenames and refuses to replace a published archive. If necessary create a fresh work directory with the two H1 folders and use that directory for both the runtime and --work. The launcher verifies a pinned study manifest, all study files, every runtime member and the explicit package checksums. It creates an isolated temporary prefix. No system Python package installation is involved. The worker needs x86-64 Linux, compatible instruction set and glibc, writable temporary space, a compiler for FFCx, real FP64 PETSc/MUMPS and one MPI rank. Check for at least 9 GB scratch and sufficient remaining output space before starting. The minimum RAM check is a floor. Prefer at least 4 GiB available and 8 GiB allocated. A cold install can take time. Inspect actual allocations, session time and output retention on every version.

## Attachments

| Notebook | Private datasets | Previous output | Mesh | Checkpoint | Internet / GPU | Saved output and success |
|---|---|---|---|---|---|---|
| [00 validation](../../notebooks/numerical-foundation/00_validate_environment_and_inputs.ipynb) | study and runtime | Optional earlier versions | Selected H1 inside study | Optional prefix | Off / none | ZIP with validation.json, matching job and last verified step |
| [01 trajectory](../../notebooks/numerical-foundation/01_refined_ellipse_trajectory_cpu.ipynb) | study and runtime | Fresh has none. Resume needs every disjoint version for that job | F32-H1 or R32-H1 | Last verified 32-step boundary and its entire chain | Off / none | ZIP and log. VERSION_COMPLETE is partial. COMPLETE requires 6,400 steps |
| [02 spatial comparison](../../notebooks/numerical-foundation/02_refined_ellipse_spatial_comparison.ipynb) | study, runtime, original **Full** archive | Both complete chains | Both H1 and both parents | Final seals and all earlier segments | Off / none | ZIP with verified.json, four pair records and two decision CSVs |

The Full input is PhysGraphNets_Ellipse_1p25ms_Both_Experiments_Full_2026-12-11.zip. A ZIP input must have its exact published SHA-256. If expanded, the three pinned index digests and all native members are verified individually. Expanded study and runtime inputs work as well. Keep each expanded version in its own folder. Do not attach both expanded and zipped copies. Do not use a wrapper ZIP containing several nested ZIPs. The bootstrap searches for specific markers, lists matches and rejects ambiguous study, runtime or Full candidates. Version roots are identified by job and resolved hash, then sorted and checked by step and parent digest. Two copies of a segment must not be attached.

## Run and resume

1. Create private datasets for the two ZIPs. Upload only those files. For comparison create a separate private Full dataset. Import the .ipynb file into a new private notebook, choose CPU with no accelerator and attach the inputs using Add Input. Keep Internet disabled. Check current available session time and disk.
2. Run 00. Choose JOB in the first code cell. The printed digest must match [mesh_manifest.json](mesh_manifest.json). Confirm 6,400 expected steps and the same configuration ID as the intended prior. The initial empty chain has zero steps. Keep the log.
3. Import 01. For fresh evolution select exactly one JOB, set RESUME to False, STOP_AT to 6400 and SESSION_SECONDS to a conservative number of seconds still available. For a first short test STOP_AT can be 64. It is an absolute multiple of 32. Leave enough time to install, solve and export. Avoid editing any other cell. Save a private version with Run All. Watch the job ID, checksum, last step, time per block, ETA and RSS. One-thread limits are applied before the worker imports numerical libraries.
4. The worker budgets 80% of remaining time and uses 1.25 times its slowest observed block as a prospective stop check. The notebook deducts bootstrap time. The unmeasured first block and unusually slow finalization remain risks. Stop well before session expiry. A failed version may still contain intact blocks. Validate them first. A process killed by the platform before private export may lose that version.
5. In the saved version's Output tab, download and keep the specific ZIP and matching log. Verify the printed SHA with `sha256sum filename.zip`. Keep each version independently. The new ZIP contains only that version's delta. Attach all previous disjoint ZIPs or their expanded directories to 00 to confirm the highest verified step. Then attach the same inputs to a fresh 01 version, set RESUME to True and increase STOP_AT. A gap, different layout, changed timestep or competing branch must stop the run. Resolve by attaching the correct ancestry, never by editing digests.
6. Once both chains reach COMPLETE, attach all inputs to 02. Inspect the sample counts, independent force checks, each time window, event sequence and margins. Download the result ZIP and log, check the SHA, and retain all input version hashes. A notebook's green completion icon alone does not qualify any observable.

Private local prefixes can be attached after packaging each disjoint root with `python -c "from pathlib import Path; from physgraph.foundation.transport import result; result(Path('outputs/pilot/F32-H1'),Path('outputs/F32-prefix.zip'))"`. For WSL run from the Linux filesystem. Local disk reserve is 25 GB. Temporary Kaggle workers use an explicit 2 GB runtime floor after bootstrap. No external upload, public notebook or release is part of the builder.

## Reference build

These private ZIP digests refer to the local build. Packaging dates and a different runtime builder can change transport hashes. The notebooks bind the study file manifest, which in turn pins every runtime member. For an independent rebuild regenerate the notebooks in the same operation.

| Private file | SHA-256 |
|---|---|
| ab-runtime.zip | a7b0b4c2bcbd0fbf63c82128e6b7d7c864a84d249f9d62c0c0289cd22d77891b |
| ab-study.zip | 50556af5d671e917ca24a26ffe90fc6cbf98d2af22eded180288e2895dd2906e |

Local production completed both trajectories. For an independent rescore attach the two pilot ZIPs and the two full ZIPs listed in [storage.json](storage.json) directly to 02 alongside the three required private datasets. The full ZIPs start at step 65. A single full ZIP per trajectory will fail the chain check.

## Local execution of the three notebook launchers

[Recorded checks](notebook_validation.json) used a new isolated offline runtime per invocation with only the two mount paths replaced by local equivalents. The notebooks passed nbformat validation and all code cells parsed. The following reproduction uses the existing completed jobs and keeps a separate test version.

1. Attach study, runtime and F32-H1-pilot.zip to 00. Its returned step must be 64 with the original prefix tip.
2. With those same attachments use 01, JOB F32-H1, RESUME True, STOP_AT 96, SESSION_SECONDS 800. Inspect the result ZIP. The exported segment must be 00096 alone. Compare both NPZ members as bytes with their counterparts in the original F32-H1-full.zip. They were identical. An initial external test tried to subtract the string checksum fields. Byte comparison and separate array comparisons corrected that test on the same result. Never attach this test branch alongside the production chain.
3. Use a fresh private version of 02 with the four production ZIPs, Full, study and runtime. Both CSVs and verified.json matched the local production comparison byte for byte. The four comparison JSON objects were equal after removing the peak_process_KiB counter from each. These checks exercised the ZIP route in Linux. Expanded Kaggle mounts, hosted hardware and session expiry were not exercised.

To check structure on a machine with nbformat available, and to compare an exported test version, run the following from the branch root after setting VERSION to the test result ZIP. The test uses the private files from the same machine and runtime build. Different compressors may require comparing decoded FP64 arrays instead of NPZ byte streams.

```bash
python - <<'PY'
from pathlib import Path
import ast, nbformat
for file in Path('notebooks/numerical-foundation').glob('*.ipynb'):
    nb = nbformat.read(file, 4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
PY
for name in field.npz older.npz; do
  cmp <(unzip -p "$VERSION" "segment-00096/$name") <(unzip -p outputs/private-exports/F32-H1-full.zip "segment-00096/$name")
done
```
