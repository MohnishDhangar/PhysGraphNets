# Reproduce from a clean checkout

Use Linux x86-64 with the repository root as the working directory. Paths below are relative. Keep generated files in ignored outputs. Never replace an existing result to repeat a command. For a clean rerun use another worktree or change both --work and the paths in the commands. Scientific evidence is private input. The branch deliberately omits the large native histories.

## Compact checks without private inputs

In a full clone, run the following from the repository root. The verifier uses only the Python standard library and Git. For a source snapshot without history omit --history. These checks cover the recorded clocks, resolved run identities, source bytes and independent recalculation of the spatial decisions from published scores. Re-evaluating finite elements from trajectories requires the private data described below.

```bash
D=docs/numerical-foundation-phase-a-b
(cd "$D" && sha256sum -c SHA256SUMS)
python "$D/verify_delivery.py" --history
```

## Environment and controls

Use an existing compatible CPU environment or recreate the explicit lock. For the isolated development worktree on the original host, the existing interpreter is ../.fenicsx-env/bin/python. On a fresh checkout the first two lines below use micromamba. The alternative offline bootstrap is in the [notebook guide](KAGGLE_EXECUTION_GUIDE.md).

```bash
micromamba create -y -p "$PWD/.fenicsx-env" -f configs/environments/fenicsx-linux-64.explicit.txt
export PATH="$PWD/.fenicsx-env/bin:$PATH"
export PYTHONPATH="$PWD/src" MPLBACKEND=Agg MPLCONFIGDIR="$PWD/outputs/mpl" UCX_TLS=self
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=docs/numerical-foundation-phase-a-b
W=outputs
O=outputs/results
mkdir -p "$O"
F=PhysGraphNets_Ellipse_1p25ms_Both_Experiments_Full_2026-12-11.zip
Z="$F"
test -f "$Z" || Z="../$F"
sha256sum "$Z"
(cd "$D" && sha256sum -c SHA256SUMS)
python -m pytest -q
python scripts/mesh_convergence.py --sizes 8 16 32
python "$D/audit.py" "$Z" > "$O/replay.txt"
python -m physgraph.foundation replay --archive "$Z" --work "$W" --out "$O"
python -m physgraph.foundation prepare --archive "$Z" --work "$W" --out "$O"
```

The CPU test suite also uses pytest and optional existing CPU Torch tests. The original environment includes a CPU Torch overlay. See configs/environments/torch_cpu.txt for prior optional tests. Torch is not needed to generate or score the channel trajectories. The Full archive must hash to 7ee94921f5f90c821146111fa70cbc5f5a5368f901b84b2830985f5eca247e70. The primary reports use that exact archive. Materially changed clocks, bad DOFs, seals, field dtypes, incomplete records or changed archived scores must stop the investigation.

## Restore the original private record without a new solve

If the four private version ZIPs listed in [storage.json](storage.json) are available, place them in outputs/private-exports using their original names. Prepare the parent and H1 inputs above first. This path restores only those exact study versions. Skip the pilot, production, retry and package commands. If the original solver directories are already present, skip restoration too.

```bash
python notebooks/numerical-foundation/restore_private.py --work "$W"
```

The [restore helper](../../notebooks/numerical-foundation/restore_private.py) checks each ZIP digest and file manifest, refuses existing targets and restores the matching [15 process monitor receipts](process_receipts.json) in the layout used by the resource reporter. The missing supervisor measurement for the interrupted F attempt stays missing. Run the verification and comparison commands below. For other disjoint notebook versions use the [notebook guide](KAGGLE_EXECUTION_GUIDE.md).

## Run only if new solutions are needed

Check the two generated mesh digests against mesh_manifest.json. Allow one single-thread factorization worker, 25 GB disk reserve and memory for other applications. These commands are for a fresh reproduction. For already available jobs skip to verification. The two pilots and their continuations use disjoint directories.

```bash
for j in F32-H1 R32-H1; do
  python -m physgraph.foundation.monitor "$W/$j-pilot.log" "$j" "$W/$j/mesh.msh" "$W/pilot/$j" --until 64 || break
done
for j in F32-H1 R32-H1; do
  for end in 960 1856 2752 3648 4544 5440 6400; do
    python -m physgraph.foundation.monitor "$W/$j-$end.log" "$j" "$W/$j/mesh.msh" "$W/full/$j" --prior "$W/pilot/$j" --until "$end" --seconds 1800 || break 2
  done
done
```

For recovery, use the same working root and all immutable earlier roots exactly once. For example the following continues to the next selected absolute step and leaves completed blocks untouched. Change the log filename for every new attempt. STOP must exceed or equal the verified cursor. A partial time-budget stop may need another invocation.

```bash
j=F32-H1
STOP=6400
python -m physgraph.foundation.monitor "$W/$j-retry.log" "$j" "$W/$j/mesh.msh" "$W/full/$j" --prior "$W/pilot/$j" --until "$STOP" --seconds 1800
```

## Verify and report

Run only after both trajectories are complete. The package command is for newly generated jobs. Existing research archives stay in place.

```bash
python -m physgraph.foundation verify --work "$W" --out "$O"
python -m physgraph.foundation matrix --archive "$Z" --work "$W" --out "$O"
python -m physgraph.foundation figures --work "$W" --out "$O"
if [ ! -e "$W/private-exports" ]; then
  python -m physgraph.foundation package --work "$W" --out "$W/private-exports"
fi
python -m physgraph.foundation report --archive "$Z" --work "$W" --out "$O"
(cd "$O" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
```

The report command regenerates the experiment manifest, local storage measurements, resolved configurations, shared-change bounds and lift event table after packaging. The matrix produces the unshifted CSVs and four JSON score records. Figures use the current and archived native states. Integrity seals include timings, so their hashes can differ between independent executions. Compare numerical arrays and clocked diagnostics with explicit tolerances. Never concatenate by filename alone.

## Optional historical and geometry checks

The external scorer needs PhysGraphNets_Stage3_Research_and_Conversation_Handoff.zip. The closeout also uses Stage3_Closeout.zip and its separately recovered decision.csv. The other commands use historical experiment trees. Set HIST to the directory containing the original ZIPs and outputs, and ELLIPSE and LIFT to the corresponding worktree output directories. Full contains all native fields required for the main paired experiment. It does not replace the older 5 ms or 20 ms inputs.

```bash
HIST=..
ELLIPSE=../../PhysGraphNN-ellipse/outputs/ellipse
LIFT=../../PhysGraphNN-lift/outputs/lift
python -m physgraph.benchmarks.dfg "$HIST/PhysGraphNets_Stage3_Research_and_Conversation_Handoff.zip" > "$O/dfg.csv"
cmp "$O/dfg.csv" "$D/dfg.csv"
mkdir -p "$O/control"
python -m physgraph.benchmarks.qualification "$HIST/Stage3_Closeout.zip" "$HIST/stage3_closeout/decision.csv" "$O/dfg.csv" docs/stage3-release/regression/summary.json "$O/control"
cmp "$O/control/status.csv" docs/stage3-release/status.csv
python -c "from physgraph.foundation.history import extra,Path; extra(Path('$HIST/outputs/ellipse_f32_5ms/F32-5ms'),Path('$W/native/F32-2p5ms'),Path('$HIST/outputs/ellipse_f32_wake_probes/histories.csv'),Path('$O'))"
python -c "from physgraph.foundation.history import old_layouts,Path; old_layouts(Path('$ELLIPSE'),Path('$LIFT'),Path('$O'))"
git show abfcc19:docs/PhysGraphNets_Stage2_Scientific_Handoff.zip > outputs/stage2-evidence.zip
python -c "from physgraph.foundation.provenance import intake,Path; intake(Path('$HIST'),Path('$O'))"
python -m venv --without-pip outputs/mesher
python -m pip --python outputs/mesher/bin/python install --no-deps gmsh==4.15.2
python -m physgraph.foundation fixtures --work "$W" --out "$O" --tool "$PWD/outputs/mesher/bin/gmsh"
```

The provenance command additionally requires the original local qualification/ellipse-lift Git object 4dac164 and Stage 3A/B archives. If that object is unavailable in a clean clone, verify executed sources against source_manifest.json and the Full snapshot. The scientific comparison itself needs neither the private historical branch nor Gmsh. All evidence, plots and summaries under docs are compact research records. Timing, filesystem seals and host inventory are specific to the generating machine.

## Delivery and recovery audit

After preparing the original inputs and completing or restoring the two H1 jobs, use a fresh results directory for these read-only checks. The last line creates one optional portable product. Omit --diagnostic-fp32 for FP64 only. Passing the reported reference_id into physgraph.foundation.export.verify opens the FP64 content with integrity verification. Retain the original job directories for restart.

```bash
python -m physgraph.foundation rehearse --work "$W" --out "$O"
python -m physgraph.foundation audit-export --archive "$Z" --work "$W" --out "$O"
python -m physgraph.foundation export --archive "$Z" --work "$W" --out "$W/portable" --job F32-H1 --diagnostic-fp32
```
