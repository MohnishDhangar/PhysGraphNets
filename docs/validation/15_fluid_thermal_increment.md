# CPU wake, cavity pressure and viewer evidence

The work started from `research/flow-solver-deliverables` at `5178b4b`. The experiments used Python 3.12.13 and float64 on an AMD Ryzen 5 5600H with one OpenMP and OpenBLAS thread. DFG and the independent heat checks used DOLFINx 0.10.0 and PETSc 3.25.6. The pressure study used Torch 2.10.0+cpu. `112c55a` is the implementation revision used for the final pressure study and fixture generation. The DFG and thermal replays ran from the original clean `5178b4b` checkout. The GitHub `main` revision `3162520` is an ancestor of both. Review the research branch against that revision, including the pre-existing scalar and thermal research commits. Generated evidence stays in ignored output directories.

## DFG wake refinement

The archived full study reproduced the following finest-pair history differences. The spatial pair also failed the 3% lift and final pressure summary gates. The temporal pair failed the same two summary gates. Approximately 99.98% of the squared lift-history discrepancy in each comparison fell after 4 s. [Historical audit](../../../../outputs/dfg_increment_20261128.7bS0bX/dfg_audit/manifest.json)

| Finest pair | Drag RMS | Lift RMS | Signed pressure RMS | History limit |
| --- | ---: | ---: | ---: | ---: |
| Spatial | 0.378% | 18.973% | 14.635% | 5% |
| Temporal | 0.156% | 14.917% | 4.252% | 5% |

The level-2 restart verified all three committed segments. The archive retained the original velocity projection and pressure first became available at 0.02 s. Independent evolution agreed within `6.90e-15` in velocity and `3.66e-15` in pressure. The observed progress included local integration, committed chunk counts and a distinct independent phase. The regression compares streamed and ordinary force, flux and pressure histories. [Restart manifest](../../../../outputs/dfg_increment_20261128.7bS0bX/dfg_resume_smoke/manifest.json) · [Observed progress](../../../../outputs/dfg_increment_20261128.7bS0bX/progress_observed.json)

Each MUMPS startup pilot covered two steps at `dt=.0025`, with one step per archive chunk. The level-32 run also advanced an independent reference, which agreed within `1.24e-14` in velocity and `1.56e-14` in pressure. All pilots passed the discrete checks. Prescribed and no-slip nodal errors were zero. The resource assessment includes the complete tag and mesh summaries, force and signed pressure samples, checks and observed CPU and disk costs. [Resource assessment](../../../../outputs/dfg_increment_20261128.7bS0bX/resource_assessment.json)

| Level | Cells | Velocity DOFs | Pressure DOFs | Local solve and archive | Peak RSS | Pilot archive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4,148 | 17,256 | 2,240 | 2.43 s | 199 MiB | 1.26 MiB |
| 16 | 14,642 | 59,888 | 7,651 | 8.55 s | 455 MiB | 4.33 MiB |
| 32 | 55,252 | 223,644 | 28,285 | 39.34 s | 1,485 MiB | 16.13 MiB |

The level-32 independent replay took a further 19.73 s. Applying the measured startup rates to 12,000 local and 3,200 independent steps projects **35.5 h local and 8.8 h independent**. The uncompressed field, overlapping history and checkpoint accounting projects **25.6 GiB** plus overhead. Approximately 89.9 GiB was free at measurement. Startup includes fixed setup and omits developed-wake behavior, so these estimates are for capacity planning. The full run is pending a long CPU allocation and has no new qualification result for the 3% published summaries, 0.05 s peak times, 5% spatial and temporal histories, 5% surface/reaction comparison, complete-trajectory discrete checks or full independent replay. [Frozen schedule](../../configs/experiments/cylinder_flow_fine_streamed.json) · [Qualification runner](../../scripts/qualify_cylinder_flow.py)

## Finer-mesh cavity pressure

The original and corrected study replays both returned `development_failed`. For the two historical finer-mesh misses, the pressure correction had mean mass-inner-product cosine 0.306 and 0.317 with the actual FEM defect. The same seed had cosines 0.887 and 0.910 on the seen pair. The missed finer cases had correction norms of 0.834 and 0.695 relative to the corresponding interpolation defect, aggregated over time. The diagnostic motivated a spatial pressure feature. [Raw replay](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/baseline_reproduction/manifest.json) · [Correction replay](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/archived_replay/manifest.json) · [Per-time diagnostic](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/pressure_diagnostic/manifest.json)

The candidate area-averages coarse P1 pressure gradients (g_i) at vertices, then forms an edge midpoint enrichment ((g_i-g_j)\cdot(x_j-x_i)/8). The three P2 edge shape functions interpolate those enrichments onto fine P1 query vertices. The head receives the enrichment divided by (h^2), the recovered gradient mismatch divided by (h), and the coarse pressure, coordinates, case parameters, time and log spacing. Here (h) is the longest coarse mesh edge. It predicts a P1 pressure residual scaled by (h^2) and enforces the integral mean-zero gauge. The ablation zeroes the patch features, preserving parameter count, initialization, data, optimizer, budget and FE-mass checkpoint criterion. All learned arms use the same archived velocity and temperature estimates and the same velocity projection. [Pressure feature](../../src/physgraph/fem/pressure_patch.py) · [Study configuration](../../configs/experiments/cavity_pressure_patch.json)

Training uses eight new identities on `4→8` and `6→12`. Development uses four other identities, split equally between seen `4→8` and unseen `8→16`. All solve six timesteps at `dt=.025`. Each ratio below is the mean across cells of time-mean pressure L² error divided by that of the matched projected interpolation. The advancement thresholds apply in each individual cell to all three fields and the boundary and divergence checks.

| Method | Seen pressure ratio | Seen cells passed | Finer pressure ratio | Finer cells passed |
| --- | ---: | ---: | ---: | ---: |
| Archived scaled model | 0.458 | 6/6 | 0.948 | 4/6 |
| New pressure head without patch | 0.893 | 6/6 | 0.984 | 0/6 |
| New pressure head with patch | 0.267 | 6/6 | 0.422 | 6/6 |

The worst finer pressure ratio was 0.479. On that mesh pair, mean velocity and temperature ratios were 0.839 and 0.652. The candidate had zero prescribed nodal errors, maximum weak divergence `3.57e-15`, maximum absolute mean pressure `1.23e-15`, and maximum absolute heat-balance defect `1.44e-2`. The latter is a diagnostic and records the remaining heat-equation discrepancy in the shared temperature/velocity prediction. The study took 20.5 s and peaked at 436 MiB RSS, with 6.9 s in paired solves and archive generation and 0.70 s in graph, transfer and feature preparation. The manifest records per-arm inference and projection times and near-wall diagnostics. This is coarse-solve-conditioned supervised reconstruction. All three passing checkpoints were byte-identical across the two development replays. The frozen checksummed protocol has eight disjoint identities and records the exact checkpoints, comparator and thresholds. Locked evaluation awaits the project decision. [Final development manifest](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/patch_development_final/manifest.json) · [Representative pressure fields](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/patch_development_final/pressure_representative.png) · [Worst finer cell](../../../../outputs/cavity_pressure_increment_20261128.XgkMTE/patch_development_final/pressure_worst.png) · [Frozen holdout](../../configs/qualification/cavity_pressure_patch_locked_01.json)

## Heated channel viewer fixture

The numerical channel replay passed all 145 checks. The viewer bundle uses the verified 256-cell and 1,024-cell solutions and includes both native archives. The comparison uses 571 common points and one exterior mask. Velocity and temperature have 33 time states starting at zero. Pressure has 32 states starting at the first solved time, 0.00625 s. Independent probes at vertices, edge midpoints and cell interiors agreed to `5.69e-14` K for temperature, `2.23e-16` m/s for velocity and `2.23e-16` m²/s² for pressure. A second independent point-location audit verified common-point coarse, fine and difference samples across stored times. Automated checks exercise checksum failures, the exterior and hole masks, and native P2 polynomial evaluation. The export is ready for the later interactive showcase phase. [Format and regeneration](../viewer_fixture.md) · [Thermal replay](../../../../outputs/viewer_fixture_increment_20261128.7SkMrt/thermal_replay/manifest.json) · [Viewer bundle](../../../../outputs/viewer_fixture_increment_20261128.7SkMrt/channel_bundle/manifest.json) · [Common-query audit](../../../../outputs/viewer_fixture_increment_20261128.7SkMrt/independent_common_queries.json)

## Software verification

The full suite on clean `112c55a` returned **650 passed and 10 skipped**. Nine skips require enabled real-GPU runs and one exercises the missing-FEniCSx path. The minimal CPU subset returned **72 passed and 10 skipped**, with nine independent FEniCSx cases and one Torch case skipped. The checks covered nonzero prescribed values, positive triangle areas and orientation, mixed thermal flux signs, native P1/P2 transfer, fail-closed cavity gating and the DFG restart. [Full regression](../../../../outputs/fluid_thermal_verification_20261128.OepytM/full_pytest.log) · [Minimal CPU regression](../../../../outputs/fluid_thermal_verification_20261128.OepytM/base_pytest.log)

The sine mesh convergence demo at `n=8,16,32` returned relative L² errors `0.04221224`, `0.01075142`, `0.00270066` and relative H¹ seminorm errors `0.19437753`, `0.09792576`, `0.04905618`. These retain approximately second-order L² and first-order H¹ convergence. [Convergence manifest](../../../../outputs/fluid_thermal_verification_20261128.OepytM/convergence/convergence_manifest.json)

## Reproduction

Use fresh ignored output destinations. Run the DFG and thermal commands from the pinned `5178b4b` checkout. Run the pressure and fixture commands from `112c55a`. Set `MPLCONFIGDIR` to a fresh writable directory.

```bash
root=/home/mohnish/Projects/PhysGraphNN
py="$root/.fenicsx-env/bin/python"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-replay-mpl.XXXXXX)"
run=$(mktemp -d "$root/outputs/fluid_thermal_replay.XXXXXX")
prior="$root/.reproduced-env/thermal-transport-20261125/outputs/cavity_learning_20261125"

cd "$root/.reproduced-env/thermal-transport-20261125"
"$py" scripts/audit_cylinder_refinement.py --archive "$root/outputs/cylinder_full_qualification_20261112" \
  --output "$run/dfg_audit/manifest.json"
"$py" scripts/run_cylinder_flow.py --level 2 --dt .02 --final-time .02 --chunk-steps 1 --output "$run/smoke"
"$py" scripts/run_cylinder_flow.py --level 2 --dt .02 --final-time .06 --chunk-steps 1 \
  --resume --fenicsx --output "$run/smoke"
for level in 8 16 32; do
  extra=()
  if [ "$level" = 32 ]; then extra=(--fenicsx); fi
  "$py" scripts/run_cylinder_flow.py --level "$level" --dt .0025 --final-time .005 --chunk-steps 1 \
    --linear-backend mumps "${extra[@]}" --output "$run/pilot_level$level"
done
"$py" scripts/run_thermal.py --config configs/experiments/thermal_channel_study.json --output "$run/thermal"
(cd "$prior" && sha256sum -c SHA256SUMS)

cd "$root/.reproduced-env/cavity-pressure-run-20261128"
"$py" scripts/run_cavity_pressure.py diagnose --config configs/experiments/cavity_learning_correction.json \
  --prior "$prior" --output "$run/pressure_diagnostic"
"$py" scripts/run_cavity_pressure.py develop --config configs/experiments/cavity_pressure_patch.json \
  --prior "$prior" --output "$run/pressure_development"
"$py" scripts/build_viewer_fixture.py --study "$run/thermal" --output "$run/channel_bundle"
```

Run the complete DFG qualification in the provisioned allocation. For a restart, keep the same checkout, config, backend, thread settings and output path and add `--resume`.

```bash
cd "$root/.reproduced-env/thermal-transport-20261125"
(cd configs/experiments && sha256sum -c cylinder_flow_fine_streamed.sha256)
"$py" scripts/qualify_cylinder_flow.py --config configs/experiments/cylinder_flow_fine_streamed.json \
  --output "$run/dfg_qualification"
```
