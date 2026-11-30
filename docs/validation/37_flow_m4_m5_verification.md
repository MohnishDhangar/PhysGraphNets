# M4 and M5 verification

The pinned CPU verification revision is
`6384d18556bba968e5c6ad44c3217b77545225ae`. It used Python 3.12.13,
one MPI rank, a single numerical-library thread, CPU float64, and the
project's FEniCSx environment. Later report commits record the results.

| Check | Exit | Result |
| --- | ---: | --- |
| M4/M5 and focused flow pytest suite | 0 | 84 passed |
| Flow checkpoint and archive pytest replay suite | 0 | 84 passed |
| Archived level-8 locked score replay | 0 | N1 and Nstar both reproduced the sealed independent scores |
| M4-0 registry replay | 0 | Both archives, seals and historical ledger verified |
| Scalar convergence demo | 0 | Relative L² errors 0.04221, 0.01075 and 0.002701 at grids 8, 16 and 32 |
| Full pinned CPU suite | 0 | 755 passed, 10 skipped in 209.30 s |

Nine skips require an explicitly enabled real GPU run. One covers the
missing-FEniCSx dependency path. The remesh preflights each exited 2 after passing the mesh gate and
recording the missing independent reference. The startup profile
admission refusals and the successful level-16 and D0 requests have
their own stage ledgers.

## Executed verification commands

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
py=../../.fenicsx-env/bin/python
out=outputs/m4-final-verification

"$py" scripts/run_flow_m4.py registry --output "$out/registry.json"
"$py" scripts/run_flow_m3_cold_stream.py offline "$out/level8_replay.json"
"$py" -m pytest -q tests/test_flow_m4.py tests/test_flow_m5.py tests/test_flow_n1_m3.py \
  tests/test_flow_m3_cold_stream.py tests/test_flow_m3_memory_diagnostic.py \
  tests/test_flow_m3_level16_observer.py tests/test_flow_nonlinear_wake.py \
  tests/test_flow_wake_phase.py tests/test_flow_outlet_consistency.py \
  tests/test_prepared_cylinder_flow.py tests/test_cylinder_flow.py \
  tests/test_flow_solver_deliverables.py
"$py" -m pytest -q tests/test_flow_checkpoint.py tests/test_flow_archive.py
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$out/convergence"
"$py" -m pytest -q
```

[Final verification commands, exit codes and logs](../../outputs/m4-final-verification/) ·
[Archived score parity](../../outputs/m4-final-verification/level8_parity/saved_level8_parity.json) ·
[Scalar convergence](../../outputs/m4-final-verification/convergence/convergence_manifest.json)

## Final telemetry integrity check

Five watchdog log digests in earlier attempt manifests covered the
prefix flushed at the time of hashing. Each stored digest verified
the corresponding complete-line prefix of the retained file. The
evidence index preserves the original prefix boundaries and hashes
the full files. The audit also matched 62 other indexed campaign
artifacts exactly. The controller now flushes telemetry before
hashing, and the watchdog regression checks the complete file digest.

The telemetry fix was tested at
`32a53d650ae229e194e62f580e469562d52b0536`. The command
`python -m pytest -q tests/test_flow_m4.py -k "watchdog or profile_recheck"`
exited 0 with 3 passed and 5 deselected. The full
`python -m pytest -q` suite exited 0 with 755 passed and 10 skipped
in 193.29 s. The scalar convergence command above also exited 0
with the same three L² errors.

[Final telemetry verification](../../outputs/m4-telemetry-verification/) ·
[Checksummed evidence index](../../outputs/m4-evidence-index.json)
