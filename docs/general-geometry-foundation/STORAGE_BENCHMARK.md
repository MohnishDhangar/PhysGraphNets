# Storage and recovery

**Use immutable FP64 NPY trajectory files with memory mapping and a compressed static graph per mesh.** Keep existing authoritative solver checkpoints and evidence intact. For new runs, consider linking accepted current fields to sparse, verified previous-step histories only after recovery equivalence has independently passed.

[Raw measurements](evidence/storage.json) · [padded capacity scenarios](evidence/capacity.json) · [benchmark implementation](../../src/physgraph/general/storage.py) · [archived A/B costs](../numerical-foundation-phase-a-b/storage.json)

## Measured sample

The read-only adapter checked the identities, all segment links, file hashes and terminal seal before exporting the last 12 F32-H1 outputs, 7.56–8 s. There were 124,914 FP64 values per frame and 11,991,744 raw bytes. The temporary export reproduced every velocity and pressure byte. The 2,411,784-byte static graph is separate and excluded from the timings. No field, checkpoint or credential is published.

The host had 7,432,832 KiB RAM and 31.84 GB free at the history run, with a 25 GB reserve. All trials were serial. Compare three warm-cache trials per format, using median wall times for writes including file fsync, an all-coefficient read and sum, and five random row reads with a fresh open each time. The row order was 6, 1, 9, 8, 11. NPZ decodes the whole member once for sequential use. The four-row NPY chunks and per-frame NPZ files are reopened per requested row. HDF5 and Zarr use one time row per chunk. Process CPU times include decoding, library overhead and summation. Python-traced peak allocations exclude page cache and some native buffers. The maximum process footprint cannot be inferred from them.

| Representation | Stored MB | Raw/stored | Write ms | All ms | Random ms/row | CPU ms/row | Traced MB, all / random | Rows quarantined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain NPY | 11.992 | 1.000 | 11.46 | 2.30 | 1.102 | 1.081 | 12.00 / 12.00 | 12 |
| Memory-mapped NPY | 11.992 | 1.000 | 11.18 | 1.06 | 0.263 | 0.261 | 0.04 / 0.04 | 12 |
| Compressed NPZ | 11.365 | 1.055 | 360.02 | 50.90 | 42.945 | 42.343 | 13.11 / 13.11 | 12 |
| Four-row NPY chunks | 11.992 | 1.000 | 14.00 | 3.20 | 0.249 | 0.248 | 0.05 / 0.04 | 4 |
| NPZ per frame | 11.367 | 1.055 | 364.68 | 45.32 | 3.639 | 3.600 | 2.12 / 2.11 | 1 |
| HDF5 | 11.996 | 1.000 | 14.15 | 5.86 | 0.602 | 0.583 | 12.00 / 1.01 | 12 |
| HDF5 gzip | 11.369 | 1.055 | 353.27 | 44.55 | 3.846 | 3.805 | 12.00 / 1.01 | 12 |
| Zarr v3 default codec | 11.406 | 1.051 | 66.22 | 27.52 | 3.338 | 3.447 | 13.99 / 2.99 | 1 |

All formats were bitwise exact at full and random access. A deliberate truncation on a disposable copy changed the selected file's SHA-256 in each trial. Quarantine assumes a file is the trust unit. For chunked files the unaffected final row was reread exactly. This tests detection and isolation. Recovery from arbitrary loss remains unevaluated. There were no cold-cache, network, remote object store or long-trajectory measurements. Benchmark library versions were NumPy 2.5.4, h5py 3.16.0 and Zarr 3.4.2. Only NumPy is required for ordinary native array access.

NPY is simple to inspect and map locally. Chunked NPY adds a small indexing and checksum burden and can reduce the loss radius of a staged export. Whole NPZ saved about 5.2% on these late fields at high CPU cost. HDF5 supplies portable slicing with an additional binary library and shared-file failure domain. Zarr offers chunk isolation with more metadata, files and codec/runtime dependencies. Revisit it if a remote storage workload is demonstrated. These random access times exclude the trusted catalog's one-time bundle verification.

## Archive policy

F32-H1 used 199.862 MB raw for 200 current outputs, 99.931 MB for a potential FP32 copy and 360.774 MB for its complete native directory, including compressed current **and** older velocity. R32-H1 used 360.884 MB on disk. Adding all three representations permanently duplicates current fields. Keep the original sealed evidence as the authority, materialize a verified mapping only for active jobs, discard no source evidence and regenerate derived caches on demand. For a future qualified archive, store current fields once and let restart receipts refer to them by digest. A completed output from a different trajectory or stage is never a substitute.

An archival test recovered the preceding FP64 velocity for step 6,400 from step 6,399 and checked controller, clock, source seal and solver identity. It did not replay the flow. Before thinning, independently compare uninterrupted execution, clean-process restart and forced interruption on startup, mid-run, late wake and refresh boundaries. Check the field series, clocks, diagnostics, solver decisions and acceptance criteria. Preserve the original history if replay differs or requires missing solver state.

At the historical 32 steps per output and a scenario cost of 0.56 s/step, retaining complete history every 1, 5 or 10 outputs gives at most 31, 159 or 319 steps of replay before the next point, assuming a valid initial point and terminal seal. The latter two add up to 71.68 or 161.28 s over the first case. These are arithmetic scenarios. Require start and terminal coverage and only use verified refresh boundaries. Recalculate for the selected clock and restart rules.

## Capacity in decimal GB

The baseline calculator uses 200 outputs, 1 MB current and 0.85 MB older per row, plus 8 MB per trajectory. It gives 88.07 / 659.61 GB for pilot / expansion with both copies and scratch. Thinning every trajectory to one history in ten would give 52.43 / 392.63 GB under those assumptions. **Do not plan against the near-fit.** It assumes sparse qualification controls, little headroom and the example mesh sizes.

The conservative table allows 1.05 MB per current row, 0.92 MB per prior velocity and 12 MB for topology, diagnostics and packaging. Include 20% alternate layouts, 10% timestep controls, 10% failed-job allowance, 10% fourfold-resolution variants and four anchors. That adds 52 or 388 full-size equivalents to the base 60 or 480. Protect all those controls at full history. Retain a full backup and allow nine full equivalents for two fourfold working copies and one extraction. Figures omit permanent FP32 caches. Each extra persistent raw FP32 copy would add roughly 0.10 GB per H1-sized run.

| Hypothetical primary history | Primary GB/run | Pilot single | Pilot total | Expansion single | Expansion total |
|---|---:|---:|---:|---:|---:|
| Every output | 0.4060 | 45.472 | 94.598 | 352.408 | 708.470 |
| Every fifth | 0.2588 | 36.640 | 76.934 | 281.752 | 567.158 |
| Every tenth | 0.2404 | 35.536 | 74.726 | 272.920 | 549.494 |

Reproduce with `projection(current_mb=1.05, history_mb=0.92, overhead_mb=12)`. For the protected-controls entries multiply each primary count by its selected cost, add all other equivalents at 0.406 GB, double that result and add 3.654 GB scratch. All backup-inclusive expansion estimates exceed 400 GB. A single offsite copy may fit with another independent backup elsewhere. The laptop cannot house even the pilot while retaining the reserve. Stage a small verified working set, check quota before every batch, and stop if there is no safe second copy. No upload, checkpoint deletion or dataset campaign took place.
