# Compute, data retention and delivery economics

[Roadmap](README.md) · [Scientific gates](EXECUTION.md) · [Evidence](EVIDENCE.md)

## Where each job belongs

| Location | Work | Constraint |
|---|---|---|
| Local laptop | Review, unit tests, tiny CPU verification, split checks, selective score replay, archive verification and eventual user-side inference benchmark | Work within the reported 100 GB free. Avoid large concurrent factorization jobs and a training stack tied to the laptop GPU. |
| Kaggle CPU | Time the exact candidate, then run independent numerical cases, deterministic conversion, scoring and restart tests | Validate each allocation. Serialize large jobs by default. |
| Kaggle GPU, future phase only | Supervised and physics ablations after explicit stage opening | Do not allocate an accelerator for FEM, downloads or data conversion. Record actual model, memory, precision, throughput and queue delay. |
| GitHub | Reviewed code, frozen protocols, source pins, compact manifests, failure counts, checksums, summaries and decisions | No raw trajectory trees, secrets, notebook session state or private dataset URLs. No Drive dependency for this report. |

These are operational recommendations. No account allowance, available accelerator, session duration or notebook output cap is assumed. Before committing a version check the account's displayed allowances and current platform restrictions. Record Python and package versions, CPU model, affinity, cgroup CPU quota, memory limit, free working space, output restrictions and measured read/write rates. CPUs visible to the kernel may exceed the cgroup quota. Stop before a job that cannot checkpoint inside the observed allocation.

## First execution queue

1. **Replay and preflight.** Pin a reviewed package archive and its lock. Use the same CLI locally and in Kaggle. Resolve exactly one matching input by manifest hash, handling both archives and expanded datasets. Fail with a list of seen IDs for missing or conflicting inputs. Check the effective clock against state metadata and expected job ID. Run the small restart test before any batch.
2. **Refinement and mesh validation.** Generate the two fixed-polygon children once. Store parent-segment correspondence, boundary group totals, node/element counts, quality and mesh digests. Reject missing corners or a moved boundary. This step needs no time evolution.
3. **Two CPU pilots.** Set OMP, MKL and OpenBLAS worker threads to one before imports. Use one process first. Measure setup, factorization, accepted steps/s, scoring, serialization, peak memory for the entire process tree and bytes/step. Keep the prefix and continue it. Sample a later wake segment when available. A startup-only extrapolation is provisional.
4. **Production and recovery.** Complete each child from its own validated checkpoint, adapting segment length to measured resources. Only try two separate single-thread workers when memory and CPU allow. Require a sustained improvement of at least 20% in accepted and scored trajectories/hour over one worker, with consistent scores and peak aggregate memory below 70% of the allocation. Compare equal workloads and at least three windows. Under contention use one worker.
5. **Independent scorer.** Accept exact job IDs, expected outline and layout identifiers, clock, seals and parent digests. Require contiguous histories ending at physical t=8. Run the three pair comparisons plus the archived control. Publish the decision table including failed rows before scheduling new families.

Use a small number of parameterized jobs. A manifest entry selects mesh and clock. Editing a copied notebook title must never change the scientific identity. Separate the read-only input, isolated scratch and final export. Stream child-process output to a persistent log and show the first failing command, dependency and traceback in the notebook.

## Recovery contract

- One stable run ID hashes the physical problem, mesh, integrator, effective step, code and environment. Each attempt records its own ID, parent digest, start/end step, state checksum and timings. Keep intervals unambiguous, e.g. a state at k is followed by new rows k+1 through m.
- Write into a temporary directory, verify contents, atomically finalize and mark complete last. Persist velocity, actual chronological previous velocity, pressure, time, step, step-size history, refresh/controller state, mesh/DOF hashes and the diagnostics cursor. Restore an equivalent factorization or prove rebuilding it preserves the required result. Test interruption before and after a commit.
- Set a conservative stop from remaining session time, measured slow-step cost and export duration. Reserve at least 20% of the usable window or twice the observed finalization time, whichever is larger. Reduce the segment if output limits dominate. `VERSION_COMPLETE` can be a valid partial. Only contiguous coverage and `COMPLETE` at the target make a final trajectory. A saved file on ephemeral storage alone is not a recovery point.
- Save a private committed version, inspect the output file list, fetch that exact version and verify hashes before reattaching for continuation. The [CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/b1c259cf950700943f3b2f9c399e8092bdb7761d/docs/kernels.md) supports versioned downloads such as `kaggle kernels output owner/slug/2 -p recovered-v2`. Check the installed CLI version. Make no assumptions about queue delay. Avoid duplicate queued versions unless independent jobs have disjoint IDs.
- Do not automatically select the newest folder, discard previous output, or join partially overlapping histories. Accept a duplicated segment only when its identity and content digest match. Refuse gaps, changed mesh/clock, divergent branches or conflicting step records.

## Resource model

From the archived 1.25 ms `complete.json` records, F32 reported 779.370 s, 94,033,211 bytes and 341,356 KiB peak RSS. R32 reported 775.803 s, 94,068,421 bytes and 331,244 KiB. These are run-specific measurements from the generating host. They exclude the new qualification campaign. They do not predict a Kaggle session.

F32 has 3,511 vertices and 10,419 unique edges. Two velocities at 13,930 sites plus 3,511 pressures give 31,371 scalars per frame. A compact supervised cache is 31,371 × 200 × 4 = 25,096,800 bytes per trajectory before metadata. FP64 for those same current fields alone is 50,193,600 bytes. Keep meshes static and store topology once. Keep restart histories separate. Chunk examples by whole trajectory using plain NumPy arrays and a JSON index. Memory-map an unpacked active shard, verify shape, units and hashes, and normalize using training data only. Do not materialize graphs per frame.

| Scenario using the F32 rate only | Single-worker wall hours | Reported native GB | Derived FP32 GB | Combined GB |
|---|---:|---:|---:|---:|
| 60 primary trajectories | 12.99 | 5.64 | 1.51 | 7.15 |
| 480 primary trajectories | 103.92 | 45.14 | 12.05 | 57.18 |
| 480 at four times as many field coefficients, linear storage illustration | Unknown | ~180.54 | ~48.19 | ~228.73 |

Decimal units. These are scenarios, not reservations. Assumptions exclude validation reruns, qualification anchors, alternate layouts, temporary copies, logs, checkpoints, decompression and failed attempts. Uniform refinement multiplies triangle count by four. Sparse direct runtime and peak memory can grow faster than the field count. Measure these on the child first. For forecasts use measured setup plus per-regime step counts times observed high-percentile step costs plus scoring and export. Budget alternate layouts separately, e.g. 20% coverage of 480 instances adds 96 solves if all three conditions are repeated for each selected outline.

### Storage decision

Keep at least 25 GB free locally. Allocate up to 15 GB to active shards, 10 GB to scratch and 50 GB to verified retained references and manifests. These limits prevent taking on a 57 GB active dataset plus duplicate downloads blindly. Keep the complete authoritative pilot. Treat FP32 data as disposable. Preserve all verification controls, rejected-case summaries, held-out references and the exact sources used to score them. Keep at least two verified copies of irreplaceable evidence before deleting any local copy.

The reported 400 GB cloud capacity is a potential future private archive budget only. This plan requires no upload there. If no durable second store is approved and tested, stop expansion before exceeding local capacity. Private Kaggle versions are useful transport and recovery, subject to platform retention and availability. A checksum alone cannot restore a deleted field. Verify a restore of one randomly chosen trajectory per shard before counting the copy.

## Real speed and break-even tests

The service must compete with the fastest CPU route that satisfies the **same** scientific contract. Time cold one-off and warm repeated requests separately. Include mesh import or generation, validation, graph creation, normalization, host/device transfer, synchronization, every predicted frame, physical correction, force evaluation, export, routing and fallback. Report both same-hardware and intended deployment comparisons. Separate remote queue and transfer delays from compute, then include them for the user-facing result. A GPU batch and a single laptop request answer different questions.

Use identical outputs, repeated matched requests and a per-geometry distribution. Report median and p95 latency, peak memory, accepted fraction, failure reasons, and cost per accepted result. Target ≥10× aggregate elapsed speedup over eligible CPU CFD, ≥90% in-envelope coverage and no silent invalid outputs. These targets are aspirational. Measure them on the full inquiry mix, not just easy successes.

If every request first spends fraction a of CFD cost and fraction f additionally needs a full CFD run, effective speedup is `1/(a+f)` for equal-cost cases. A 20× fast path with 10% fallback delivers only **6.67×**. At 20× the fallback ceiling for a 10× overall target is **5%**. A cheap pre-check may route failures sooner. For unequal jobs use the actual ratio of sums and count rejected requests separately. Include measured solver setup reuse and do not compare against an unnecessarily fine reference if a cheaper eligible solution exists.

For total campaign cost in consistent time or monetary units, break-even request count is `ceil((qualification + labeling + training + tuning) / (cost per eligible CFD request − average deployed request cost))` when the denominator is positive. If it is nonpositive, there is no economic speed advantage. Estimate training hours from measured complete updates/s and evaluation cost after the gate opens. No training duration can be inferred from the CFD times.
