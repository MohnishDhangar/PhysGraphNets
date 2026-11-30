# Level-32 N1 Startup Memory Qualification and Projection Bottleneck Analysis

The single authorized Protocol C N1 worker started with **4.351 GiB
effective availability**. It completed the output projection setup
and assembled the first current Jacobian. The controller stopped it
during the first PETSc KSP setup at **3,096.06 MiB sampled RSS and
Linux high water**, 24.06 MiB above the 3 GiB cap. It accepted **zero
timesteps**. Available host memory was 2.488 GiB at the stop and
visible cgroup OOM counters remained at zero.

SuperLU was the largest measured source of memory growth. Its output
projection factor raised resident memory by **2,065.02 MiB** across
the factor call and remained live as PETSc began setting up MUMPS.
This run establishes where the overlap crosses the cap. Completion of
the first linear solve and the peak over 24 accepted steps remain
unmeasured. A future integrated startup probe needs a new allocation.

## 1. Recovered evidence and source

The prior evidence index and both original telemetry prefixes and
full-file seals verified. The two old startup stops recorded
1,476.92 MiB (5 ms B) and 1,454.21 MiB (2.5 ms C) high water.
Both were controller stops above their launch-time RSS cutoffs.
The host remained above the 512 MiB reserve at each stop. The new
run resolves the phase that crossed the cap in this attempt.
The precise subphase of each old stop remains unknown.

The original instrumented level-16 run reached 807.26 MiB through
24 accepted steps. It attributed a 133.76 MiB RSS rise to output
diagnostics and a further 330.55 MiB to SuperLU, with 100.09 MiB
across the initial PETSc/MUMPS setup. Its native checkpoint and
six shared projected frames were bitwise identical to verified N1
outputs. That run remains the numerical control for the profiling
approach. [Completed memory audit](42_flow_m4_level32_memory_forensics.md) ·
[Historical level-32 admission](34_flow_m4_2_level32_admission.md) ·
[Retained verification](../../outputs/level32-startup-control/retained_verification.json)

The isolated local branch is `audit/level32-startup-probe`, based
on `20c20bd` with the verified M4 implementation in its ancestry.
The worker ran at `c3bf7b21c3b7a947e5632d5d39c38a97fe88f8d2`.
Its source SHA-256 was
`5a254335beb6e33167c594ffc48418b3c3cb58e5bcb09370e9b28cc4f710ea0e`.
The additional instrumentation reads sparse array metadata around the
existing calls and records the existing result and phase. It passes
the exact input CSC to the original `splu`. A focused test verified
identical matrix bytes and a bitwise-identical factor solve result.
Neither the numerical source nor the sealed allocation changed.
[Instrumentation](../../src/physgraph/experiments/flow_m4_memory_forensics.py) ·
[Projection parity regression](../../tests/test_flow_m4_memory_forensics.py)

## 2. Admission and worker record

| Measurement | Observed value |
| --- | ---: |
| Installed RAM, user report | 8 GB |
| Linux MemTotal | 7,611,215,872 B (7.09 GiB) |
| Prior audit closing MemAvailable | 2,084,114,432 B (1.94 GiB) |
| Fresh check before controller launch | 4,676,784,128 B (4.36 GiB) |
| Controller admission MemAvailable and effective capacity | 4,671,893,504 B (4.351 GiB) |
| Required availability, worker cap plus reserve | 3,758,096,384 B (3.5 GiB) |
| Admission surplus | 913,797,120 B (871.46 MiB) |
| Worker ceiling | 3,221,225,472 B (3.0 GiB) |
| Physical/cgroup reserve | 536,870,912 B (512 MiB) |
| Swap in use at admission / stop | 1.137 / 1.145 GiB |
| Lowest host availability, at cap stop | 2,671,616,000 B (2.488 GiB) |
| Maximum accepted timesteps / wall cap / disk cap | 24 / 180 s / 512 MiB |
| Allocation / workers charged | `M4-memory-level32-startup-v1` / one |
| Controller / child exit | 1 / −9 (SIGKILL) |
| Stop classification / measured process charge | `worker_rss_cap` / 38.254 s |

Application closures were outside the observer. The two pre-probe
snapshots show more available memory than the prior closing snapshot.
The controller admitted under the shared CPU lock and recorded its
one-shot claim. There was no competing science worker. No child
processes were recorded during the probe.

The visible cgroup v2 ancestors had `memory.max=max` and
`memory.high=max`. The process scope's `memory.current` changed
from 956,801,024 B at admission to 4,037,419,008 B at the last
sample. These cgroup totals include other scope processes. All
visible OOM, OOM-kill and limit-hit counters remained zero. The
root's corresponding files are unavailable. Worker `VmSwap` was
zero at the stop. The terminal sample had both `VmRSS` and
`VmHWM` at 3,246,452,736 B. The supervisor enforces the cap by
sampling, so the first captured crossing can overshoot it. The
host-reserve rule did not fire.

The worker used a Ryzen 5 5600H, affinity 0–11, real float64,
Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, DOLFINx 0.10.0,
PETSc 3.25.6 with 32-bit indices, one MPI rank and one thread each
for OpenBLAS, OpenMP and MKL. The JIT cache was the existing
pre-warmed `/tmp/physgraph-split-fenicsx-cache`.
[Preflight snapshot](../../outputs/level32-startup-control/preflight_snapshot.json) ·
[Admission samples](../../outputs/level32-startup/admission.jsonl) ·
[Worker environment](../../outputs/level32-startup/environment.json) ·
[Receipt and ledger](../../outputs/level32-startup/receipt.json)

### Frozen workload

M4-D2 Protocol C, 24 steps from prescribed rest at 2.5 ms through
0.060 s, on the original level-32 mesh, with 55,252 triangles,
223,644 velocity DOFs and 28,285 pressure DOFs. The mixed system
uses Taylor–Hood P2/P1, backward-Euler startup and BDF2 history,
the existing N1 Newton correction, natural outlet traction,
the existing pressure datum and current-time prescribed trace.
The right-preconditioned GMRES(45) uses the existing `lu/mumps`
Pmat copy and original convergence tolerances. Native and projected
pairs are due at every solved time, with a terminal checkpoint.
No archived state was provided to the worker. The retained
independent two-step BDF2 prefix verified against the historical
file hashes. No accepted output was available to compare with it.

| Input | SHA-256 |
| --- | --- |
| Native mesh | `895b0f26dafe9f7971816859748d4ac75c6cd35d2c9b23fd5128f9460de07966` |
| M4 scientific protocol | `78b85d00afaaf8bbb413d6fa8cf9bd89fbdca79c5655cd77b04205e040c3a440` |
| Memory probe protocol | `fb4d0e12a5d6def5b58c64baa5acc97b0d4a75ff830db24309f99d78c7a53d7a` |
| Independent prefix manifest | `ed004c92928eb29deac2c7ef99303fddcdded3b15331aa43982d42927045f6a5` |

[Exact worker job](../../outputs/level32-startup/job.json) ·
[Sealed memory protocol](../../configs/experiments/flow_m4_memory_forensics_v1.json)

## 3. Phase-by-phase measurement

| Milestone | Current RSS, MiB | Evidence |
| --- | ---: | --- |
| Runtime imports complete / native mesh and outer space ready | 157.6 / 206.8 | Internal phase markers |
| DOLFINx mesh ready / solver constructed | 213.5 / 297.6 | Solver includes mixed and auxiliary FE spaces, forms, matrices and vectors |
| FE diagnostic operators ready / output observer ready | 769.5 / 784.7 | Output observer raises RSS by 487.18 MiB after solver construction |
| Full projection saddle built | 784.7 | 54.35 MiB of underlying CSR arrays calculated from actual arrays |
| CSC restriction ready, immediately before SuperLU | 784.7 | 53.08 MiB of underlying CSC arrays calculated from actual arrays |
| Immediately after SuperLU / after projection constructor returned | 2,849.8 / 2,849.8 | +2,065.02 MiB across the factor call |
| Peak external RSS during output initialization | 2,889.34 | About 39.57 MiB above the projection-ready RSS |
| First nonlinear residual assembled | 2,849.8 | No accepted step |
| First observed Jacobian assembly marker / assembly wrapper returned | 2,906.4 / 2,934.8 | Current matrix and retained preconditioner operator recorded afterwards |
| Immediately before PETSc KSP setup | 2,934.88 | Current Jacobian and Pmat copy attached |
| Peak in first-step setup and overall | 3,096.06 | Last sample inside first KSP setup, +161.18 MiB from its entry |
| First KSP solve, first accepted step, 24th step, field output and checkpoint | Unreached | Zero recorded accepted steps and zero bytes in both spools |

The 713 external samples had a 52.41 ms median spacing with a
50 ms target. Peak RSS first appeared at elapsed time 38.025 s.
The integral solver reached its first attempt. Completed-step
integration, refresh-period growth, post-output memory and checkpoint
serialization remain unobserved. The last `ksp_setup` entry has
no matching exit. It is the PETSc KSP/PC setup interval, which
includes MUMPS and can include native workspace allocation. No
post-setup MUMPS counters exist for this attempt. The numerical
solver produced neither a convergence failure nor a solved result.
[RSS, accepted-step, setup and host-memory plots](../../outputs/level32-startup-analysis-verified/level32_memory.png) ·
[Phase trace](../../outputs/level32-startup/phases.jsonl) ·
[External samples](../../outputs/level32-startup/memory.jsonl) ·
[Worker log](../../outputs/level32-startup/worker.log)

### Matrix ownership and confidence

| Component | Measured memory or payload | Lifetime and interpretation |
| --- | --- | --- |
| Output diagnostics | +487.18 MiB boundary RSS. Retained array payload 172.20 MiB dense and 87.35 MiB sparse. | Operator and diagnostic data live with the output observer. The RSS delta also covers allocator effects and temporaries. |
| Full projection saddle | 251,929 × 251,929, 4,664,892 entries, 54.35 MiB CSR payload. Flat boundary RSS. | Temporary full mass/divergence saddle. It remains local while the factor call runs. A flat RSS boundary can reflect reused pages. |
| Free-velocity and pressure projection system | 246,983 × 246,983, 4,556,170 entries, 53.08 MiB CSC payload. Flat sampled boundary RSS through slicing and conversion. | Temporary input to SuperLU. CSR and CSC values are float64 with int32 indices and pointers. No separate sub-50 ms slicing peak is established. |
| SuperLU | +2,065.02 MiB net RSS, 26.161 s, 194,080,735 reported factor entries. | Factor persists for per-frame solves. Setup peak and settled RSS are measured. Exact allocator bytes for the factor alone remain unavailable. |
| Current Jacobian and Pmat | Both 251,929 × 251,929 sequential AIJ, both 7,412,387 used entries. About 85.79 MiB of scalar/index/row-pointer payload per indexed CSR equivalent. | Persistent current and lagged copies. The payload calculation excludes native allocator overhead and workspace. |
| PETSc KSP setup with MUMPS | +161.18 MiB observed up to the stop. | Incomplete setup. This lower bound on the net increase has no per-library allocation split. |
| History and scheduled files | One full native pair is 2,015,432 B. Both spools are created and stream incremental writes during successful steps. | Bounded in-memory state history, a solver checkpoint and streamed projected/native fields. No field output or checkpoint from this worker is available to verify. |

The projection is the mass-orthogonal correction of the output-only
velocity with fixed essential trace. The saddle uses velocity mass
and discrete divergence blocks, with the pressure rows retained.
It is distinct from the current Newton Jacobian. The request
constructs one SuperLU factor before evolution. Per-frame projection
calls reuse that factor. Its result does not enter BDF2 history.
The native evolution path has no independent reference path input.
The matrix payloads, factor entry count and phase RSS changes can
overlap. They cannot be summed as independently allocated resident
bytes. [Projection implementation](../../src/physgraph/fem/velocity_projection.py) ·
[FE operators](../../src/physgraph/fem/flow_operators.py) ·
[Measured request](../../src/physgraph/experiments/flow_m4_workload.py)

The reduced projection input grows **3.84×** in nonzeros from
level 16 to level 32. Reported SuperLU factor entries grow **5.78×**
and the factor/input ratio rises from 28.29 to 42.60. The net RSS
rise across SuperLU grows **6.25×**. Actual direct-factor fill and
workspace dominate startup more strongly than DOF or sparse input
scaling alone predicts. The mixed Jacobian's structural count grows
3.76×. These observations establish the output factor's dominance
through the stop. They leave the completed MUMPS peak unresolved.

## 4. Sizing and corrective priorities

The demonstrated lower bound for integrated startup is **3.0235 GiB
worker RSS** at the first KSP setup. For a provisional sizing
calculation, add 3.76–5.78 times the completed level-16 initial
PETSc/MUMPS RSS increase of 100.09 MiB to the measured 2,934.88 MiB
pre-KSP level-32 RSS. The endpoints use actual Jacobian growth and
projection-factor growth as sensitivity assumptions. Projection fill
does not measure MUMPS fill. The result is a **3.23–3.43 GiB**
first-step planning scenario. A 15% margin on its upper value
gives 3.95 GiB, supporting a **4 GiB proposed diagnostic ceiling**
and **4.5 GiB minimum effective launch headroom**. Confidence in
this planning value is low. The demonstrated threshold and actual
cap rule carry high confidence.

| Workload | Measured evidence | Conditional sizing and confidence |
| --- | --- | --- |
| A. 24-step C startup | 3.0235 GiB at the cap stop. First solve and completed 24-step peak unavailable. | Proposed next diagnostic 4 GiB worker, 4.5 GiB effective including reserve, preferably 5 GiB available. This tests an envelope, with one worker and no automatic retries. |
| B. Protocol B comparison through 6.16 s | Old 5 ms first-arm stop at 1,476.92 MiB. No completed startup or comparator memory profile. | Assuming C's first-step envelope transfers, M4's 91.8 MiB finalization allowance yields roughly 4.05 GiB worker and 4.55 GiB effective at the upper scenario plus margin. Very low confidence until 5 ms and developed-wake comparisons. |
| C. Full Protocol C through 8 s | Same observed 3.0235 GiB lower bound for this N1 path. Full peak unavailable. | Adding the existing 175 MiB finalization allowance gives roughly 4.14 GiB worker and 4.64 GiB effective at the upper scenario plus margin. Very low confidence. Each native or projected spool is about 6.01 GiB on disk per arm. |

These are N1 planning scenarios. They assume comparable fill during
refreshes and bounded overhead beyond startup, both unverified.
The bounds are insufficient to qualify Nstar, a separate scorer,
wake evolution or a full trajectory. B emits 441 times and retains
16 native field pairs for finalization. C emits all 3,200 solved
times with disk-backed pair streams, per-time diagnostics and a
terminal checkpoint. An independently verified same-mesh,
same-timestep wake restart would be required for a short developed
wake memory study. None is registered. [Existing forecast](../../src/physgraph/experiments/flow_m4_forecast.py) ·
[Full interval scorer](../../src/physgraph/experiments/flow_m4_full.py)

The 8 GB machine admitted this probe. The ceiling, rather than
physical exhaustion, caused the stop. At the observed 4.351 GiB
admission snapshot, a future 4.5 GiB probe would have needed
another 0.149 GiB of effective capacity. The complete 24-step
requirement is still unknown.

Priorities for a separate, authorized change or measurement:

1. Measure the sealed integrated startup once under the proposed
   4 GiB worker cap if 4.5 GiB effective headroom is verified.
   Measure completed MUMPS setup, first solve, refreshes and output.
2. Evaluate separating numerical and projection worker lifetimes
   while preserving the same factor, field inputs, arithmetic, timestamps
   and output bytes. This targets the dominant coexistence cost.
   It changes execution staging and must account for all spool,
   memory and elapsed costs under matched parity and comparison.
3. Inspect eliminating the temporary full CSR before factorization
   while building the identical reduced CSC. The measured CSR
   payload is approximately 54 MiB. The benefit is limited by
   allocator retention and must be measured before claiming a saving.
   Audit unused diagnostic structures separately and keep force and
   continuity data intact.
4. Consider different factor ordering, iterative projection or
   PETSc preconditioners only as separately qualified variants.
   They can change floating-point results, convergence or the
   numerical method. Scientific training remains paused.

This allocation is consumed. The next smallest justified solver
measurement is one newly authorized integrated startup, followed
by a bounded wake profile only after compatible history and startup
completion are available.

## 5. Replay and verification

The recorder ran once with the command below. The durable claim
and retained ledger document the consumed authorization. Use the
analysis command for read-only replay. Its output requires a fresh
ignored directory.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg GIT_OPTIONAL_LOCKS=0
py=../../.fenicsx-env/bin/python
(cd configs/experiments && sha256sum -c flow_m4_v1.sha256 flow_m4_memory_forensics_v1.sha256)
"$py" scripts/run_flow_m4_memory_forensics.py --profile level32 \
  --authorization outputs/level32-startup-control/authorization.json \
  --output outputs/level32-startup
"$py" scripts/analyze_flow_m4_startup_memory.py --measurement outputs/level32-startup \
  --output outputs/level32-startup-analysis-replay
"$py" -m pytest -q tests/test_flow_m4_memory_forensics.py tests/test_flow_m4.py \
  tests/test_flow_m3_level16_observer.py tests/test_flow_m3_memory_diagnostic.py \
  tests/test_flow_m3_cold_stream.py tests/test_flow_nonlinear_wake.py \
  tests/test_flow_m4_opportunity.py tests/test_flow_checkpoint.py tests/test_flow_archive.py
```

| Check | Revision | Exit and observed result |
| --- | --- | --- |
| Original protocol checks and retained-evidence verification | `c3bf7b2` | 0, seals match |
| Projection telemetry and resource regressions | `c3bf7b2` | 0, 9 passed in 0.36 s |
| Expanded memory, archive, checkpoint and flow suite | `b1d7f4a` | 0, 135 passed in 44.08 s |
| Instrumented worker and supervisor | `c3bf7b2` | Worker −9 / supervisor 1, first KSP setup RSS-cap stop |
| Archived artifact replay and final plots | `05247fc` | 0, checksums match and stop reproduced |

The expanded regressions cover native timestep alignment and
checkpoint integrity. The stopped level-32 run has no physical
timestamps, history or checkpoint to score. Numerical source and
physical gates were unchanged. The prior full suite and scalar
convergence remain historical verification.

[Raw worker artifacts and logs](../../outputs/level32-startup/) ·
[Worker controller logs and test records](../../outputs/level32-startup-control/) ·
[Computed replay summary](../../outputs/level32-startup-analysis-verified/summary.json) ·
[Checksummed evidence inventory](../../outputs/level32-startup-control/evidence.json)

**FAIL — MEMORY CEILING EXCEEDED**
