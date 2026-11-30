# Level-32 N1 Memory Forensics and Resource Requirements

**Decision D — FURTHER MEASUREMENT REQUIRED.** Both level-32 N1
startup attempts were stopped by the experiment controller. Each worker
crossed a launch-time Linux RSS high-water cutoff while the host still
had more than the 512 MiB reserve available. No available cgroup
record showed an OOM or a finite hard limit, and neither worker
reported a native allocation failure. These stops establish lower
bounds on the integrated worker's demand. The complete startup peak and
the phase causing the level-32 threshold crossings remain unmeasured.

The most important finding from the new level-16 control is that
**building the output FE diagnostics and SuperLU projection added
464 MiB of measured RSS before any step ran**. The initial MUMPS KSP
setup added 100 MiB after the first current Jacobian and its retained
copy were ready. At level 32, the same output setup is a leading
candidate for the first breach. The original level-32 traces expose
only a request-wide timing marker and cannot rank the allocations
directly. A safe level-32 launch requires verified live headroom.
Installed RAM alone is insufficient evidence for either hardware
adequacy or a hardware shortage.

## 1. Historical failure reconstruction

Source revision `6384d18556bba968e5c6ad44c3217b77545225ae` and
source SHA-256
`bf115e2176fb7d2bfbdc73159dfe00b32dbc91880f9949d75d7625d66fd0c1cf`
match both receipts. The M4 protocol SHA-256 is
`78b85d00afaaf8bbb413d6fa8cf9bd89fbdca79c5655cd77b04205e040c3a440`.
Both used mesh SHA-256
`895b0f26dafe9f7971816859748d4ac75c6cd35d2c9b23fd5128f9460de07966`,
55,252 positively oriented triangles, 223,644 velocity DOFs,
28,285 pressure DOFs and 251,929 combined DOFs. The runtime was
Ryzen 5 5600H, affinity 0–11, one MPI rank with one thread per
numerical library, real float64, DOLFINx 0.10.0 and PETSc 3.25.6,
with the shared pre-warmed JIT cache. Historical worker files
record available memory. Current same-machine Linux MemTotal is
7,611,215,872 bytes (7.09 GiB usable), a contemporary observation.

| Item | Protocol B / M4-D1 | Protocol C / M4-D2 |
| --- | ---: | ---: |
| From-rest requested interval and step | 24 steps to 0.120 s at 5 ms | 24 steps to 0.060 s at 2.5 ms |
| Controller worker allocation | 180 s | 180 s |
| Effective available at admission, derived from cap plus reserve | 2,070,847,488 B (1,974.91 MiB) | 2,055,778,304 B (1,960.54 MiB) |
| First independent host sample after fork | 2,070,728,704 B | 2,056,478,720 B |
| Exact worker RSS cutoff | 1,533,976,576 B (1,462.91 MiB) | 1,518,907,392 B (1,448.54 MiB) |
| Process elapsed and charge | 16.037658 s | 16.652542 s |
| Final sampled current RSS | 1,548,664,832 B (1,476.92 MiB) | 1,465,946,112 B (1,398.04 MiB) |
| Highest sampled Linux VmHWM | 1,548,664,832 B (1,476.92 MiB) | 1,524,846,592 B (1,454.21 MiB) |
| Host available at cutoff, also sampled minimum | 702,935,040 B (670.37 MiB) | 648,704,000 B (618.65 MiB) |
| Last timing phase | Request-wide `measured` | Request-wide `measured` |
| Accepted step count | No accepted step records. Zero written frames. Exact internal count unavailable. | No accepted step records. Zero written native and projected frames. Exact internal count unavailable. |
| Exit and recorded classification | −9, controller `memory_cap` | −9, controller `memory_cap` |
| Unavailable | Precise subphase, post-crossing unconstrained peak, worker PSS | Same |

The original allocation SHA-256 values are
`0d6a1f65f181b05d866e1c600ae9fe6a00b1569692ca5928b428d6886a07de7c`
and `bcb987fa1174ac3964a049ead76f24298ecab91f82ea90e345db3ce655ec3afa`.
The median watchdog cadence was 102 ms. Both were first-arm N1
attempts, with Nstar left queued. Earlier refusals consumed zero
worker time. Both source and the observed cutoff reproduce the
classification. The replay checks each job and output checksum,
each original telemetry prefix, and the complete flushed telemetry
against the M4 evidence index. The controller originally hashed
these two logs before their final flush, as documented previously.
[Prior admission report](34_flow_m4_2_level32_admission.md) ·
[Evidence index](../../../flow-n1-m4/outputs/m4-evidence-index.json) ·
[Telemetry integrity report](37_flow_m4_m5_verification.md)

### What imposed the limit

At fork, the historical controller fixed the ceiling to the minimum
of Linux host MemAvailable and residual headroom from visible finite
memory cgroups, less 512 MiB. The 1,400 MiB startup floor was an
admission condition. The watchdog stopped if sampled Linux VmHWM
exceeded that fixed ceiling or effective live availability fell to
the reserve. Its historical `finally` block killed the live worker
and reaped it. In both cases the first rule fired. In C, current RSS
had already fallen below the cap by observation time while VmHWM
still registered the prior breach. The visible cgroup v2 ancestors
had `memory.max=max` and zero `max`, `oom`, `oom_kill` and
`oom_group_kill` counters throughout. The in-worker file-size limit
protects disk. The memory rule was external to PETSc.
[Historical controller](../../src/physgraph/experiments/flow_m4.py) ·
[Memory intake](../../src/physgraph/experiments/flow_m3_cold_study.py)

The current run captured `/proc/meminfo`, process status and
`smaps_rollup`, resource limits, swap, cgroup mounts and cgroup v2
current/peak/max/high/events for visible ancestors. No finite cgroup
hard or high limit was visible. The root cgroup does not expose those
particular files. The worker had unlimited RLIMIT_AS, RLIMIT_DATA
and RLIMIT_RSS and no child process in any of the 278 samples.
Current swap is about 8 GiB with roughly 5.23 GiB in use at the
level-16 admission point. The worker reported zero VmSwap at the
RSS high-water sample. Historical process smaps and limits are
unavailable. Kernel `dmesg` was permission-limited and the accessible
journal returned no matching messages. The classification comes
from the recorded supervisor decision and the threshold evidence.
There was no need to infer it from the signal alone.

## 2. Level-16 profiler validation

One fresh sequential worker used the original level-16 mesh
`0f794a76dd693b0d90b47057e584006534708a63af13e305af56e8e85d006f01`,
24 steps from rest at 5 ms, the standard M4 integrated profile
output every step and a final native restart checkpoint. Its 65 s,
1,024 MiB, 128 MiB disk envelope charged 15.102 s. Effective
available memory at launch was 1,607.89 MiB before reserve, with a
sampled minimum of 887.73 MiB during the run. The observer targeted
50 ms and measured 52.7 ms median. Internal phase timestamps and
Linux VmHWM complement external RSS sampling. The probes wrap
existing operations and expose timings for attribution. The
instrumented request elapsed 13.177 s under diagnostic timing.

| Level-16 milestone | RSS, MiB | Interpretation |
| --- | ---: | --- |
| Python entry / FEniCSx and PETSc import completed | 25.4 / 157.6 | Includes loaded package and numerical library pages |
| Native mesh and outer P2 space ready | 164.5 | Separate timed geometry construction |
| DOLFINx mesh ready | 169.9 | Topology and coordinate copy in same process |
| Final function space / final compiled form ready | 179.9 / 198.0 | Mixed and collapsed spaces, warmed JIT |
| Oseen matrix template / current Jacobian template ready | 197.4 / 225.2 | Both preallocate 1,972,857 entries |
| Diagnostic FE operators / output observer ready | 356.4 / 358.9 | Cached arrays and sparse output operators |
| First SuperLU projection factor ready | 689.5 | +330.55 MiB across `splu` alone |
| First nonlinear residual / preconditioner operator attached | 690.5 / 706.3 | Current Jacobian assembled between markers |
| First KSP setup / first KSP solve complete | 806.4 / 807.0 | MUMPS factorization adds about 100.1 MiB across setup |
| First accepted step | 807.1 | Output begins afterwards |
| Highest externally observed worker RSS / VmHWM | 807.26 / 807.26 | First observed near the step-2 Jacobian, with one accepted step |
| Steps 2–24 accepted, including scheduled output | 806.9 | No sustained growth over this window |
| Final serialization, highest phase RSS | 807.0 | Includes native restart and the pressure trace file |
| Shutdown marker | 277.8 | Solver and output context released |

The three factor refreshes were BE startup, the BDF2 switch and
the 0.08 s cadence. No sustained step-to-step RSS growth was
observed after the first accepted step. The two later KSP setups
did not increase the sampled phase RSS. An allocator can retain
resident pages after freeing objects. The largest single-phase RSS
rise was output projection setup and the total high water was
during early evolution with both factors resident. This window
provides no developed-wake or full-trajectory memory bound.
[Startup memory plot](../../outputs/memory-forensics/replay-verified/startup_memory.png)

The 24-step checkpoint matched retained M4-3 coefficient arrays and
checkpoint bytes exactly. Six shared projected frames at 0.02–0.12 s
matched the independently qualified reverse-order cold N1 outputs
bitwise. All 24 pressure timestamps were the actual solved times,
with pressure unavailable at rest. The worker performed 92 KSP
iterations and accepted 24 corrections. Maximum true linear residual
was 9.71e-15 and maximum internal weak divergence 6.60e-15 in
the window. Cold-worker peaks from retained manifests were
837.79 MiB N1 and 856.71 MiB Nstar in the original pair, and
850.16 and 856.07 MiB in the reverse order. The control is 31–43 MiB
below the completed N1 cold high waters. Its smaller integration
window, per-profile retained output selection and separate elapsed
scope limit the comparison. The older M3 instrumented 24-step
startup reported 852.71 MiB. That path recorded a larger initial
solver RSS and a similar projection-ready RSS. Current timings
exclude offline archive scoring and the phase logging has its own
cost. [M3 attribution](28_flow_n1_m3_memory_diagnostic.md) ·
[Original cold pair](30_flow_n1_m3_level16_cold_pair.md) ·
[Reverse order](32_flow_m4_1a_level16_replication.md)

## 3. Memory ownership and corrective priorities

| Component | Lifetime and memory evidence | Potential duplication and action |
| --- | --- | --- |
| Native mesh, topology, tags and function spaces | The outer mesh takes about +6.5 MiB RSS at level 16 and the included DOLFINx mesh marker adds +2.1 MiB. P2/P1 mappings, mixed spaces and boundary DOFs last for the solve. Level-32 raw input coordinates and triangle P1 connectivity are about 1.70 MiB with 8-byte entries, excluding the DOLFINx topology and the outer P2 maps. | Request geometry and the layout each construct a canonical Taylor–Hood representation. Native DOLFINx holds its own topology and DOF maps. Assess sharing the canonical representation only after a level-32 trace shows it matters. |
| FE forms, current Jacobian and Oseen template | Persistent preallocation. The level-16 sequential AIJ Jacobian has 1,972,857 allocated and used entries. With 8-byte scalar and 4-byte index payloads this is about 22.84 MiB per fully indexed CSR equivalent. PETSc MatGetInfo reports its own structural counts and reports zero in its memory field here. | The base constructor creates an Oseen matrix and forms for all arms. The instrumented N1 run performed 24 Newton solves and zero Oseen solves. Skipping this template in a separately verified N1-only construction can save preallocation and setup. A DOF-scaled extrapolation is roughly 85 MiB for one level-32 CSR-equivalent template, with exact allocation unmeasured. |
| Preconditioner matrix and factor | The current Jacobian is assembled each correction. A separate matrix copy supplies lagged Pmat. PC is `lu/mumps` with right GMRES(45), unpreconditioned residual and tolerances `rtol=1e-10`, `atol=1e-14`, max 150. The existing factor remains live between refreshes. MUMPS at level 16 reported INFOG(19) 139 decimal MB allocated in factorization and INFOG(22) 121 decimal MB effectively used. INFOG(29) was 11,148,703. | The lagged copy is part of the numerical policy. Reuse its storage only with factor lifecycle and parity verified. Field-split/Schur or alternate MUMPS ordering could change runtime and convergence and would be a separate numerical control. Native counters describe MUMPS internals and overlap total RSS. |
| KSP, nonlinear vectors, BDF2 and rollback | Time advances with current and predecessor velocities, solved pressure, trial, residual, correction and transactional state copies. One level-32 mixed FP64 vector is 1.922 MiB. Multiplying that by 46 gives an illustrative 88.4 MiB payload for an entirely materialized GMRES basis. Actual initialized basis/workspace is not separately measured. | Buffers have bounded lifetime. Lazy physical page residency and scratch overlap rule out adding every vector estimate to measured RSS. No autonomous trajectory of mixed states is retained. |
| Output FE operators and projection | The observer retains 45.64 MiB directly measured NumPy array payload and 23.24 MiB measured CSR arrays at level 16. Measured observer RSS rose 133.76 MiB during construction. The SuperLU input was 65,061 square with 1,187,382 entries, and SuperLU reported 33,588,191 factor entries. Its isolated RSS rise was 330.55 MiB. Both coexist with MUMPS. | The strongest candidate for a memory-only path is a separate output worker reusing the unchanged projection on raw spooled fields. M4-3 already demonstrates this structure at level 16. Validate identical ordering, raw and projected replay, pressure/force output, timing and disk writes before changing qualification. Also audit unused cached operators and eager local tensor materialization. |
| Scheduled outputs and checkpoint | A native level-32 pair is 2,015,432 B. M4 measures projected spools and, for C, a separate raw spool. One 24-step C run writes 46.13 MiB per spool plus a roughly 3.63 MiB uncompressed native checkpoint payload. The level-16 trace shows little RSS change at per-frame writes or checkpoint serialization. | Raw and projected streams duplicate pressure payload on disk. Only the selected B output fields and small scalar/trace histories are kept in RAM until final serialization. C keeps every trace but streams the full field pairs. A separate scorer consumes bounded native/reference frames and retains diagnostics. Independent trajectories stay out of autonomous evolution. |

The RSS changes above are observations across phase boundaries. The
raw array sizes and vendor counters describe overlapping parts of
that memory and are not summed to obtain physical memory. The
SuperLU factor entry count does not directly specify allocated
bytes. This profiler relies on PETSc structural and MUMPS native
counters. The installed petsc4py interface exposes neither the
tracked PETSc heap counters nor per-event memory columns directly.
A separately profiled PETSc run could enable memory event logging
if this further distinguishes native workspace. [PETSc 3.25 logging](https://petsc.org/release/manualpages/Log/PetscLogView/) ·
[MUMPS user guide](https://mumps-solver.org/doc/userguide_5.8.2.pdf)

Corrective order is (1) separate the existing projection from
evolution if level-32 profiling confirms factor coexistence is
material, with highest evidenced opportunity and moderate
I/O and accounting work, (2) omit confirmed unused N1-only
templates and unnecessary diagnostic workspaces after focused
parity, with a smaller expected saving and low formulation risk,
(3) evaluate alternative sparse solver strategies as a distinct
control if factor memory remains limiting, with higher convergence
and timing risk. More live headroom is the quickest way to measure
the unmodified path. No solver allocation or scientific policy
was changed during this investigation.
[Integrated request](../../src/physgraph/experiments/flow_m4_workload.py) ·
[Integrator](../../src/physgraph/fem/nonlinear_wake.py) ·
[KSP lifecycle](../../src/physgraph/fem/coupled_oseen.py) ·
[Output projection](../../src/physgraph/fem/velocity_projection.py) ·
[Disk spooling](../../src/physgraph/experiments/flow_cold_frames.py)

## 4. Resource sizing

The old cap was 1,462.91 MiB for B and 1,448.54 MiB for C. The
observed incomplete startup demands are at least 1,476.92 and
1,454.21 MiB, respectively. Neither is an unconstrained peak.
That difference above the earlier ceilings is only a demonstrated
shortfall at termination. Older controls on this level reached
1,142 MiB for the complete scalar split Oseen worker, about
1,530 MiB for the vector split Oseen worker, and 1,133 MiB for a
two-step Schur development worker. Those use different algorithms
or output paths. The two-step independently checked BDF2 pilot
has no retained matched N1 memory profile. It verifies the 2.5 ms
reference prefix only. [Level-32 pilot evidence](34_flow_m4_2_level32_admission.md) ·
[Historical acceleration controls](16_flow_acceleration.md)

For planning sensitivity, anchor at the measured level-16 import
RSS of 157.6 MiB. Scale the other core setup and first assembly
increment (about 84.4 MiB) by the mixed-DOF ratio 3.73 and the
observer increment (133.8 MiB) by the triangle ratio 3.77. Vary
the measured combined factor setup increments (430.6 MiB) by
3.0–5.5× with 4.25× as the middle scenario. Fill, pivoting,
allocator reuse and I/O coexistence are unmeasured at level 32.
This gives a sensitivity envelope of roughly 2.2–3.3 GiB
through initial integrated advance and a middle scenario of
about 2.7 GiB. It is an extrapolation of phase increments, with
no probabilistic coverage or proven upper bound.

| Workload | Measured peak and proven minimum | Planning projection and confidence | Live allowance / hardware use |
| --- | --- | --- | --- |
| A. Setup and first solve | Incomplete B 1,476.92 MiB, C 1,454.21 MiB high-water lower bounds for startup. Exact phase and natural peak unavailable. | Integrated first-advance scenarios 2.2–3.3 GiB, middle ~2.7 GiB. Low confidence in component scaling. | Historical live caps 1,462.91 / 1,448.54 MiB. Use the C diagnostic envelope below to locate the peak. |
| B. 24-step startup | Unavailable. Both profiles stopped with zero written frames. Same lower bounds apply. | About 2.2–3.3 GiB if startup settles as at level 16. Low confidence beyond first accepted step. A 15% sizing margin on the upper scenario puts provisional worker headroom near 3.8 GiB. | Proposed cap 3.0 GiB is a controlled diagnostic cutoff, with ≥3.5 GiB effective headroom at admission. A 4.3 GiB effective staging target would cover the speculative high scenario plus reserve. |
| C. Protocol B comparison | Unavailable at 5 ms, 1,232 steps to 6.16 s. Same B startup lower bound. | Startup model plus 91.8 MiB modeled finalization allowance for 441 emitted frames and 16 retained field pairs. Roughly 2.3–3.4 GiB before margin, around 3.9 GiB at high scenario plus 15%. Low confidence. | No cold ceiling or headroom was admitted. A planning target near 4.4 GiB effective, including reserve, omits a separately measured offline scorer and unknown wake behavior. Each evolution spool is ~0.83 GiB on disk. |
| D. Protocol C full DFG | Unavailable at 2.5 ms, 3,200 steps through 8 s. Same C startup lower bound. | Startup model plus 175 MiB modeled finalization allowance for all 3,200 trace times. Roughly 2.4–3.5 GiB before margin, around 4.0 GiB at high scenario plus 15%. Low confidence. Nstar and scoring are separate worker workloads. | No cold ceiling or headroom was admitted. For planning, roughly 4.5 GiB effective including reserve is an unverified scenario. Each of the two spools is ~6.01 GiB on disk per solver arm. |

B and C finalization additions come from the existing M4
forecast formula, not measured allocations, and are conservatively
added to startup even though the two phases occur at different
times. B has an unmeasured 5 ms independent archive dependency.
C lacks its full native, spatial and temporal references. A
reference scorer can allocate a diagnostic operator and one or
more reference chunks separately. Its full level-32 RSS still
needs its own budget and measurement.
[Existing forecast](../../src/physgraph/experiments/flow_m4_forecast.py) ·
[Full C offline scorer](../../src/physgraph/experiments/flow_m4_full.py)

At level-16 launch, the host had 1.57 GiB effective availability,
about 1.93 GiB short of the proposed admission floor. The closing
host snapshot showed 2,084,114,432 bytes (1.94 GiB) effective, still
about **1.56 GiB short** of the next experiment's 3.5 GiB floor. This gap can
change with operating load or a cgroup ceiling and is distinct from
additional installed memory. As a planning example, 4–6 GiB of
simultaneous OS and background demand plus 3.5 GiB admission
headroom and 0.5 GiB of volatility allowance requires about 8–10 GiB
usable. A **16 GiB host** is a practical diagnostic staging option
under that background-load assumption, with cgroup availability
checked at launch. The current machine may
admit the same probe if headroom recovers to the threshold without
changing system settings. There is no demonstrated need to buy RAM
or a claim that 16 GiB qualifies a full run.

## 5. Exact next allocation and replay

Request new allocation **M4-memory-level32-startup-v1** for one
fresh Protocol C N1 worker from rest, 24 steps at 2.5 ms,
180 aggregate measured worker seconds, 3 GiB RSS cap,
512 MiB disk, 512 MiB physical/cgroup reserve and zero retries.
The required live effective capacity is **3.5 GiB before worker
launch**. The cap remains fixed and high-water breaches and
reserve depletion are labeled separately. The run uses the
same one-rank, one-thread, float64 runtime and warm JIT policy as
the control. It writes raw and projected outputs at each solved time
and seals the native checkpoint. The worker receives no archive
history. The independently verified two-step native BDF2 reference
can be inspected offline for the two overlapping solved timestamps
and remains limited to those two timestamps. Its manifest SHA-256
is `ed004c92928eb29deac2c7ef99303fddcdded3b15331aa43982d42927045f6a5`.
The archive index and two data-segment hashes are in the audit
evidence inventory.

The result must identify initialization and first-step high water,
MUMPS and projection matrix sizes, and 24-step evolution and output
high water. Stop on failed mesh/protocol identity, cap or reserve
breach, timeout, or numerical rejection. Retain partial phase
markers, raw files and the final sampled record. A cap stop raises
the lower bound and identifies the last observed phase. A pass
supports this startup window. A compatible, independently
verified developed-wake predecessor history would be required for
a later bounded wake measurement. No such history is registered
for B or C. No level-32 worker launched in this investigation.

Run in the audit worktree. The authorization file must be obtained
after written approval and contain exactly `allocation_id` equal
to `M4-memory-level32-startup-v1`, `approved` equal to JSON
`true`, and `protocol_sha256` from the checksum below.
The next command is provided for later explicitly authorized use.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg GIT_OPTIONAL_LOCKS=0
py=../../.fenicsx-env/bin/python
(cd configs/experiments && sha256sum -c flow_m4_v1.sha256 flow_m4_memory_forensics_v1.sha256)
"$py" scripts/run_flow_m4_memory_forensics.py --profile level32 \
  --authorization outputs/memory-forensics/level32-authorization.json \
  --output outputs/memory-forensics/level32-startup
```

The instrumentation protocol SHA-256 is
`fb4d0e12a5d6def5b58c64baa5acc97b0d4a75ff830db24309f99d78c7a53d7a`.
The probe runs the sealed integrate entry point with phase wrappers
around existing calls and a KSP delegate. It retains exact stages,
per-step counts and runtime environment. The separate controller
sets no operating system memory limit and enforces its ceiling by
external observation. It uses the shared local CPU lock and retains
trace, limits, worker logs and receipt. The 50 ms observer enforces the limit in user space. Very short allocation peaks can evade an RSS
sample, although VmHWM and internal phase samples improve
coverage. Linux VmHWM can also vary with RSS counter accounting.
Trace points are reported as observations.

## 6. Verification and reproducibility

Branch `audit/level32-memory` derives from `2ed54f4`, with
`ce816b6` verified as its ancestor. The numerical production files
are unchanged. Instrumentation was measured at `4fc9cdb` and
the supervisor regression and pinned full-suite start revision was
`efd506c`. Read-only replay verifies historical failures and
reproduces the plot without any new worker.

```bash
"$py" scripts/run_flow_m4_memory_forensics.py --profile level16 \
  --output outputs/memory-forensics/level16-replay
"$py" scripts/replay_flow_m4_memory_forensics.py \
  --historical-root ../flow-n1-m4/outputs/m4-startup-final-check \
  --evidence ../flow-n1-m4/outputs/m4-evidence-index.json \
  --measurement outputs/memory-forensics/level16 \
  --split-ledger ../flow-m4-production/outputs/m4-production-wake/manifest.json \
  --cold-ledger ../flow-n1-m4/outputs/m4-b-live/manifest.json \
  --output outputs/memory-forensics/replay-again
"$py" -m pytest -q tests/test_flow_m4_memory_forensics.py tests/test_flow_m4.py \
  tests/test_flow_m3_level16_observer.py tests/test_flow_m3_memory_diagnostic.py \
  tests/test_flow_m3_cold_stream.py tests/test_flow_nonlinear_wake.py tests/test_flow_m4_opportunity.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/memory-forensics/convergence-replay
```

| Executed check | Exit | Actual result |
| --- | ---: | --- |
| Startup memory validation | 0 | 24 steps, 15.102 s charged, 807.26 MiB sampled high water |
| First offline replay | 1 | The original ledger checksummed file prefixes. Replay was corrected to verify both prefixes and final flush hashes against the sealed index. |
| Corrected offline replay | 0 | Both stops reproduced. Six output pairs and the checkpoint matched bitwise. |
| Focused CPU suite | 0 | 50 passed in 30.91 s |
| Full pinned suite | 0 | 771 passed, 10 skipped in 193.11 s |
| Scalar mesh convergence | 0 | Sine FEM relative L² 0.04221224 / 0.01075142 / 0.00270066 at n=8/16/32, with the expected H¹ rate |

The skips comprise nine explicitly enabled GPU cases and one
missing-FEniCSx-path case. The replay helper was added after the
full suite start and verified by the separate archived replay.

[Checksummed evidence inventory](../../outputs/memory-forensics/evidence.json) ·
[Closing hardware and cgroups](../../outputs/memory-forensics/closing-host.json) ·
[New telemetry, logs and receipts](../../outputs/memory-forensics/) ·
[Archived failure reconstruction](../../outputs/memory-forensics/replay-verified/historical.json) ·
[Level-16 parity](../../outputs/memory-forensics/replay-verified/parity.json)

No full trajectory, R1/R2 reference, learning or mesh-transfer
campaign ran. Scientific PIGNN training remains paused.
