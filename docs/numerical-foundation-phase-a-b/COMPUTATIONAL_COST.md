# Resource decision and measured cost

## Venue

The [preflight](environment.json) identified a Linux Ryzen 5 5600H with 6 physical cores and affinity to all 12 logical CPUs. There was no finite CPU or memory limit in the observed cgroup ancestors. Physical memory was 7.09 GiB with 3.06 GiB available, 8 GiB swap with 6.90 GiB free, and 37.85 GB available disk. Use the existing FEniCSx environment with Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, OpenBLAS 0.3.34 for BLAS and LAPACK, DOLFINx 0.10.0, real PETSc 3.25.6 and MUMPS. NGSolve was absent there. Separate environments were located for the Stage 1 NGSolve witness, Python reproduction, PIGNN, Kaggle downloads, and historical acceleration tests. No training or GPU backend was provisioned.

One CPU process, one MPI rank and one thread each for BLAS, MKL, BLIS, OpenMP and NumExpr. The local runner checks for at least 2,300,000 KiB available at H1 startup and 25.6 GB of disk. Monitoring stops the worker under sustained memory pressure or below 25 GB disk. The solver alone stayed below 1 GiB RSS in the pilots. Retain at least 3 GiB available before production where possible. Keep comparison and test workers separate. A faster single core with at least 8 GiB allocated and 4 GiB free is preferable for new jobs. Do not extrapolate concurrent sparse factorization capacity from a single process.

## Pilot decision

Each 64-step [pilot](pilot.csv) began from rest and supplied the first two checkpoints. Times in seconds. Generation excludes validation. Solve and setup are PETSc counters. The preconditioner setup includes MUMPS factorization and surrounding setup work, so its time is a proxy for factorization cost. Integrator time includes assembly, preconditioner setup and solve. Avoid adding nested counters twice.

| Per pilot | F32-H1 | R32-H1 |
|---|---:|---:|
| Split and write mesh | 0.104 | 0.104 |
| Construct domain | 3.229 | 3.232 |
| Initialize solver | 1.182 | 1.013 |
| Assembly | 7.403 | 7.481 |
| 17 preconditioner setups | 17.705 | 17.318 |
| Linear solves | 8.662 | 8.542 |
| Integrator | 35.410 | 35.012 |
| Diagnostics | 0.0032 | 0.0038 |
| Checkpoints incl verification | 0.237 | 0.201 |
| Measured wall with domain | 40.453 | 39.601 |
| Median / p95 step | 0.309 / 1.275 | 0.308 / 1.255 |
| Maximum step | 1.319 | 1.335 |
| Accepted steps / block second | 1.795 | 1.817 |
| Process tree peak MiB | 806.9 | 816.5 |
| Bytes / accepted step | 53,314 | 53,376 |

The fastest startup block of 32 steps took 16.90 s and the slowest 18.47 s. Projecting 200 blocks gives a best case of 56.3 min, an expected 59.1 min at the four-block mean and a conservative 92.4 min at 1.5 times the slowest. Add setup, repeated verification, interruption and packaging overhead. These are planning scenarios, without confidence intervals. Expect about 0.36 GB of segment storage per job plus temporary transport. The measured pilot made sequential local execution practical, preserved durable storage and required no cloud upload. No Kaggle performance comparison has been made.

## Accounting

The [full table](resource_measurements.csv) includes pilot rows and complete rows that already contain the pilots. Every accepted step contributes its assembly, preconditioner, solve and integrator counters. A block includes accepted steps, diagnostic observation and atomic publication. Per-attempt wall counts domain setup, initialization, validation, stepping and final checks. It excludes gaps between invocations and Python process launch. CPU percent uses completed attempt receipts after domain setup. Process-tree RSS is sampled every 250 ms on monitored attempts. Kernel high-water RSS is also recorded. Samples can miss transients, and shared pages may be counted in multiple processes.

The archived 1.25 ms F32 and R32 receipts reported 779.37 and 775.80 s with 333.4 and 323.5 MiB peak RSS. The F32 2.5 ms receipt reports 416.59 s. Differences in journaling, runtime and machine load preclude a controlled hardware benchmark. Neither the parent receipts nor the present solves measure end-to-end surrogate acceleration.

## Production measurements

| Counter | F32-H1 | R32-H1 |
|---|---:|---:|
| All 200 sealed blocks (s) | 3,365.06 | 3,522.98 |
| Recorded wall incl setup and validation (s) | Incomplete | 3,574.06 |
| Median / p95 / maximum integrator step (s) | 0.286 / 1.268 / 3.872 | 0.299 / 1.324 / 4.526 |
| Accepted steps per block second | 1.902 | 1.817 |
| Recorded CPU use of one core | 97.6% | 98.3% |
| Assembly / setup / linear solves (s) | 749.59 / 1,602.81 / 781.55 | 773.29 / 1,672.70 / 848.71 |
| Preconditioner refreshes | 1,601 | 1,601 |
| Diagnostic / checkpoint time (s) | 2.25 / 57.36 | 2.51 / 44.91 |
| Sum of recorded history reloads (s) | 0.091 | 0.100 |
| Worker / sampled process tree peak (MiB) | 809 / 811 | 830 / 831 |
| Average block output per accepted step (bytes) | 56,360 | 56,377 |

F32-H1 has eight attempts and seven terminal receipts. The complete block times include all 6,400 accepted steps. The wall time for the attempt interrupted at step 1,344, including any lost computation, is unknown. Its block maximum RSS is available but the sampled process-tree time series is incomplete. R32-H1 has eight terminal receipts. Reloading the arrays is cheap relative to validating a long prefix and reinitializing the domain and solver. Reuse an active process until a planned version stop. An occasional checkpointer stall of nearly 24 s justifies a generous deadline margin.

The local comparison took 165.56 s wall with a recorded peak 1,139,740 KiB (1.087 GiB) during scoring. The largest two-file FP64 scratch allocation was 399,782,400 bytes. The console time includes full input and trajectory revalidation. Per-job block costs are about 4.3 to 4.6 times the historic parent solve times. No complete production cost per universally eligible trajectory can be measured because no trajectory met all spatial criteria.

![Measured step and worker costs](figures/cost.png)

## Storage

The [byte ledger](storage.json) uses decimal MB below. The parent directory includes mixed fields, history and metadata. The H1 directory includes sealed blocks and attempt records, with mesh and graph stored outside once. Each segment uses its current field directly for restart. The previous physical velocity occupies its own file. Dense scalar diagnostics and solver audit records remain separate. The four private version ZIPs contain disjoint blocks, a short version manifest and checksums. The authoritative graph can be regenerated from the mesh. The comparison cache is temporary. Static graph topology and figure rasters do not enter field files.

| Mesh | Raw FP64 primary | FP32 payload | Compressed states incl history | Native directory | Compressed graph |
|---|---:|---:|---:|---:|---:|
| F32 | 50.194 | 25.097 | 89.451 | 94.034 | 0.628 |
| R32 | 50.208 | 25.104 | 89.484 | 94.069 | 0.628 |
| F32-H1 | 199.862 | 99.931 | 356.667 | 360.774 | 2.297 |
| R32-H1 | 199.920 | 99.960 | 356.778 | 360.884 | 2.298 |

The [standalone audit](field_export_audit.json) later measured these FP32 payload sizes plus a 128-byte NumPy header per time series. All derived states failed the weak limit. The storage scenario below excludes duplicate derived products. H1 field-only NPZ totals are 188.626 and 188.684 MB. Previous velocities take 168.041 and 168.094 MB. Complete blocks occupy 1.706–1.824 MB. Transport totals 357.944 and 358.060 MB per trajectory. Recompressing an NPZ archive saves little. The Full archive is 281.748 MB and expands to 298.237 MB. Both H1 jobs expand to an additional 721.873 MB including inventories. Allow room for scratch, graphs, duplicates while packaging, environment deployment and retained evidence. Check free space before a large campaign.

Use 0.364645 GB per layout for a conservative *within-study* scenario with checkpoint history, graph and mesh at the larger observed size. The following allowances are assumptions. No campaign has been generated. Different geometries and timesteps may require different sizes.

| Trajectories | Primary (GB) | 20% extra layouts | 10% temporal | 10% failed jobs | Four reference controls | Total GB |
|---|---:|---:|---:|---:|---:|---:|
| 60 | 21.88 | 4.38 | 2.19 | 2.19 | 1.46 | 32.09 |
| 480 | 175.03 | 35.01 | 17.50 | 17.50 | 1.46 | 246.50 |

A second durable copy, representation exports, visualizations and different resolutions are additional. A 400 GB store would not fit two complete 480-job scenarios. The observed local free space cannot support even the 60-job scenario while retaining the 25 GB reserve.
