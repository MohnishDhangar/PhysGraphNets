# M4-1B. Full R1 independent reference allocation request

This request is prepared for separate written authorization. It has no
launch claim. The measured R1 calibration covers 32 native steps through
0.160 s. It spent 74.346 s in local BDF2 evolution and native output,
47.350 s in independent FEniCSx verification, and 139.475 s across the
measured request. Sampled peak RSS was 534 MiB. The verified R1 startup
archive and its checksums are in the calibration evidence. Developed
wake cost and memory on R1 remain unmeasured.

## Proposed allocation

| Item | Proposed limit |
| --- | ---: |
| One complete 1,232-step reference with independent replay | 9,600 measured s |
| Initial planning estimate used for admission | 8,650 s |
| Output allocation | 2 GiB |
| Additional free disk reserve | 2 GiB |
| Minimum worker headroom after physical-memory reserve | 1,100 MiB |
| Physical-memory reserve | 512 MiB |
| Native segment size | 32 steps |
| Retries | 0 |

The planning estimate rounds up 1.25 times the original level-16
reference cost scaled to 1,232 steps (6,919 s). The 9,600 s cap also
allows margin beyond that estimate. The R1 startup extrapolations of
5,370 s and 5,767 s inform planning. Wake factorization, output, and
verification costs could differ. The controller requires at least
1,100 MiB of live worker headroom after the reserve and enforces the
live effective RSS ceiling throughout. The 534 MiB observed startup RSS
does not establish the full-run peak. The native disk estimate is
1,511,517,210 bytes with 15% margin.

## Launch and identity

Run from the clean recovered `feature/flow-n1-m4` worktree at
`ce816b6e5d32edd84d9876885e3f20448d97e3f0`. Pin the M4 protocol to
`78b85d00afaaf8bbb413d6fa8cf9bd89fbdca79c5655cd77b04205e040c3a440`.
Use R1 seed 41041 and mesh SHA-256
`e7d6ff6ec89725a0aad94e1d2304b4f969ffc248e34cebfe81fc03ae3408a0ff`.
Verify the 59,888 velocity and 7,651 pressure DOFs, 5 ms timestep,
native ordering and facets, physical rest, and the natural-outlet
pressure convention. The new BDF2 archive gets its own content hash.

After approval, write an allocation file with schema 1, ID
`m4-c-r1-full-reference-v1`, target `M4-C-R1`, scope `full`, the
protocol SHA above, the written authorization, and these values.

| Allocation field | Value |
| --- | ---: |
| `cap_s` | 9600 |
| `cost_estimate_s` | 8650 |
| `disk_budget_bytes` | 2147483648 |
| `disk_reserve_bytes` | 2147483648 |
| `minimum_worker_rss_bytes` | 1153433600 |
| `chunk_steps` | 32 |
| `retry_limit` | 0 |

The required `cost_estimate_basis` records the 6,919 s historical
scaled reference with 25% planning margin and unknown R1 wake costs.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg GIT_OPTIONAL_LOCKS=0
../../.fenicsx-env/bin/python scripts/run_flow_m4.py reference M4-C-R1 \
  --allocation outputs/m4-r1-full-authorization.json \
  --output outputs/m4-r1-full-reference
```

Expect 39 committed segments, each with a native pressure/velocity and
reaction history and a terminal restart checkpoint. The output includes
the mesh, archive index, internal and external manifests, per-step
residuals and loads, worker command and timing, memory samples, and
checksums. On interruption, retain the committed prefix and all failure
logs and charge the attempt. A later continuation needs an explicit
allocation and validated restart identity.

After generation, run the M4 preflight with
`--reference outputs/m4-r1-full-reference/reference/native/trajectory`.
Require every one of the 1,232 steps and the initial projection to agree
with the independent FEniCSx solve. Verify native reaction and surface
forces, timestamps, layout, and archive checksums. Start the separate
R2 reference request after R1 passes these checks and provides measured
wake, peak RSS, and disk evidence for its cost forecast. R2 has its own
mesh, factory seed and written allocation.
