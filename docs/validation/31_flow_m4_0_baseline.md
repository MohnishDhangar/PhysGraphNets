# M4-0. Recovered N1 timing baseline

The isolated M4 branch starts at the sealed M3 tip
`4cd3f7904206628b677f1de456ffd40e6307ebe0`. The original level-16 pair
ran at `e074e7d763f3e4ab8d6a551ff7dcc5f4a355946e`. Its committed source
SHA-256 is `7130548ce6cafba93164029707394342134bb2fced2cbf01aceb4a5aeb609d08`.
Only the M3 result report changed between those revisions. The sealed level-8
advancement evidence comes from `fbbf1d46f1e4c4304a107aed283ac4b06fde5b94`.

| Workload | Velocity P2 DOFs | Pressure P1 DOFs | Reference SHA-256 |
| --- | ---: | ---: | --- |
| Level 8, 5 ms | 17,256 | 2,240 | `88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071` |
| Level 16, 5 ms | 59,888 | 7,651 | `18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2` |

The registry checks both native archives, the locked physical protocols,
level-8 advancements, source objects, all indexed continuation and
cold-pair artifacts, individual requests and checkpoints, recorded runtime,
and exact 5 ms pressure and velocity timestamps through step 1,232. The
native archive and force checks include signed triangle areas, trace,
natural-outlet reactions, and consistent force quadrature.

| Pair | Order | N1, s | Nstar, s | Ratio |
| --- | --- | ---: | ---: | ---: |
| Level 8, 1 | Nstar → N1 | 89.257 | 159.059 | 1.782 |
| Level 8, 2 | N1 → Nstar | 85.650 | 150.918 | 1.762 |
| Level 8, 3 | Nstar → N1 | 96.085 | 152.406 | 1.586 |
| Level 16, 1 | N1 → Nstar | 374.104 | 600.147 | 1.604 |

Both arms of every listed pair passed the locked physical gates. The level-8
ledger charged 733.377 s. The level-16 ledger charged 146.266 s for prior
attempts and 974.251 s for the original pair. The historical total is
1,120.517 s of 2,068 s. The unused 947.483 s is sealed with M3. M4 draws
zero seconds from it. Failed and completed prior attempts, timings, solver
work, memory, score summaries, and artifact checksums are in the machine
registry. The original requests used float64 coefficients on the pinned single-rank,
single-thread CPU stack. The measured Python version was 3.12.13.

The 41.43-minute scalar Oseen result is a development comparator. It
completed a separate level-32 full trajectory in 2,486.032 s. A replacement
needs the complete workload and its applicable physical and
independent-reference gates.

The recovered native level-32 archives contain two solved BDF2 steps on a
2.5 ms grid. They provide startup evidence through 0.005 s. The 5 ms
resolution-transfer and complete 2.5 ms native references remain pending.
The registry records the verified prefix archive indexes.

From the isolated M4 worktree, rebuild the machine registry without
evolution or training.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
../../.fenicsx-env/bin/python scripts/run_flow_m4.py registry \
  --output outputs/m4-baseline/registry.json
```

The archived launch commands and environment details remain in
[the sealed level-8 report](26_flow_n1_m3_timing_and_transfer.md)
and [the original level-16 report](30_flow_n1_m3_level16_cold_pair.md).

## M4 stage controls

The M4 workload and full-interval gates are frozen by
[the versioned protocol](../../configs/experiments/flow_m4_v1.json). The
controller records preflight, contiguous profiles, live resource admission,
fresh processes from rest, and offline score artifacts. The phase monitor
accounts for setup, output, serialization, and conservative advance.
Campaigns have hard caps, an append-only claim for each allocation and
stage, retained failures, and a 512 MiB physical-memory reserve. Cold jobs
contain the verified mesh identity and the locked workload. Offline
workers check the reference and full native data. Each reference campaign
and the D0 training smoke have separate written allocations and claim IDs.
