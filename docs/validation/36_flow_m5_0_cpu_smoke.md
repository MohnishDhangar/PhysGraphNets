# M5-0. Current-correction interface and CPU weight smoke

**D0 engineering passed. D1 and D2 scientific training remain on hold.**
Track A is learned numerical acceleration. PETSc and the existing
nonlinear acceptance rules decide which correction enters the state.

## No-training interface

Each guess belongs to the assembled mixed system. The interface checks
the mesh, timestep, native ordering, natural pressure convention, finite
float64 coefficients, homogeneous essential correction trace, and current
true initial residual. PETSc's configured nonzero-guess behavior was
tested against an independent correction. The zero-guess trajectory
matched the default path exactly. A rejected or failed learned attempt
can trigger one deterministic retry from the accepted history. The
rollback tests check both a successful retry and a failed retry with
the accepted solution and history preserved.

The level-3 CPU probe rejected four out of four untrained proposals.
The maximum difference from the deterministic trajectory was
`7.78e-15` in native coefficients. The untrained latency and Track B
startup comparison are in [M4-3](35_flow_m4_3_learning_opportunity.md).

## Separately authorized weight smoke

The CPU worker used a level-2 mesh at 5 ms. It captured two solved
current mixed systems from each of two distinct physical cases
with inlet peaks of 1.42 and 1.55 m/s. The physical-case split was
frozen before normalization. Only the training case supplied the
normalization scales. The published DFG physical case was held
outside this fit and validation capture. Each sparse target passed
the current-system residual and homogeneous trace checks.

Two epochs produced four finite, nonzero gradient norms from 0.668
to 5.247. The checkpoint preserved the model, optimizer, normalization
and split hash. Reloading it reproduced the held-out predictions
coefficient for coefficient. The two held-out engineering correction
RMSEs were 0.758 and 0.0715 in the reported combined coefficient
metric.

The worker exited 0 at revision
`eef588255b31322ddd8057453c24e83d67d3b603` using Python 3.12.13
and CPU float64. The measured request was **2.484 s**, and the process
charged **4.524 s** of its separate 60 s allocation. Sampled peak RSS
was 436 MiB, and the output remained under 1 MiB. The 512 MiB physical
reserve was enforced. No retry ran.

[D0 ledger](../../outputs/m5-d0/manifest.json) ·
[Training and checkpoint verification](../../outputs/m5-d0/smoke/training_smoke.json) ·
[Sparse checksummed index](../../outputs/m5-d0/smoke/dataset_index.json) ·
[Physical split](../../outputs/m5-d0/smoke/split.json)

## Scientific decision

The scientific M5-1A dataset and pilot remain pending their own
allocation and the M4 opportunity gate. The D0 artifacts document
engineering behavior on four tiny systems. A scientific pilot also
requires held-out current systems and autonomous comparisons
against plain N1, the strongest deterministic initializer, and the
same hybrid path with learning disabled. Final promotion requires
locked complete-request physical and resource gates and at least
2× median speedup over the fastest qualified classical control.
Tail timing and M6 transfer remain unmeasured.
