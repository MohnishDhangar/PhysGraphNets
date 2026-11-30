# M4-3. Level-16 wake profiles and Track A decision

**Decision C — REDIRECT TO TRACK B.** The tested graph interface
preserved the accepted N1 states across all four windows. Its CPU
inference cost leaves less than 10% projected savings even with
perfect correction and selection. The tested architecture has no
credible path to a 2× complete-request speedup. Scientific PIGNN
training remains paused.

This report completes the wake timings missing from the
[original production opportunity report](39_flow_m4_3_production_opportunity.md).
The original reports, results and sealed evidence remain intact.
The continuation used revision
`d6d1f57bf8552e5da9f8665ac660c96f2792e026`, the original
`m4-3-level16-production-v1` allocation, and the same pinned
CPU runtime and split-output protocol. Each worker used the
qualified native 67,539-DOF mesh, the 5 ms time step and
the previously verified native history for its window. The
untrained model weight hash remained
`8a6cc69a30edd535cb7561c43137783d76bf782f476d852cff0935b350a92af2`.

## Matched 24-step CPU profiles

| Start | N1 request s | Extrapolated s | Graph with fallback s | Median forward ms | Median full proposal and check ms | Graph peak RSS MiB | Graph fallbacks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 s | 7.347 | 8.623 | 31.063 | 372.51 | 379.10 | 839.9 | 24 |
| 3.0 s | 6.392 | 6.253 | 30.362 | 373.33 | 382.08 | 843.7 | 24 |
| 4.0 s | 8.318 | 7.246 | 30.047 | 364.50 | 371.89 | 842.0 | 24 |
| 5.5 s | 12.063 | 11.502 | 29.639 | 360.57 | 368.91 | 854.2 | 24 |

The N1 times remove fixed-system diagnostic work. The graph
times include discarded attempts, deterministic fallback and
worker-side checkpoint and scheduled native output. The
offline scorer applies the retained projection and physical
gates. Graph model construction and static mesh setup took
1.61–2.02 s per fresh worker. Median dynamic feature extraction
took 3.90–5.63 ms, and median mixed-vector mapping took
0.46–0.49 ms. The CPU interface holds the same 29,944 velocity
nodes and 309,462 directed edges at every start.

The guard rejected 96 of 96 untrained proposals, and each
step advanced through the single allowed fallback. The three
new wake workers discarded 11.90–12.25 s of trial work per
window and spent 14.80–15.54 s on the fallback path per
window. The maximum terminal native coefficient discrepancy
against a matched N1 checkpoint was 7.78e-12 for any graph
arm, below the 1e-9 correction gate. All ten arms with
scheduled output passed the locked physical checks. The
3.0 s graph window had no scheduled frames and passed the
terminal checkpoint comparison. All graph workers recorded
zero reference opens during evolution. The prior full-size
injection, rollback and startup restart test evidence still
applies to the unchanged numerical path.

## Complete-request estimates

The historical N1 comparison is 374.104 s, with 211.529 s
in KSP and 162.576 s in all other work. The projection uses
the existing 312 / 400 / 250 / 270 phase weights, with the
historical factor refresh, scheduled output and serialization
costs retained. The four measured windows constrain it. The
campaign produced short diagnostic requests and an offline
projection.

| Scenario | Projected complete request s |
| --- | ---: |
| Strongest deterministic control, central estimate | 370.09 |
| Strongest deterministic control, conservative estimate | 377.22 |
| Dense graph, fastest full proposal per phase and zero KSP | 595.56 |
| Dense graph, median full proposal and ideal correction | 630.73 |
| Dense graph, conservative overhead and ideal correction | 819.22 |
| Dense graph, untrained rejection stress projection | 1,414.85 |

The central dense overhead estimate is 465.48 s. Its optimistic
and conservative estimates are 432.98 and 653.97 s, respectively.
The conservative estimate applies a 15% margin to the largest
observed per-step proposal overhead in each phase. The ideal
correction model retains 2.68 s of dispatch and residual KSP
work at the measured oracle ratios, except in the explicitly
zero-KSP estimate. The untrained rejection stress estimate
includes the measured increase in whole-step advancement,
including the discarded numerical work and fallback.

The strongest deterministic initializer remains extrapolation.
Its central projection saves 4.02 s (1.07%). The conservative
projection increases request time by 3.12 s. An optimistic
selective graph policy, charged at the single fastest measured
forward time of 341.59 ms everywhere, could save at most
16.82 s (4.50%) in the projection. That scenario grants perfect
step selection, elimination of the entire KSP cost on selected
steps, and free setup, feature extraction, validation and
fallback. Using each phase's own fastest forward time yields
16.39 s (4.38%). The 10% gate requires 37.41 s in complete-request
savings.

The zero-overhead arithmetic ceiling is 2.301×. The 2× target
requires removing 88.43% of historical KSP time before graph
overhead. Even perfect KSP removal allows only 19.87 ms total
overhead per physical step for a dense policy. Dense graph
inference alone exceeds that allowance in every phase. The
optimistic selective estimate reaches about 1.047× and uses
perfect correction on its selected steps. These limits apply
to the measured CPU implementation and phase projection.

## Admission, accounting and reproduction

The original ledger carried 158.596 s of measured worker
time. At order 18 the 3.0 s window was refused before launch
with 337.5 MiB available after reserve and a 968 MiB
requirement. Orders 19 and 20 admitted 4.0 and 5.5 s. A second
admission check admitted the still-unlaunched 3.0 s window at
order 21. The scientific worker order was sequential. The
available RSS ceilings after the 512 MiB reserve were 1,845.5,
1,293.1 and 2,201.9 MiB, respectively. The 50 s cap applied to
each worker and every admitted window ran once. No new worker
failed. The three new workers charged 95.207 s. The final
worker allocation charged 253.803 of 600 s, leaving 346.197 s.
Offline replay used 17.102 s and 657.5 MiB peak RSS. Workers
and replay together took 270.905 s.

Run from the campaign worktree with the pinned environment.
The first two controller commands below record the completed
admissions. The analysis command replays scoring of retained
artifacts without advancing the solver.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg GIT_OPTIONAL_LOCKS=0
py=../../.fenicsx-env/bin/python
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-wake --recheck-graph \
  --continue-from outputs/m4-production-split --evidence outputs/m4-production-report/evidence.json --wait-s 55
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-wake --recheck-graph --wait-s 55
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-wake --analyze
"$py" -m pytest -q tests/test_flow_m4_opportunity.py
```

The two controllers, offline replay and focused tests exited
0. The focused test result was **6 passed in 2.43 s**. This
continuation changed orchestration only. The original
production report retains the full-suite and scalar
mesh-convergence results. The audit verified 38 published
files and 132 checksums listed by the worker ledger.

| Retained artifact | SHA-256 |
| --- | --- |
| `outputs/m4-production-wake/manifest.json` | `5650b0cb75b9c11c70e5d2f0b02b51455adfc4529e675d2a964b7c7be8781018` |
| `outputs/m4-production-wake/analysis.json` | `1e1cc2363b0b0a452a370ff5c0515484b8c54d3b80bb6d589b525938979c4bb6` |
| `outputs/m4-production-wake-control/evidence.json` | `d317d725e41e5058712b8339b6cfaa5dc7eb6e1b79fd1c7b9b46c5b4aea21a90` |

## Next experiment

Scope a separately allocated, no-learning coarse-N1 control
that evolves its own startup and developed wake under the
qualified physical protocol. Lock the meshes, common-space
comparison, wake and force gates, resource envelope, and run
order before execution. Compare its autonomous states against
the sealed reference and measure complete CPU request latency
before fitting a closure. The
[full R1 reference request](40_flow_m4_1b_r1_full_reference_request.md)
remains separate and ready for authorization.
