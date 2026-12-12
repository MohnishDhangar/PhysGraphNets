# What survived replay

The tested import starts at [physgraph.teacher](../../src/physgraph/teacher) with a single [PreparedWakeStep](../../src/physgraph/fem/nonlinear_wake.py). Use [physgraph.foundation](../../src/physgraph/foundation) for the present experiment. Historical scripts, scoring thresholds and delivery modes retain their own scope.

## Resolving run identity

The stored case template in all three Full directories has a 20 ms default. F32 5 ms has that same template. Its layout list comes from ellipse-lift and omits the original F32 generator entry. The F32 recipe lives in ellipse-v2. Run identity comes from the mesh bytes and FE numbering. The parent seed is metadata, never used to infer them. The archived worker passed dt directly to Channel, leaving spec unchanged. A case file in isolation is insufficient evidence of evolution.

| Series | Actual integration step | Primary stride | Final step | Dense count | Probe support |
|---|---:|---:|---:|---:|---|
| F32 earlier | 5 ms | 8 | 1,600 | 501 | current and chronological previous |
| F32 temporal comparator | 2.5 ms | 16 | 3,200 | 1,001 | current and chronological previous |
| F32 and R32 each | 1.25 ms | 32 | 6,400 | 2,001 | earlier primary and every dense step |

Every new resolved.json contains the template defaults separately from contract.configuration. The job name must match a fixed mesh SHA-256. Physical, geometric, polygon, mixed map and integrator identities come from the reader and actual effective case. The configuration hash covers these, the executable base and source digests, numerical environment, seed, FP64, tolerances and output clocks. CPU inventory is attempt-specific so a compatible offline worker can continue a prefix. The exact branch revision of the production implementation is 41cbc1e. The earlier 2ed9664 source_base in the JSON pins the restored numerical core. Whole-source digests for the new worker are authoritative for continuation.

## Evidence levels

- **Reproduced** from pinned public handoff and closeout. The 12-row [DFG replay](dfg.csv) and [qualification table](../stage3-release/status.csv) match their release counterparts byte for byte. Original L32 N1 versus FEATFLOW at 1,511 times, 0.445–7.995 s, gives 0.0962%, 1.4180% and 2.9741% fixed-scale drag, lift and front-minus-rear pressure discrepancies. The L16 original versus R1 401-point wake lift discrepancy is 12.33747%. The 8° NACA mean lift drift 0.00407046 still fails 0.001. The latter uses a different stress, ramp and scaling.
- **Receipt evidence** includes the 1,076 paired NGSolve L16 steps with relative velocity and pressure errors below 10⁻⁹ and CPU 1.422 s versus T4 8.286 s for a reused wake component. Neither solver nor GPU was rerun for those experiments.
- **Recomputed** on older 20 ms states. E32−F32 full lift RMS is 0.2027443071. Corrected Q32 and V32 drag RMS against F32 are 0.0439721547 and 0.0438602641. The [20 ms results](historical_transfer.json) also show near-body velocity RMS of 0.16364 and 0.14464 m/s. Transfer remains outside the 0.020 allowance. Independent traction supports an evolved-field origin for the E32 difference. The historical weak-reaction study is supporting evidence only.
- **Recomputed** on the [earlier clock](earlier.json). 5 versus 2.5 ms gives 0.0055252787 m/s late wake RMS and 36.928109 ms worst primary lift offset. All 2,400 supplied probe entries at the two clocks, including the previous physical states, agree exactly.
- **Recomputed** on [Full](qualification_results.json). All 600 frames, 16,000 step rows, native indexes, chronological pairs, maps, seals, clocks and receipts checked. All 66 full-precision RMS records agree exactly. Worst absolute primary and dense offsets reproduce to below 10⁻⁹ ms. F32 2.5 minus 1.25 ms gives 0.00141538565 m/s late wake and 9.169974 / 8.961917 ms. R32 minus F32 gives 0.00428115026 m/s and 24.436402 / 23.720427 ms. The three late fixed-gain leads reproduce at 23.8433, 25.0662 and 22.8920 ms. Full near-body velocity RMS 0.0147829527 m/s has only 0.0002170473 m/s margin. Returned-state trace was zero throughout, maximum flux magnitude 2.78×10⁻¹⁶ m²/s and weak norm below 1.86×10⁻¹⁴ m/s.
- **Independently checked** in the [representation audit](FIELD_REPRESENTATION.md). The F32 prefix through step 64 additionally tests actual re-evolution against the sealed trajectory. No complete historical trajectory was rerun.
- **Proposed** eligibility is conditional on the named clock, polygon, masks and windows. True continuum errors, a supported geometry envelope, arbitrary delivery, application tolerances, inference cost and speedup remain unknown.
