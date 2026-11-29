# Independent audit of the direct flow graph and coarse Oseen closure

## Findings

1. **The direct graph introduces a systematic non-solenoidal velocity increment.**
   In the teacher checkpoint's startup rollout, the weak-divergence increment
   stayed near 0.051 per step. After the first step, its cosine with the
   accumulated divergence residual was at least 0.9992. The residual norm
   grew from zero to 0.411, with linear-fit R² of 0.999995. The reference
   increments are effectively divergence-free. Supplying exact previous
   fields still produced a residual of about 0.053 per step, so autoregressive
   feedback compounds an error already present in one-step predictions.
2. **The historical coarse wake is already far from the fine solution.**
   At 6 s, the independently computed level-4 BDF2 seed has 36.72% velocity
   error after prolongation, before the graph acts. Same-scheme native coarse
   Oseen history reduces this to 32.95%. Nodal restriction of exact fine
   history reduces it to 1.00%. The previous closure was fitted from restricted
   fine histories and deployed from a coarse history. That mismatch was real
   and large.
3. **Native nodal prolongation is accurate in field norm but does not commute
   with discrete divergence.** The archived coarse BDF2 state at 6 s has coarse
   weak divergence `3.15e-15`, versus 0.3891 after prolongation. The raw
   exact-state restriction/prolongation in the wake has 0.99% velocity and
   3.31% pressure FE error and exactly preserves the pressure difference.
   Its maximum fine divergence is 0.318 against the 0.02 gate. A cheap
   trace-preserving projection fixes that representation failure.
4. **Pressure field error and probe error can disagree.** The best
   mass-norm pressure fit in the lifted P1 span reduces the wake pressure FE
   error to 1.38%, while increasing signed pressure-difference RMS to
   26.49%. Constraining that one probe functional restores the signed
   difference with a 1.38% field error. The two probe locations permit
   accurate representation. Evolution and a field-only objective do not
   ensure accurate probes.

The exact archived FEM references and all locked limits were retained.
The independent comparator is the archived monolithic BE/BDF2 trajectory
in each native Taylor–Hood space, with pressure unavailable at startup
and zero Laplacian conormal outlet. Oseen uses strong zero outlet pressure.
A constant gauge shift preserves pressure gradients and pressure differences.
Selective outlet-node replacement can change a gradient and is a
cross-scheme diagnostic, even when a particular pressure difference is
unaffected.

## Source and independent replays

The local direct and coarse branches were verified at `10e100b` and
`7507ae3`. Their implementation commits were `b5abfc7` and `c5f24a9`.
Detached replays of both implementations independently completed with exit
0, at 36 and 24 raw attempts. Replayed FE field errors, all three observable
errors, physical maxima and pass/fail statuses matched the original rows
exactly. Wall times varied. The replay manifests and logs are in the root
`outputs/flow_failure_historical_replay.RFPKD1` directory. Their source
fingerprints match the originals. The original manifests, individual input
archive checksums, checkpoint checksums, config digests and source hashes
are pinned in the audit config. [Audit config](../../configs/experiments/flow_failure_audit_v1.json)

The main corrected audit ran at `62b800da699d73b5ee5c6b361522e5bab4384710`
with source fingerprint
`a441e0b1adb73a8771eeefeece61af6baa3e4b927a278db18e9750f503112dcf`
and config digest
`bf019cc16928ae96e90e046fe023655ae7af4137958faeb94e27edebbde73b35`.
It completed in 163.62 s with exit 0. The manifest is
`outputs/flow_failure_audit.nx3vgK/science/manifest.json`, SHA-256
`957003b1a812ef015ccc6372719f120e561a7d83f1ef7889fdcddbee212dbdad`.
An earlier audit without the new projection also completed at
`1facf18`, stored in `outputs/flow_failure_audit.K6VJPZ`. Hardware and
environment were a Ryzen 5 5600H, one requested BLAS/OpenMP thread, float64
CPU, one MPI rank, Python 3.12.13, DOLFINx 0.10.0 and PETSc 3.25.6.

## Direct graph causal tests

| Checkpoint and window | Teacher-forced velocity / pressure FE | Eight-step autonomous velocity / pressure FE |
| --- | ---: | ---: |
| Teacher, startup | 6.86% / 39.61% | 32.99% / 72.46% |
| Teacher, wake | 7.84% / 41.55% | 32.59% / 96.40% |
| Unrolled, startup | 18.80% / 46.47% | 91.55% / 58.53% |
| Unrolled, wake | 7.80% / 99.86% | 32.45% / 125.30% |
| Unrolled + divergence, startup | 17.96% / 47.12% | 87.55% / 58.98% |
| Unrolled + divergence, wake | 7.81% / 100.33% | 32.53% / 125.05% |

The masked pressure availability feature is already present. Raw zero
pressure is used only as a placeholder for its value channel when no
pressure exists. The availability channel still distinguishes the cases.
All archived fit and validation input frames were pressure-present. At
0.02 s the teacher's velocity error was 21.37% with the proper absent input
and 24.53% with a zero-pressure-present placebo. Pressure error changed
from 59.24% to 57.75%. A fixed-seed, two-epoch teacher fit reproduced the
historical model parameters bitwise. Replacing the last startup training
frame by the exact initially-at-rest velocity, with pressure absent and
the same update count, increased autonomous startup velocity error from
32.99% to 49.82%. This corrects a coverage gap in the diagnostic dataset.
It does not demonstrate an accuracy benefit. The ablation also removes
one late startup transition, so it cannot isolate the effect of a larger
training set.

The historical graph receives raw natural-traction pressure while its
convention indicator encodes zero-outlet output. Raw wake outlet values
span about −0.00199 to 0.00202 in kinematic pressure units. Pinning only
the outlet nodes or subtracting the outlet mean changed the tested
teacher's first wake pressure error by less than 0.006 percentage points.
The pressure-provenance defect is fixed at the graph-state adapter.
Historical cross-scheme experiments opt into their diagnostic input
explicitly. The tested boundary-pressure mismatch does not explain the
large overall errors.

Zero timestep left the tested admissible velocity exactly unchanged.
At 0.01, 0.02 and 0.04 s the graph output on free DOFs matched the
instrumented update `u + dt · (U/L) · u_scale · head` to within
`2.3e-16`. No missing or repeated timestep factor was found. The unrolled
startup velocity norm at the last frame was 0.0142 versus reference 0.0613
and zero-model/persistence 0.00227. It strongly underpredicts flow
amplitude. In the seeded wake its final velocity norm was 0.760 versus
reference 0.750, ruling out general collapse to zero. Its final increment
error was 99.2% of the reference increment. The exact-reference one-step
control produces zero per-frame FE prediction error. All controls enforce
the same essential trace.

The FE loss uses the same physical discrete residual as ScreenChecks
after undoing nondimensional factors. They agreed to roundoff on identical
predictions. The divergence-trained checkpoint's first startup parameter
gradient norms were 0.00151 velocity, 0.273 pressure and 0.00136 for
divergence after weighting by 0.1. In wake they were 0.000663, 0.290 and
0.00125. The continuity penalty has a measurable gradient and is about
0.5% of the pressure gradient norm at these probes. The trained arm
increased terminal divergence from 0.395 to 0.485 in startup and from
0.384 to 0.459 in wake. Neither an FE sign error nor a disconnected loss
explains this. The experiment does not establish what a larger dataset,
different loss scaling or a longer fit would do.

The independently profiled graph spends substantial time and allocation
traffic concatenating edge/node tensors, applying dense edge MLPs and
copying intermediates. The manifest has per-operator time and allocations
and one-, two- and four-thread paired prepared probes. These probes
exclude cold setup and do not establish an accepted speedup. No graph
capacity was added.

## Initialization, evolution, and transfer matrix

Wake measurements compare each fine reconstruction with the independently archived fine BDF2 field. Lift and signed Δp are absolute differences from the reference values. Full startup and wake rows, initial pressure availability and per-frame increment norms are retained in the manifest.

| History or representation | Time s | Fine u / p FE | Coarse / fine weak div | Fine flux | Δlift | Δ signed Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse BDF2 | 6.00 | 36.72% / 35.03% | 3.15e-15 / 0.389 | -9.1e-06 | 0.465 | -0.0263 |
| Coarse BDF2 | 6.02 | 36.92% / 34.36% | 3.14e-15 / 0.387 | -9.32e-06 | 0.409 | -0.0277 |
| Coarse BDF2 | 6.16 | 38.54% / 30.41% | 2.62e-15 / 0.397 | -8.7e-06 | -0.308 | 0.00309 |
| Contiguous native Oseen | 6.00 | 32.95% / 27.34% | 0.0576 / 0.782 | 0.000101 | 0.665 | 0.0408 |
| Contiguous native Oseen | 6.02 | 32.90% / 27.23% | 0.0593 / 0.755 | 0.000285 | 0.738 | 0.0376 |
| Contiguous native Oseen | 6.16 | 33.68% / 22.65% | 0.0529 / 0.724 | 0.00146 | 0.0846 | 0.0917 |
| Oseen seeded by coarse BDF2 | 6.00 | 36.72% / 35.03% | 3.15e-15 / 0.389 | -9.1e-06 | 0.465 | -0.0263 |
| Oseen seeded by coarse BDF2 | 6.02 | 36.92% / 34.39% | 0.00504 / 0.385 | -2.38e-05 | 0.412 | -0.0251 |
| Oseen seeded by coarse BDF2 | 6.16 | 38.66% / 30.51% | 0.0123 / 0.402 | -0.000105 | -0.311 | 0.00639 |
| Oseen seeded by exact fine restriction | 6.00 | 1.00% / 3.48% | 0.203 / 0.322 | 1.65e-06 | 0.0124 | 0 |
| Oseen seeded by exact fine restriction | 6.02 | 1.19% / 3.20% | 0.0797 / 0.437 | 0.000305 | -0.0238 | 0.055 |
| Oseen seeded by exact fine restriction | 6.16 | 3.82% / 3.38% | 0.0807 / 0.809 | 0.000108 | -0.00554 | 0.0198 |
| Fitted closure, exact fine seed | 6.00 | 1.00% / 3.48% | 0.203 / 0.322 | 1.65e-06 | 0.0124 | 0 |
| Fitted closure, exact fine seed | 6.02 | 1.33% / 3.19% | 0.0831 / 0.486 | -1.9e-05 | -0.0224 | 0.0416 |
| Fitted closure, exact fine seed | 6.16 | 4.40% / 4.36% | 0.0901 / 0.867 | -0.000135 | 0.0102 | 0.0238 |
| Exact nodal restriction each frame | 6.00 | 1.00% / 3.48% | 0.203 / 0.322 | 1.65e-06 | 0.0124 | 0 |
| Exact nodal restriction each frame | 6.02 | 0.99% / 3.51% | 0.201 / 0.318 | 1.37e-07 | 0.0111 | 0 |
| Exact nodal restriction each frame | 6.16 | 1.00% / 3.17% | 0.177 / 0.293 | -2.11e-05 | -0.0046 | 0 |

| Oracle representation | Window | Fine u / p FE | Lift RMS | Signed Δp RMS | Fine weak div | Pass |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| nodal | Startup | 3.11% / 0.01% | 0.02% | 0.00% | 0.0123 | Yes |
| l2_best_projected | Startup | 2.37% / 0.01% | 0.02% | 0.08% | 4.14e-16 | Yes |
| l2_best_exact_probe_projected | Startup | 2.37% / 0.01% | 0.02% | 0.00% | 4.14e-16 | Yes |
| nodal_zero_outlet_diagonal | Startup | 3.10% / 0.01% | 0.02% | 0.00% | 8.42e-16 | Yes |
| nodal | Wake | 0.99% / 3.31% | 1.30% | 0.00% | 0.318 | No |
| l2_best_projected | Wake | 0.69% / 1.38% | 0.76% | 26.49% | 5.66e-15 | No |
| l2_best_exact_probe_projected | Wake | 0.69% / 1.38% | 0.76% | 0.00% | 5.66e-15 | Yes |
| nodal_zero_outlet_diagonal | Wake | 0.91% / 3.32% | 1.43% | 0.00% | 5.65e-15 | Yes |

The oracle passes the existing window-aggregate limits after continuity
projection. At the first startup sample, the projected nodal oracle still
has 8.30% velocity error. The tested trace-constrained mass optimum with
probe and consistent velocity projection has 6.46% there. The audit
records these per-frame errors without adding a new qualification rule.

## Cold and prepared-worker costs

| Independent coarse BDF2 seed unless indicated | Startup cold s | Wake cold s | Startup prepared s | Wake prepared s | Passed both accuracy gates |
| --- | ---: | ---: | ---: | ---: | --- |
| Fine Oseen + consistent projection | 1.960 | 2.398 | — | — | Yes |
| Coarse, separate native dynamics and shared lift | 0.873 | 0.864 | 0.115 | 0.127 | No |
| Coarse + consistent projection | 1.234 | 1.216 | 0.182 | 0.185 | No |
| Coarse + diagonal-mass projection | 0.896 | 0.868 | 0.123 | 0.127 | No |

## Deployment-matched native-history fit

The replay at `9d31bd43befb7b52fdecf1e98e749505f7914e78` completed in 72.31 s. Source fingerprint `811186bf5ad9598ecf882a0a1f0951bbbeb52d1c7d3a054accb56a81d1570116`. Config SHA-256 `e41d95521f0bd61384b0dcbfc5618817724d550776a464cefafd48ffb8d5c532`. Manifest SHA-256 `26c09fc6fadaa8ff4144b74a90533653c06649640b396ee200898ef3ed87434c`.

| Arm | Startup s | Wake s | Startup Δp RMS | Wake u / p FE | Wake lift / Δp RMS | Qualified |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| fine_projected | 2.063 | 2.749 | 0.28% | 0.08% / 0.16% | 0.33% / 0.24% | Yes |
| native_projected | 0.954 | 0.965 | 5.79% | 33.17% / 24.93% | 120.75% / 68.03% | No |
| refit | 0.973 | 0.985 | 5.82% | 31.98% / 29.07% | 107.55% / 118.22% | No |
| pressure_sensor | 0.960 | 0.992 | 5.81% | 32.14% / 30.52% | 113.54% / 143.92% | No |

The refit arm used 24 objective evaluations in 5.42 s. Training loss changed from 1336.0062 to 1235.3997. Validation loss was 955.9431 versus 849.0142 for zero closure. Weights `[-0.08015020876033009, -0.035957370084634434, -0.24924236891839907]`.
The pressure_sensor arm used 24 objective evaluations in 5.17 s. Training loss changed from 1336.0062 to 1261.2122. Validation loss was 963.9429 versus 849.0142 for zero closure. Weights `[-0.08015020876033009, -0.035957370084634434, -0.022239966281902675]`.

Generating the native coarse wake from zero took 3.13 s. It is reported separately because the warm-history table accepts a supplied state at 6 s. It is required if a request does not supply that history.

The refit manifest is
`outputs/flow_failure_native_refit.QLIFZe/science/manifest.json`. All
32 attempts completed. Each coarse variant preserves the trace and passes
flux and continuity after projection. The fitted arms pass the **raw**
two-window timing target against their paired fine control. They miss the
5% startup pressure-difference gate and the wake field and observable
gates, so there is no accepted learned speedup. The fine baseline remains
accuracy-qualified in these bounded windows. This is a previously examined
DFG geometry and an excluded-from-fit audit evaluation. It establishes
neither blind transfer nor a full-horizon lead.

## Implementation and gate interpretation

- The historical loader indexes the fine predecessor one BDF2 frame earlier
  and uses four archive frames for the coarse predecessor. Its verified
  0.005 s header and the 0.02 s coarse step give wake history at 5.98 and 6.00 s.
  The new timed history API rejects a fine-step predecessor, unsolved
  pressure at a continuation time, solved pressure at BE startup and a
  different pressure convention. The archive replay retains its explicitly
  identified outlet-node diagnostic. Native Oseen seeds use their original
  zero-outlet pressure and need no conversion. [Archive loader](../../src/physgraph/experiments/flow_model_screen.py#L42) · [Timed history](../../src/physgraph/fem/split_flow.py#L224)
- Graph tensor conversion rejects a different pressure convention for a
  solved input unless the caller explicitly opts into a diagnostic. The
  time-zero velocity input accepts absent pressure. The graph still uses
  exact velocity trace values. The optional training reader can supply the
  analytically specified initially-at-rest state for this cylinder fixture.
  It leaves pressure absent. [Graph contract](../../src/physgraph/models/flow_pignn.py#L43) · [Fixture ablation](../../src/physgraph/experiments/flow_pignn_dev.py#L58)
- The historical graph validation checkpoint metric selects by velocity
  and pressure losses. Its divergence term is logged in the trained ablation
  and excluded from checkpoint selection. The measured parameter gradients
  and trajectory drift precede any assumption about its adequacy.
  [Training metric](../../src/physgraph/training/flow_pignn.py#L126)
- The new transfer correction minimizes the free velocity correction in
  the diagonal of the consistent P2 mass matrix. With fixed traces, it
  solves `(B_f D_f^-1 B_f^T) λ = Bu` in P1 and applies
  `u_f ← u_f - D_f^-1 B_f^T λ`. The remaining weak divergence and finiteness
  are checked. Positive diagonal weights avoid row-sum P2 lumping. This
  changes the correction metric and leaves native pressure and prescribed
  velocities intact. The existing fine consistent-mass projection remains
  the accepted control. Fine velocity, lift and pressure error are still
  independently scored. [Pressure-space projection](../../src/physgraph/fem/velocity_projection.py#L58)
- The unconstrained mass optimum and the probe-constrained optimum use
  access to fine truth at every sampled time. Their values measure attainable
  representation, without online timing or deployment claims. At the two
  cylinder probes, plain nodal restriction and prolongation exactly preserve
  each pressure reading to numerical precision in these meshes. This is
  directly recorded per frame and does not establish that an evolved pressure
  does so. [Best-in-span calculation](../../src/physgraph/fem/flow_audit_transfer.py#L7)
- The original fitted edge correction was zero at the first BE step. The
  target unsplit free momentum residual was nonzero, about `3.83e-4`.
  At the first seeded-wake step its full correction norm was `1.37e-3`
  against a coarse explicit advection norm of `2.34e-2` and an unsplit
  free momentum defect of about 0.547. Its free-load cosine to the opposite
  residual was 0.037. These are scale and direction diagnostics for a
  restricted target applied to an **unsplit** coarse BDF2 residual.
  They do not imply a unique split-method closure. The raw traces include
  all time points for the native, zero and fitted arms. Zero weights
  reproduce the native fields bitwise. [History factorial and defect](../../src/physgraph/experiments/flow_audit_coarse.py#L36)
- Coarse diagonal projection setup took roughly 13–15 ms, versus about
  0.30 s for consistent mass. Eight applications took about 6–7 ms versus
  about 55–61 ms. The cold paired fine-control deadlines were 0.980 and
  1.199 s. After diagonal projection the preflight left 0.084 and 0.331 s.
  Prepared-worker measurements reuse the solver, FE arrays, map and factor
  and include packet reload, state reset, runtime checks and serialization.
  Reference scoring is timed separately. No fallback was applied. The
  measured worker comparison is specific to coarse requests and does not
  claim a speed ratio against an unmeasured persistent fine worker.
- The native-history refit uses separate Oseen-generated coarse histories
  from time zero on the training and validation geometries. Wake target
  fields remain external labels at the fixed physical times. Its objective
  contains all FE field errors, normalized force and signed pressure
  histories, absolute net flux and weak divergence scaled by the frozen
  limits. Post-output projection makes the last two terms near zero in the
  tested regime. It keeps the original three edge weights, or substitutes
  one normalized pressure-jump-weighted velocity flux for the third feature.
  The pressure is sampled in P1 at the P2 coordinates. Both keep zero net
  dual load. The held-out geometry is excluded from the fitting protocol.
  [Native fit](../../src/physgraph/experiments/flow_audit_native_refit.py) · [Pressure-feature ablation](../../src/physgraph/models/coarse_momentum.py)
- The first native refit at `cd58786` completed both fits and then stopped
  before timing on a time/field argument-order error in reference scoring.
  Its preserved ledger exited 1 in `outputs/flow_failure_native_refit.zCfNyM`.
  The corrected replay at `9d31bd4` is a fresh run.

## Replay

Run from the audit checkout with CPU FEniCSx and the archived local data.
For original-revision replays use the commands in reports 20 and 21 from
the detached implementation worktrees.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-audit-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
archive=../../outputs/cylinder_full_qualification_20261112
fixtures=../../outputs/flow_acceleration_cpu_20261128/model_screen.j0xyWa/benchmark
run="$(mktemp -d outputs/flow_failure_replay.XXXXXX)"
timeout 240s "$py" scripts/run_flow_failure_audit.py \
  --config configs/experiments/flow_failure_audit_v1.json \
  --archive-root "$archive" --fixture-root "$fixtures" --output "$run/audit"
timeout 150s "$py" scripts/run_flow_failure_audit.py \
  --config configs/experiments/flow_native_closure_audit_v1.json \
  --native-refit-from "$run/audit/manifest.json" \
  --archive-root "$archive" --fixture-root "$fixtures" --output "$run/refit"
"$py" -m pytest -q tests/test_flow_model_screen.py
"$py" -m pytest -q tests/test_flow_pignn_contract.py tests/test_flow_pignn_model.py tests/test_flow_pignn_training.py
"$py" -m pytest -q tests/test_flow_coarse_closure.py
"$py" -m pytest -q tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

## Architecture decision

Keep the inexpensive continuity projection and the strict history/pressure
contracts. Move the next development experiment to a numerical control:
redistribute the level-4 spatial budget toward the cylinder pressure probes
and the near wake, generate that control's own history from rest, and score
it against the archived fine trajectory using the existing gates. Check
cold latency before any new fit. The current 84 ms startup headroom is the
total allowance for added solver, setup and transfer cost. At fixed setup
cost it could accommodate roughly one extra eight-step block of coarse solve work
(about 0.07–0.08 s across eight steps). Local mesh changes may raise setup
and transfer costs, which the proposed measurement must include. This tests
a physical representation and time-evolution bottleneck without first
increasing graph capacity. Full qualification and transfer to new meshes
remain separate experiments.

No learned arm qualifies. The native-history refits trade a modest
reduction in velocity and lift error for worse wake pressure. Both also
worsened the separately reported validation objective. Diagonal projection
isolates that failure by passing continuity and flux even when the raw
coarse fields and observables miss their limits. All 24 prepared-worker
output field arrays and times matched their cold equivalents bitwise.

## Verification

The final code ran all commands below against the same float64 CPU
environment. Logs and per-command exit codes are under
`outputs/flow_failure_native_refit.QLIFZe`.

| Command or replay | Exit | Result |
| --- | ---: | --- |
| Historical M1 replay at `b5abfc7` | 0 | 36 requests, exact physical-score parity |
| Historical closure replay at `c5f24a9` | 0 | 24 requests, exact physical-score parity |
| Causal audit and continuity comparison | 0 | 32 cold projection/control attempts and 24 prepared attempts |
| Native-history refit and pressure ablation | 0 | 32 timed requests, no qualified learned arm |
| `pytest -q tests/test_flow_model_screen.py` | 0 | 6 passed |
| `pytest -q tests/test_flow_pignn_contract.py tests/test_flow_pignn_model.py tests/test_flow_pignn_training.py` | 0 | 8 passed |
| `pytest -q tests/test_flow_coarse_closure.py` | 0 | 4 passed |
| `pytest -q tests/test_flow_failure_audit.py` | 0 | 7 passed |
| `pytest -q` | 0 | 686 passed, 10 skipped |
| `scripts/mesh_convergence.py --sizes 8 16 32` | 0 | Expected L² and H¹ rate. Finest relative errors 0.002701 and 0.049056. |

The skips comprise nine real GPU cases and the intentionally
missing-FEniCSx path in a configured FEniCSx environment. The archived
reference, historical reports and screen config are preserved. No
level-32 qualification or five-trajectory study was launched.
