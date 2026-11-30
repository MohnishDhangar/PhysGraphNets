# M4-3. Production-scale CPU learning opportunity

**HOLD Track A scientific training.** Full-size deterministic and rollback data are available. Production-size graph inference is measured at startup, and all three wake graph profiles were refused for memory. The 10% exploratory gate remains unsupported.

The sealed original workload is a 67,539-DOF Taylor–Hood P2/P1 DFG
cylinder at 5 ms through 1,232 steps and 6.16 s, with backward-Euler
startup, BDF2 history, natural outlet traction, the native pressure
datum, and current-time essential trace. The rebuilt M4-0 registry
matched its prior byte-for-byte checksum inventory. The original
reference SHA-256 is
`18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2`.
The native mesh SHA-256 is
`0f794a76dd693b0d90b47057e584006534708a63af13e305af56e8e85d006f01`.
The verified original and reverse-order cold results remain
**1.618× median with 1.72% spread**. N1 remains the qualified
classical baseline for that complete request.

The new jobs matched the pinned Ryzen 5 5600H CPU, affinity 0–11,
Python 3.12.13, one MPI rank and one thread per numerical library,
float64, DOLFINx 0.10.0, PETSc 3.25.6, NumPy 2.5.4 and the shared
pre-warmed JIT cache. The worker source and time-varying host
memory pressure differ between campaigns. The new runs used short
diagnostic histories and split output. Their elapsed times enter
a projection together with the historical complete-request costs.

## Implementation paths

- [N1 assembly, advancement and rollback](../../src/physgraph/fem/nonlinear_wake.py)
- [Configured GMRES/MUMPS lifecycle](../../src/physgraph/fem/coupled_oseen.py)
- [Current correction, constraints and residual guard](../../src/physgraph/fem/mixed_correction_guess.py)
- [Fixed-system replay and deterministic proposals](../../src/physgraph/experiments/flow_m4_probes.py)
- [Graph preparation and forward pass](../../src/physgraph/models/mixed_correction_graph.py)
- [Opportunity worker and budget](../../src/physgraph/experiments/flow_m4_opportunity.py)
- [Watchdog](../../src/physgraph/experiments/flow_m4.py) · [Offline accuracy and timing projection](../../src/physgraph/experiments/flow_m4_opportunity_analysis.py)

## Matrix, guesses and correctness

The existing source assembles the stored system `J d = F` and
subtracts `d` in the line search. The physical update `delta = -d`
satisfies the signed equation `J delta = -F`. All native guesses
are in the existing stored-correction convention. The measured
KSP is GMRES(45), right-preconditioned with the existing MUMPS LU
factor, an unpreconditioned residual norm, and tolerances
`rtol=1e-10`, `atol=1e-14` and `max_it=150`. Factor refresh stays
on the 0.08 s cadence and the usual phase or restart boundaries.

At four sampled matrices in each window, all candidates saw the
same current J, RHS, MUMPS factor and stopping criteria. The
first sample of every window compared the KSP iteration-zero
residual with an independently evaluated norm. For startup the
default and explicit zero residuals both equaled 1.214e-4. The
applied preconditioner guess started at 1.152e-16. PETSc reported
these same iteration-zero norms, with convergence reason 3.
All sampled accepted corrections agreed with the independent
oracle within the stated coefficient tolerance. The constant
pressure test had nonzero Jacobian action, approximately 0.04761,
and all pressure DOFs were outside the essential velocity set.
The natural-pressure guess has no mean-pressure recentering step.

The installed PETSc header and petsc4py 3.25.6 stubs expose the
nonzero flag, internal Knoll application and the Fischer API. Explicit `PCApply` reproduces
the Knoll operation and lets the existing guard inspect the
vector before KSP. Fischer model 2 assumes a positive definite
operator. The installed Python interface exposes the internal
Fischer option and lacks an inspectable guess object for the
existing pre-solve guard, so this experiment held that option
outside the admitted candidate set. Prior and extrapolated
corrections explicitly check current native identity and timestep
adjacency. The first step of each independent worker starts
with a zero previous-correction guess. Extrapolation uses the
one available accepted correction before it has two.
[PETSc KSP guide](https://petsc.org/release/manual/ksp/) ·
[Nonzero guess](https://petsc.org/release/manualpages/KSP/KSPSetInitialGuessNonzero/) ·
[Guess object](https://petsc.org/release/manualpages/KSP/KSPSetGuess/) ·
[Knoll](https://petsc.org/release/manualpages/KSP/KSPSetInitialGuessKnoll/) ·
[Fischer implementation](https://petsc.org/release/src/ksp/ksp/guess/impls/fischer/fischer.c.html)

The oracle independently runs SciPy GMRES on the right
preconditioned operator with stricter tolerances, then checks the
true current residual and homogeneous correction trace. It
shares the established PETSc factor. Its construction is counted
as diagnostic work. The original KSP path advances after the
fixed-system comparisons. No oracle is an autonomous proposal.

| Native initialization | Iterations | KSP s | Solve plus guess/check s | Guard refusals |
| --- | ---: | ---: | ---: | ---: |
| default | 89 | 2.622 | 2.649 | 0 |
| zero | 89 | 2.586 | 2.642 | 0 |
| previous | 81 | 2.366 | 2.409 | 0 |
| extrapolated | 75 | 2.311 | 2.356 | 0 |
| preconditioner | 73 | 2.076 | 2.504 | 0 |
| oracle | 0 | 0.034 | 0.090 | 0 |

The table aggregates 16 production systems. Maximum correction difference from the independent oracle was 6.79e-12. Fixed candidates shared the worker RSS high-water mark. Autonomous arms have separate RSS measurements. Raw records preserve every sampled residual and convergence reason.

## 24-step autonomous profiles

Every launched arm begins in a fresh process. Later starts use
checksummed archived velocity at the current and predecessor time
and pressure at the current time. Each arm advances its own
accepted states. Qualifying cold histories and future fields
stay outside its job. The worker audits reference file opens
after loading the seed. Split-output workers spool the scheduled
native fields and serialize their native checkpoint. The offline
scorer replays projection and the physical gates. Startup
preserves six scheduled frames, 3.0 s has no frame due, and the
4.0 and 5.5 s windows preserve 24 scheduled frames each.

The integrated-output workers initially failed memory admission
before any launch. The split-output variant kept the original
600 s allocation and moved projection and its data allocation
to scoring. Its estimates used the separately measured historical
solver and projector RSS. The first eligible graph startup then
ran with the actual model and complete mixed solver. Readmission
of unlaunched wake graph jobs used its observed peak and solver
phase growth plus 15%, with the same 512 MiB host reserve.

| Start | N1 seconds / iterations | Extrapolated seconds / iterations | Graph seconds / fallback |
| ---: | ---: | ---: | ---: |
| 0.0 s | 7.347 / 92 | 8.623 / 76 | 31.063 / 24 |
| 3.0 s | 6.392 / 84 | 6.253 / 67 | Memory refusal |
| 4.0 s | 8.318 / 142 | 7.246 / 119 | Memory refusal |
| 5.5 s | 12.063 / 273 | 11.502 / 248 | Memory refusal |

The request time for the fixed arm removes the measured diagnostic
probe time. This is the observed split-output base with probes
subtracted. End-to-end projections retain the sealed output,
serialization, setup and residual cost breakdown. State histories
are independently checked on the available scheduled frames.
Extrapolation was the strongest fixed-system candidate by solve-plus-construction time. Its phase-weighted autonomous advance projection saves 4.02 s (1.07%) against original N1. The conservative sensitivity retains 65% of each favorable phase delta and all regressions and yields a 3.12 s regression. The two startup proposal rejections required fallback and increased startup elapsed time. All 8 scored arms passed the available-frame physical gates. Maximum terminal native checkpoint discrepancy versus matched N1 was 1.15e-11. Extrapolation is the strongest tested deterministic candidate for future short comparisons.

| N1 control start | J assembly s | Current RHS s | PC setup s | KSP s | True linear check s | Line search s | Native checkpoint/fields serialization s | RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 1.671 | 0.129 | 1.617 | 2.652 | 0.038 | 0.157 | 0.161 | 387 |
| 3.0 | 1.638 | 0.143 | 1.065 | 2.368 | 0.036 | 0.177 | 0.039 | 390 |
| 4.0 | 1.775 | 0.149 | 1.136 | 4.017 | 0.039 | 0.186 | 0.038 | 394 |
| 5.5 | 1.749 | 0.138 | 1.623 | 7.321 | 0.040 | 0.159 | 0.060 | 394 |

Current RHS is the first nonlinear residual assembly. Line search includes its own residual checks, and the two categories are kept separate in the raw records. Replay projection is timed offline.

## Graph overhead and safeguarded failure

The untrained width-16 CPU model used 29,944 velocity nodes and
309,462 directed graph edges. Its weight SHA-256 is
`8a6cc69a30edd535cb7561c43137783d76bf782f476d852cff0935b350a92af2`.
The startup worker measured 1.454 s for Torch import and model
construction, and 0.569 s for graph mesh/boundary/geometry setup.
Median dynamic features, forward pass and native mapping took
4.23 ms, 372.51 ms and 0.46 ms. The fastest forward took 343.71
ms. Native mapping preserved the natural pressure datum and
homogeneous correction trace. Execution used CPU allocations
throughout. The per-step records separate constraint checks,
PETSc vector insertion and initial true residual. The residual
guard rejected all 24 untrained proposals at startup, so every
step followed the single allowed deterministic fallback.
Sampled peak RSS was 840 MiB.

Production-size safeguards exercised 13 cases including valid
zero and preconditioner guesses, random and large finite
vectors, incompatible gauge, essential entries, stale token,
wrong length, NaN, Inf, unfavorable residual, and injected
KSP nonconvergence. The accepted states differed from control by
at most 1.23e-15 in native coefficients. The first solved
pressure was at 0.005 s. PETSc returned reason −3 for the
injected 0-iteration attempt. The fallback saw the exact
reassembled RHS. Double failure stopped after two total solves
with the physical state and startup pressure availability
preserved. The serialized startup checkpoint reproduced the
next coefficients exactly and preserved the 0.010 s pressure
timestamp.

| Unlaunched wake graph window | Available after reserve, MiB | Required, MiB |
| ---: | ---: | ---: |
| 3.0 s | 433 | 968 |
| 4.0 s | 248 | 973 |
| 5.5 s | 447 | 973 |

Startup graph advance used 12.680 s in discarded attempts and 15.275 s in the deterministic fallback path. Its median initial residual evaluation took 1.75 ms and native PETSc vector insertion took 0.049 ms. The actual allocation charged 158.596 of 600 s, leaving 441.404 s. Every launched job completed; the unlaunched entries record memory refusals and zero scientific charges. The integrated-output first pass remains in the ledger as an unspent preflight.

## Complete-request model

The sealed 374.104 s N1 request spent 211.529 s in KSP, 83.344 s
assembling Jacobians, 38.564 s setting up factors, 1.786 s on
true linear residuals, 13.712 s on nonlinear residual work,
and 4.859 s in setup. Reconstruction, projection and diagnostics
cost 17.246 s, and spool/final serialization cost 1.524 s.
The non-KSP total is 162.576 s. The phase model retains the full
scheduled output and checkpoint costs. Per-step RHS assembly,
line-search work, accepted solver work, dropped attempt spend,
and graph insertion costs are in the component and worker logs.

The zero-inference-cost, zero-KSP arithmetic ceiling is **2.301×**.
The 187.052 s target requires removing **88.43%** of the historical
KSP cost even before inference. Perfect KSP removal leaves
24.476 s for graph overhead at 2×, or **19.87 ms per step** across
all 1,232 steps. At the 10% gate it leaves **141.33 ms per step**.
The fixed oracle eliminated Krylov iterations on the sampled
systems. KSP dispatch, the residual checks, and all assembly
and factor work still occur.

Use the historical 312 / 400 / 250 / 270 phase weights. Repeating
the fastest startup forward across its 312-step bin alone costs
107.24 s. With zero KSP, free graph work in the other bins and
zero graph setup, the modeled request is already **269.81 s
(1.386×)**. A perfect selective policy invoking the graph only
when profitable could remove at most 180.28 s of KSP time when
wake graph work is free and startup uses its fastest measured
forward latency. That conditional scenario still falls short
of removing 187.05 s. At the fastest observed latency in all
bins, even perfect selection saves only **16.49 s (4.41%)**,
before setup, validation and fallback. These are conditional
projections for the tested CPU architecture.

The conservative phase-complete graph envelope requires the missing wake timings. Conditional projections strongly disfavor this CPU graph for a dense policy and provide no support for a 10% exploratory pass. The next evidence step is the three missing graph windows on a host satisfying their observed-memory floors. The resampled live floor was 968–973 MiB after the 512 MiB physical reserve. The full R1 reference request is prepared separately.

## Reproduction and tests

Use the recorded branch revisions, source and protocol hashes,
exact native seeds and original reference. The commands below
document the requests that consumed this allocation. Another
campaign needs a new explicit allocation identifier. For analysis
the existing run is read-only apart from derived summaries.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg GIT_OPTIONAL_LOCKS=0
py=../../.fenicsx-env/bin/python
"$py" scripts/run_flow_m4.py registry --output outputs/m4-production/registry.json
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production --wait-s 180
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-split \
  --unspent outputs/m4-production --wait-s 90
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-split --recheck-graph --wait-s 55
"$py" scripts/run_flow_m4_opportunity.py --output outputs/m4-production-split --analyze
```

The original admission attempt used `8d296e7`, the split-output
request used `b8ebd57`, and the graph readmission controller used
`95f4ed9`. Budget, flags, order, seed, request, and raw artifact
hashes are retained. Verification ran at `c202d781f54963b18db8bdc9bd2c5a3ecf2df5da`.

| Verification | Exit | Actual result |
| --- | ---: | --- |
| Focused level-16 opportunity, M4/M5, nonlinear, wake and archive suite | 0 | 136 passed in 51.32s |
| Pinned CPU `python -m pytest -q` | 0 | 761 passed, 10 skipped in 249.08s (0:04:09) |
| Scalar `mesh_convergence.py --sizes 8 16 32` | 0 | Relative L² errors 0.0422122, 0.0107514, 0.00270066 |
| Archived frame scoring and projection | 0 | All scheduled-frame gates passed, decision HOLD |

[Full opportunity ledger](../../outputs/m4-production-split/manifest.json) ·
[Cost model and independent scores](../../outputs/m4-production-split/analysis.json) ·
[Executed verification](../../outputs/m4-production-verification/) ·
[Artifact index](../../outputs/m4-production-report/evidence.json) ·
[Separate full R1 resource request](40_flow_m4_1b_r1_full_reference_request.md)
