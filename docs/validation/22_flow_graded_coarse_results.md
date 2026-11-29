# Fixed-budget DFG grading from rest

This increment measures the numerical experiment proposed in the
[coarse failure audit](flow_m1_closure_failure_audit.md). It tests a single
fixed-budget mesh redistribution and a paired timestep control. All
numerical arms start from rest, generate their own six-second histories,
and continue through 6.16 s. No closure is trained or applied.

## Design

The graded mesh moves its three interior cylinder rings to offsets
0.0065, 0.015 and 0.030 m. It adds a 21 by 9 wake lattice from
0.10 to 0.70 m downstream of the cylinder center and within 0.104 m
on either side of the centerline. Remaining interior points are chosen
deterministically to retain background coverage. Wall and obstacle
facets, the polygonal obstacle, outer geometry, coefficient values and
output probe positions are held fixed.

Both coarse meshes have 716 P1 pressure and 5,392 P2 velocity DOFs on
1,264 triangles, with identical exterior facets. The 0.09 m cylinder
neighborhood contains 180 versus 256 vertices, and the prescribed wake
patch contains 101 versus 189 vertices. The graded mesh has strictly
positive triangle areas. These figures count all point sites in the
reported regions, including any overlap. [Mesh builder](../../src/physgraph/mesh/cylinder_flow_graded.py)

The experiment freezes standard and graded candidates at 0.02 and
0.01 s. The level-8 fine numerical control uses 0.005 s. Each uses
scalar Oseen and the same 0.08 s factor-refresh cadence. Coarse fields
are sampled in native P2/P1 basis on the level-8 output space, with
trace-preserving diagonal-mass velocity projection. The fine control
retains the consistent-mass velocity projection. Both output paths
leave pressure unchanged. Scores use the original independently archived
level-8 BDF2 truth, signed pressure difference and locked limits.

The two windows request eight solved frames each at 0.02 s spacing,
from 0.02–0.16 s and 6.02–6.16 s. The prefix generates a valid native
pressure and the two velocity history frames at the computational
timestep. Pressure is unavailable at time zero. All arms integrate
continuously in the from-rest ledger. The separate cold request ledger
uses four alternating repeats per arm and supplied histories for wake.
Each restart verifies mesh and timestep provenance. The historical
fine control loaded with archived BDF2 history at 6 s is also replayed,
and is labelled separately because it has a different start-state
policy. There is no phase alignment.

Cold times include mesh construction, solver and monitor setup, history
read/validation where applicable, sampling, projection, checks and
serialization. FEM reference preparation and scoring are offline. The
from-rest wall time includes the entire 6.16 s integration and writes
only the declared samples. Optional snapshot serialization is recorded
separately. No claim about deployment p95 is made from four repeats.

## Results

The experiment exited 0 in 125.20 s. It completed 5 from-rest trajectories and 44 cold requests, with all physical failures retained.

| Native arm | 0–6.16 s wall | Startup cold | Wake cold | Startup u / signed Δp | Wake u / p | Wake lift / signed Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| level4_dt20ms | 3.79 s | 0.890 s | 0.898 s | 2.63% / 5.79% | 33.17% / 24.93% | 120.75% / 68.03% |
| graded_dt20ms | 4.76 s | 0.956 s | 0.976 s | 5.46% / 5.59% | 52.88% / 36.97% | 121.82% / 72.11% |
| level4_dt10ms | 6.44 s | 0.960 s | 0.961 s | 2.64% / 3.99% | 41.78% / 31.13% | 71.00% / 11.86% |
| graded_dt10ms | 7.11 s | 1.008 s | 1.037 s | 5.47% / 2.79% | 28.13% / 20.88% | 50.82% / 41.03% |
| fine_native_dt5ms | 39.32 s | 1.901 s | 2.129 s | 0.05% / 0.28% | 6.56% / 6.21% | 18.77% / 3.42% |

The prior fine **archived-history** control passed the wake in 2.118 s median, with 0.08% velocity, 0.16% pressure, 0.33% lift and 0.24% signed pressure error. Its supplied BDF2 history excludes it from the from-rest comparison.

### Physical gate outcomes

| Arm | Startup failed checks | Wake failed checks |
| --- | --- | --- |
| level4_dt20ms | observables | fields, observables |
| graded_dt20ms | fields, observables | fields, observables |
| level4_dt10ms | None | fields, observables |
| graded_dt10ms | fields | fields, observables |
| fine_native_dt5ms | None | fields, observables |

All native cold replays matched the corresponding contiguously evolved velocity and pressure arrays bitwise. The largest reported process high-water RSS was 485 MB.

### Provenance

- Implementation `d6f7da23dec5a6babd0fad69105453e11a886979` with fingerprint `50ce2faa9dfc50a95bb1237329d2c3399b416f9fc0f0e5d3a315f9505863e2f0`
- Config SHA-256 `54943a72ff7b7dd13f9ec0d31930013238a3f9266dd47fbe4c11e4578aca665a`
- Main manifest SHA-256 `922b5c24f0f5ff9d6c4d23b228c6fc7f65b6c132729d3930d801c7784283f022`
- Reference SHA-256 `88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071`
- Regional manifest SHA-256 `d5b377721e44956212f5cc42e98b6220116b2f7f76b30533507e65a7305ada5d`

## Interpretation

The standard 10 ms run passed startup. No coarse configuration passed
the wake. At 20 ms the graded mesh made from-rest wake field and
observable errors worse. At 10 ms it improved the coarse wake velocity,
pressure and lift errors from 41.78%, 31.13% and 71.00% to 28.13%, 20.88%
and 50.82%. Its signed pressure-difference error moved in the opposite
direction, from 11.86% to 41.03%. All arms satisfied exact boundary
values and projected continuity and flux. The two-by-two comparison
shows a mesh/timestep interaction within this case.

The offline native FE partition checks error by the level-8 triangle
centroid. It uses a 0.12 m cylinder neighborhood, the prescribed wake
patch outside that neighborhood, and the remainder. At 10 ms, grading
cut the wake-patch velocity error from 72.26% to 36.49% and its pressure
error from 31.08% to 16.14%. The remainder still accounts for 67.1% of
the graded velocity error energy and 79.4% of the pressure error energy.
Front and rear absolute pressure RMS errors rose from 0.0172 and
0.0145 to 0.0250 and 0.0222 m²/s². Regional field improvement is
insufficient to establish probe accuracy. The repartitioned mesh's
minimum angle fell from 12.31° to 4.59°. The evidence does not isolate
a causal contribution from angle quality or from removing background
sites.

The graded 10 ms cold request adds about 48 ms startup and 76 ms wake
relative to standard 10 ms. Median mesh creation grows from about
15 ms to 33 ms and transfer setup grows from about 221–226 ms to
262–265 ms. The fine monitoring setup remains about 0.44 s. The
two-second scale of the fine window runs and the sub-1.1-second times of
the coarse runs are raw timing measurements. Neither the fine arm with
its own history nor a coarse arm passed both windows. A speedup at
matched, accepted accuracy is therefore unavailable. No candidate
advances to closure fitting.

The level-8 fine control exposes a separate issue with the comparator:
a good replay from supplied BDF2 history does not capture autonomous
wake drift. The next measurement should use the same level-8 mesh and
fine Oseen scheme with a **2.5 ms** timestep from rest, compared with
the validated 5 ms replay above at identical output times. That
isolates time-discretization and accumulated splitting error before
reallocating more coarse DOFs. Roughly 80 s is a planning estimate for
one reduced-output trajectory if step cost is similar to this 39.32 s
run. It is outside the measured results here.

## Reproduce

Run from the experiment checkout with the CPU FEniCSx environment and
independent archives already available. The measured host was the
Ryzen 5 5600H with one requested BLAS/OpenMP thread, one rank, real float64,
DOLFINx 0.10.0 and PETSc 3.25.6. The manifest includes Python, mesh and
solver versions, mesh fingerprints, field/pressure degrees and DOFs,
raw errors, physical times, failure states and timings. Historical files
remain separate.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-graded-mpl.XXXXXX)"
py=../../.fenicsx-env/bin/python
run="$(mktemp -d outputs/flow_graded_coarse.XXXXXX)"
timeout 240s "$py" scripts/run_flow_graded_coarse.py \
  --config configs/experiments/flow_graded_coarse_v1.json \
  --archive-root ../../outputs/cylinder_full_qualification_20261112 \
  --output "$run/screen"
"$py" -m pytest -q tests/test_flow_graded_coarse.py tests/test_flow_model_screen.py tests/test_flow_failure_audit.py
"$py" -m pytest -q
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

The measured run is at `outputs/flow_graded_coarse.j5QkaW` in the
experiment checkout. The optional regional diagnostic reuses its
archives and can be replayed locally using
`"$py" outputs/flow_graded_coarse.j5QkaW/region_audit.py --screen "$run/screen" --output "$run/regions.json"`.
The diagnostic script and both manifests retain independently verifiable
input digests.

## Verification

- Focused mesh, flow screen and audit tests exited 0 with **16 passed**.
- The full CPU/FEniCSx suite exited 0 with **689 passed and 10 skipped**.
  Nine skips require real GPU hardware and one exercises missing FEniCSx.
- Scalar mesh convergence at sizes 8, 16 and 32 exited 0 with the expected
  L² and H¹ rates. Finest relative errors were 0.002701 and 0.049056.
- The unchanged standard level-4 and level-8 generator outputs match
  the archived vertices, triangles, boundary facets and tags exactly.
- The main and regional runs both exited 0. Their physical non-passes
  remain visible in the raw ledger. The locked screen config and
  historical independent truth remain intact.
