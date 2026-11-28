# CPU flow acceleration and graph closure

## Decision

The prepared Oseen pressure-splitting solver is the fastest stable development candidate measured at level 32. The scalar momentum variant completed the 64-step fine-grid trial in 53.8 s with native P2 velocity and P1 pressure output at every solved time. Its recurring 48.3 s for 64 steps projects to 40.3 min for 3,200 steps if the same rate holds. Qualification still depends on the wake, the full measured wall time and the independent refinement gates. The complete level-16 Oseen run missed the lift gate. The existing BDF2 solver remains the default.

The graph closure failed development. Two 0.4 s development cases gave a 1.47× median speedup against the fastest arm that passed their accuracy checks. Lift history RMS errors were 51.0% and 48.3% against a 5% limit. Locked identities remain unused.

## Source and measured CPU trials

The source pin is `9d880b347c1e9cd8cfbce3d54d9fc5d171af8ba8` on `research/fluid-thermal-increment-20261128`. The acceleration work is isolated on `research/flow-acceleration-20261128`. Runs used real float64, one PETSc rank, one OpenMP and OpenBLAS thread on the Ryzen 5 5600H, DOLFINx 0.10.0, PETSc 3.25.6 and Python 3.12.13. The scalar full trajectory additionally pins CPU 4. Generated data and checkpoints are under ignored `outputs/flow_acceleration_cpu_20261128`. Manifests carry the source fingerprint for each run. Matched trials used the same physical constants, mesh generation, physical sample times and P2/P1 field cadence. Legacy archives additionally contain nodal reactions. Prepared archives contain conormal surface and momentum-defect diagnostics. Timings across separate launches can include host contention.

| Level and workload | Backend | Measured wall time | Result |
| --- | --- | ---: | --- |
| 16, eight startup steps | MUMPS | 20.92 s | Matched archive |
| 16, eight developed steps from step 1,200 | MUMPS | 29.22 s | Matched archive |
| 16, eight startup and eight developed steps | CPU cached | 16.68 s and 21.52 s | Matched archive |
| 16, eight startup and eight developed steps | Compiled BDF2 Newton–Schur | 34.2–36.1 s and 58.9 s | Maximum relative FE errors below `1.2e-10` in the completed comparisons |
| 16, eight developed steps from step 1,200 | Explicit pressure splitting, AMG | 2.41 s | Maximum relative FE errors 0.34% velocity and 0.31% pressure on a converted seed |
| 32, two startup steps | MUMPS | 42.60 s total, 39.48 s advance and archive | Discrete checks passed |
| 32, two startup steps | Compiled BDF2 Newton–Schur | 75.39 s total | Discrete checks passed |
| 32, two startup steps | Oseen, lagged scalar LU | 8.55 s total | Compared with the two independent-checked FEM fields |
| 16, all 1,600 steps | Oseen, Helmholtz Cholesky | 686.45 s total | Published peak lift failed |
| 32, 16 startup steps | Explicit pressure splitting, Cholesky | 15.89 s total, 6.96 s recurring | Startup only |
| 32, 64 startup steps | Oseen, Helmholtz AMG | 80.12 s total, 74.54 s recurring | Startup only |
| 32, 64 startup steps | Oseen, Helmholtz Cholesky | 65.07 s total, 57.31 s recurring | Startup only |
| 32, 64 startup steps | Oseen, lagged vector LU | 64.46 s total, 58.69 s recurring | Startup only |
| 32, 64 startup steps | Oseen, lagged scalar LU | 53.80 s total, 48.33 s recurring | Startup only |

The lapsed level-32 explicit run committed 480 steps. In early quiet windows the end-to-end rate was 0.61–0.71 s per step. The separate level-16 explicit run failed a finite residual check after its 224-step commit at 1.12 s. The stable Oseen scheme changes the momentum solve, so its projected time uses its own measurements. The scalar version reduced mean momentum assembly from 172 ms to 65 ms per step relative to lagged vector LU. The difference in mean linear solve time was 316 ms versus 307 ms. The scalar pilot used 1.29 GB peak RSS. At approximately 58 MB per 32-step chunk, reserve about 6 GB for the fine trajectory. [Legacy control](../../../../outputs/flow_acceleration_cpu_20261128/level32_startup_mumps/manifest.json) · [Scalar pilot](../../../../outputs/flow_acceleration_cpu_20261128/lev32_64_ipcs-oseen-scalar/manifest.json) · [Failed explicit run](../../../../outputs/flow_acceleration_cpu_20261128/ipcs_level16_full/manifest.json)

The level-16 Oseen trajectory used 14,642 triangles, 59,888 velocity DOFs and 7,651 pressure DOFs. It peaked at 568 MB RSS and produced 811 MB of native archives. Relative to the published DFG summaries, drag differed by 0.29%, lift by 10.04% and the signed final pressure difference by 1.17%. Drag and lift peak times differed from the publication by 0.0016 and 0.0028 s. The largest net flux magnitude was `7.14e-4` and the maximum lumped weak-divergence norm was `5.95e-2`. Boundary and obstacle velocity errors were zero. The largest conormal versus reconstructed force differences were 0.49% of published peak drag and 0.32% of peak lift. These are split-method diagnostics. [Complete level-16 solver evidence](../../../../outputs/flow_acceleration_cpu_20261128/oseen_level16_full/manifest.json)

The matched archive comparison used all 1,600 level-16 times. Relative FE space-time RMS errors were 4.25% for velocity and 3.05% for pressure. Fixed-scale history RMS differences were 0.29% for drag, 8.97% for lift and 5.07% for signed pressure difference. At 8 s the velocity field error was 14.32%. The prefix through 5.44 s had already reached 6.06% lift history difference. Short seeded wake replays measure local agreement over eight steps and miss accumulated wake error. [Complete reference comparison](../../../../outputs/flow_acceleration_cpu_20261128/oseen_level16_full_reference.json) · [Prefix comparison](../../../../outputs/flow_acceleration_cpu_20261128/oseen_level16_prefix_reference.json)

The fine scalar run has a measured two-step cold speedup of 4.98× over the matched MUMPS replay. Its two-step relative field RMS differences were 2.57% velocity and 0.82% pressure against the separate archived reference whose two frames passed independent FEniCSx checks. The 64-step rate implies about 40 min at startup. Quiet full-run startup chunks were consistent with that estimate. A 40–55 min planning range corresponds to roughly 19–26× against the 17.5 h legacy startup extrapolation. The range assumes the fine wake can run near the observed step costs. The fastest candidate still needs a measured level-32 wake and the fine physical gates. [Matched two-step comparison](../../../../outputs/flow_acceleration_cpu_20261128/oseen_scalar_level32_matched_startup.json) · [Active fine scalar run](../../../../outputs/flow_acceleration_cpu_20261128/oseen_scalar_level32_full/progress.json) · [Seeded level-16 Oseen wake timing](../../../../outputs/flow_acceleration_cpu_20261128/oseen_prepared_level16_01200/manifest.json)

## Software verification

The CPU suite at `7d1396c` returned **661 passed and 10 skipped**. The skips cover the deliberately absent-dependency path in the FEniCSx environment and nine explicit real GPU tests. The basic no-Torch and no-FEniCSx subset at `8434132` returned 130 passed and 12 skips for FEniCSx and prepared-flow tests. The changed-path suite additionally returned 56 passed. The sine mesh convergence demo passed with relative L² errors 0.042212, 0.010751 and 0.002701, and H¹ seminorm errors 0.194378, 0.097926 and 0.049056. [Full suite](../../../../outputs/flow_acceleration_cpu_20261128/pytest_cpu_final.log) · [Basic CPU subset](../../../../outputs/flow_acceleration_cpu_20261128/pytest_basic_cpu.log) · [Focused verification](../../../../outputs/flow_acceleration_cpu_20261128/pytest_prepared_acceptance.log) · [Scalar convergence](../../../../outputs/flow_acceleration_cpu_20261128/convergence_cpu_final/convergence_manifest.json)

## Discretization and numerical verification

Write `τ = dt/α`, with `α = 1` for backward Euler startup and `α = 3/2` for BDF2. The normalized velocity history is `h = u⁰` at startup and `h = (4uⁿ⁻¹−uⁿ⁻²)/3` subsequently. The convecting field is `w = uⁿ⁻¹` at startup and `w = 2uⁿ⁻¹−uⁿ⁻²` subsequently. The tentative momentum problem on native P2 tests `v` with zero prescribed trace is

```text
(u*, v) + τ ν (∇u*, ∇v) + τ ((w·∇)u*, v)
  = (h, v) + τ (f, v) + τ (pⁿ⁻¹, div v).
```

The earlier trial evaluates the third term using `w` in place of `u*` and moves it to the right. The Oseen version assembles the actual convecting operator every step. The scalar version factors one preconditioning operator for both velocity components, refreshes at every archive chunk and switches from BE to BDF2 at step 2. GMRES tests the current constrained operator and explicitly calculates its true residual. The alternative coupled backend keeps the original nonlinear equations and uses the actual compiled Jacobian with a stationary Schur approximation `B diag(F)⁻¹ Bᵀ`. That backend matches the FEM reference in the small independent SNES test. It spent most of the level-16 solve time applying the block preconditioner.

The pressure increment solves `(∇φ, ∇q) = −(div u*, q)/τ` on P1 tests vanishing on the outlet, with zero increment trace there. The corrected velocity solves `(uⁿ, v) = (u*−τ∇φ, v)` with the current prescribed P2 trace applied exactly. The outlet pressure trace stays zero because the initial pressure prior is zero. The tentative momentum uses the natural outlet conormal. The split pressure boundary is a discrete assumption that can affect outlet and wake accuracy. Pressure is exported at the solved integer times starting at `dt`. The endpoint is the actual solve at 8 s. The published comparison retains the archived pressure reference timestamp of 7.9996875 s. No temporal shift is fitted. The exact compatible zero velocity initializes the cylinder. Closed velocity boundaries are outside this implementation's scope.

The discrete verification covers the divergence-free manufactured shear `u=(t(1+y−y²), 0)`, `p=1−x`, with body force `(1+y−y²+2νt−1,0)`. The independent triangle-edge integration checks the conormal force and inlet/outlet flux signs. Prepared archives retain separate velocity and pressure times, the two velocity histories and the last pressure. Mesh, timestep, scheme and runtime changes invalidate restart. Restart from identical chunk boundaries matches bitwise in tested paths. Changed factor history at a short chunk is checked at a `1e-8` field tolerance. [Prepared flow tests](../../tests/test_prepared_cylinder_flow.py) · [FEniCSx DFG example](https://jsdokken.com/dolfinx-tutorial/chapter2/ns_code2.html) · [Projection analysis for open boundaries](https://www.math.purdue.edu/~shen7/pub/open_bc.pdf)

## Graph development

The Torch graph is a supervised momentum closure embedded in the coarse FE time integrator. For extrapolated fine FEM velocity `w_f`, let `R` interpolate the fine velocity to coarse P2 nodes and let `P` interpolate coarse P2 test functions to fine P2 nodes. The target is the dual load `PᵀN_f(w_f)−N_c(Rw_f)`, where `N_i` is the FE integral of `(w·∇)w` against velocity tests. The model learns the component with zero net constant-test action. It produces equal and opposite edge contributions. The load has the units of the assembled advective term and is subtracted from the normalized momentum RHS after multiplication by `τ`. The numerical pressure correction and prescribed traces remain part of the rollout. Fine output uses native P2/P1 interpolation from the current coarse state. The manufactured polynomial gave a dual-transfer discrepancy below the declared `1e-12` tolerance.

Training used peak inflows 0.9 and 1.2 m/s and 40 training frames from two short independent fine FEM trajectories. Development used 1.0 and 1.1 m/s, level 4→8, `dt=.01` s, 40 solved times and full fine-grid output. The published identity and two other peak speeds were reserved. The fine BDF2 FEM reference, fine pressure splitting, uncorrected coarse pressure splitting and the corrected coarse arm shared evaluation times. The graph reduced the fine stepping workload, with 1.36–1.40 s online versus 1.60–2.46 s for the accuracy-qualified fine split arm. It raised cost relative to the uncorrected coarse arm. Both learned cases had approximately 1.31% velocity and 0.74% pressure FE RMS errors. Lift drove rejection. The p95 statistic on a two-case cohort is descriptive. Guards stop visibly on invalid predictions or out-of-scope execution. The protocol uses explicit failure on invalid predictions. Long rollout and locked evaluation were left pending after the development rejection. [Development manifest and checkpoint digest](../../../../outputs/flow_acceleration_cpu_20261128/momentum_development_replay/manifest.json) · [Frozen development config](../../configs/experiments/cylinder_momentum_closure.json) · [Learned coarse discretization reference](https://arxiv.org/abs/1808.04930)

## Replay

Set the CPU environment before Python. Replay each command from its pinned revision using a fresh ignored destination. An interrupted numerical run may resume only in its original checkout, output directory, scheme and runtime settings. The resume timer covers that process invocation. The one-hour qualification check requires a complete uninterrupted timing.

```bash
root=/home/mohnish/Projects/PhysGraphNN
py="$root/.fenicsx-env/bin/python"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-flow-mpl.XXXXXX)"
run=$(mktemp -d "$root/outputs/flow_acceleration_replay.XXXXXX")
archive="$root/outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz"

# Source pin 9d880b3
"$py" scripts/qualify_gpu_solver.py prepare --trajectory "$archive" --starts 0 1200 \
  --steps 8 --output "$run/level16_windows"
"$py" scripts/qualify_gpu_solver.py segment --seed "$run/level16_windows/start01200.npz" \
  --backend mumps --output "$run/level16_wake_mumps"

# Source pin 5da66b1, run once per seed fixture
"$py" scripts/benchmark_prepared_flow.py --seed "$run/level16_windows/start01200.npz" \
  --output "$run/prepared_wake"

# Source pin ab1f26e. Development failure returns exit 1.
(cd configs/experiments && sha256sum -c cylinder_momentum_closure.sha256)
"$py" scripts/run_flow_closure.py --config configs/experiments/cylinder_momentum_closure.json \
  --output "$run/momentum_development"

# Source pin 6049ad9 for the active level-32 scalar run. Use --resume for a committed prefix.
taskset -c 4 "$py" scripts/run_prepared_cylinder.py \
  --config configs/experiments/cylinder_oseen_scalar_cpu.json --trajectory 0 \
  --variant ipcs-oseen-scalar --output "$run/scalar_full"

# Verification from the integration checkout
"$py" -m pytest -q -rs
"$py" scripts/mesh_convergence.py --sizes 8 16 32 --output "$run/convergence"
```

The prepared refinement protocol calls for spatial runs at levels 8/16/32 with `dt=.0025` and temporal runs at level 32 with `dt=.01/.005/.0025`. It scores the original published 3% summary and 0.05 s peak-time tolerances, plus 5% finest-pair histories. The independent trajectory must evolve from its own initial projection and cover all 3,200 finest solved times. The independent-score audit includes both FE fields and observables. The original fully coupled protocol retains its own surface/reaction and pointwise independent checks. Its historical resource estimate is 35.5 h local plus 8.8 h independent. [Prepared refinement config](../../configs/qualification/cylinder_oseen_refinement_01.json) · [Original monolithic config](../../configs/experiments/cylinder_flow_fine_streamed.json) · [Monolithic budget](15_fluid_thermal_increment.md)

```bash
# Prepared refinement on its isolated worker
protocol=configs/qualification/cylinder_oseen_refinement_01.json
(cd configs/qualification && sha256sum -c cylinder_oseen_refinement_01.sha256)
levels=(8 16 32 32 32)
steps=(0.0025 0.0025 0.0025 0.01 0.005)
mkdir "$run/refinement"
for i in 0 1 2 3 4; do
  "$py" scripts/run_prepared_cylinder.py --config "$protocol" --trajectory "$i" \
    --variant ipcs-oseen-scalar --output "$run/refinement/level${levels[i]}_dt${steps[i]}"
done

# Independent fine reference and audit
"$py" scripts/run_cylinder_flow.py --linear-backend mumps --level 32 --dt .0025 \
  --final-time 8 --chunk-steps 32 --fenicsx --output "$run/reference"
"$py" scripts/audit_prepared_flow.py --archive "$run/refinement/level32_dt0.0025" \
  --reference "$run/reference/trajectory" --stride 1 --output "$run/reference_audit.json"
"$py" scripts/score_prepared_cylinder.py --config "$protocol" --directory "$run/refinement" \
  --independent-audit "$run/reference_audit.json" --output "$run/prepared_qualification.json"

# Historical monolithic qualification from 9d880b3 on a separately allocated worker
(cd configs/experiments && sha256sum -c cylinder_flow_fine_streamed.sha256)
"$py" scripts/qualify_cylinder_flow.py --config configs/experiments/cylinder_flow_fine_streamed.json \
  --output "$run/monolithic_qualification"
```
