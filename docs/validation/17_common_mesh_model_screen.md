# Common-mesh screen for learned flow acceleration

The screen compares time to accepted P2 velocity and P1 pressure output. It uses one held-out triangulated DFG cylinder with startup and developed-wake windows. All arms return eight frames per window at 0.02 s spacing on the same level-8 finite-element space. The fine numerical arms evolve every 0.005 s. The coarse arms evolve on level 4 at 0.02 s and reconstruct the requested fine fields. Startup begins at the prescribed zero state. The wake window starts at 6 s using the matching archived history. The benchmark measures replay from that state. This scope is suitable for screening and does not certify cold integration through an entire wake.

Training uses two different cylinder geometries and peak velocities. Each training case starts from zero and evolves on both levels. P2/P1 training fields use the prepared Oseen solver. Independently archived monolithic BDF2 supplies all test reference fields. The graph models are small local adaptations using the installed CPU Torch environment. The direct graph applies edge messages to a velocity and pressure increment. The physics-encoded variant adds a graph Laplacian and applies a two-stage update. The coarse-conditioned variant corrects interpolated coarse numerical states. Each trajectory enforces the current prescribed trace and keeps pressure in P1. The direct models use their own previous predictions during evaluation. Model fitting uses adjacent physical samples and a fixed seed and epoch budget.

The controls are monolithic BDF2, scalar Oseen on the fine mesh, native FE interpolation of the coarse solution, and persistence with current prescribed boundaries. Every arm validates boundary values, net flux, and weak divergence and writes a native full-field archive. Independent scoring uses consistent FE L² norms and common conormal forces. The drag, lift and signed pressure-difference history checks use the fixed DFG scales. Speed ranking requires all accuracy checks in both windows. A learned arm advances only if it passes those gates and reaches 2× median online speedup in each window against the fastest accuracy-qualified numerical arm. The timer includes setup, checkpoint loading, rollout, diagnostics, reconstruction and output. Reference comparison and offline model fitting are measured separately. [Checksummed protocol](../../configs/experiments/flow_model_screen.json)

## Measured CPU results

The graph screen completed 28 attempts at `e149bbb`. The numerical follow-up completed 12 attempts at `0d628c5`. Both used one requested CPU thread. The entries below are medians of two attempts per window. The repeated BDF2 and Oseen times come from the numerical follow-up. The other entries come from the original screen. Each preserves every raw row.

| Arm | Startup | Wake | Both windows pass |
| --- | ---: | ---: | --- |
| Fine Oseen with velocity projection | 1.93 s | 2.44 s | Yes |
| Fine monolithic BDF2 | 10.65 s | 24.13 s | Yes |
| Fine Oseen | 1.59 s | 2.09 s | No |
| Coarse Oseen plus native interpolation | 0.93 s | 0.95 s | No |
| Persistence | 0.51 s | 0.55 s | No |
| MeshGraphNets-style direct graph | 0.99 s | 1.03 s | No |
| PhyMPGN-style graph with two-stage integration | 1.61 s | 1.62 s | No |
| CFD-GCN-style coarse solve plus reconstruction | 1.45 s | 1.45 s | No |

The direct graph was the quickest learned arm. It reached 48.0% relative FE velocity error and 96.9% pressure error in startup and 91.1% fixed-scale lift-history error in the wake. The two-stage graph had similar errors and a higher runtime. The coarse graph reduced wake lift error from 52.6% to 51.2% and increased wake weak-divergence error. It also made startup velocity worse than native coarse interpolation. All learned arms failed the accuracy gate. The training budgets were 31.4, 76.0 and 42.7 s after 40.5 s of offline trajectory generation. Two repeats and one held-out geometry establish a bounded screen. [Graph benchmark](../../../../outputs/flow_acceleration_cpu_20261128/model_screen.j0xyWa/benchmark/manifest.json)

A separate wake diagnosis identified error present before reconstruction. At 6 s, the lifted independently evolved coarse velocity differed from the reference by 36.7% in FE L². Restricting the exact fine velocity to coarse and lifting it back gave 1.0%. After reinitializing a diagnostic with the two restricted fine velocity states, the native coarse replay had 2.82% velocity and 3.11% pressure FE error, but the signed pressure-difference history still missed by 25.7% of the fixed scale. Applying the learned decoder to this diagnostic worsened the velocity error to 39.4%. This calculation uses fine reference history at initialization and has no speed ranking. It isolates the need to improve coarse evolution and maintain pressure observables. [Seed diagnosis](../../../../outputs/flow_acceleration_cpu_20261128/model_screen_seed_diagnostic.pihk9wn5/manifest.json)

The numerical follow-up reused the fine Oseen method and added a mass-orthogonal projection to each requested velocity output. Write `Bv = -∫q div(v)`. On free velocity DOFs the correction solves `M_ff δv + B_fᵀ λ = 0` and `B_f δv = -Bv`, with zero correction on the prescribed trace. The open outlet supplies free boundary DOFs. The saddle factorization is prepared once, and setup, per-frame projection and the true divergence check count toward runtime. Native P1 pressure and internal Oseen histories are used unchanged by the output projection. The unprojected wake exceeded the screen's weak-divergence limit of 0.02 at 0.0239. The projected version reduced the maximum to `5.45e-15` and kept worst field RMS errors at 0.082% velocity and 0.159% pressure. It was **5.51× faster at startup and 9.89× faster in the wake** than the matched monolithic BDF2 control. [Numerical follow-up](../../../../outputs/flow_acceleration_cpu_20261128/model_screen_projection.wGUlQr/benchmark/manifest.json)

## Applicability of the published implementations

| Implementation | Common-case evidence or dependency |
| --- | --- |
| MeshGraphNets | The upstream demo supplies training and evaluation for its CylinderFlow dataset. Its released output contract is velocity rollout. The local edge-message arm adds native pressure and the common boundary and force checks. NVIDIA also publishes its own pretrained velocity-and-pressure variant for the parameterized vortex-shedding data. The official recipe uses the NGC model download and its own inference stack. A stock-weight result belongs in a separately identified comparison with its data, timestep and boundary conventions declared. [DeepMind demo](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) · [NVIDIA checkpoint](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/modulus_ns_meshgraphnet) |
| PhyMPGN | The published cylinder uses symmetric upper and lower walls and a different Reynolds-number range. Its graph Laplacian and numerical integrator motivate the local two-stage arm. Upstream reproduction uses its own dataset and trained weights. [Source and training recipe](https://github.com/intell-sci-comput/PhyMPGN) · [Published case](https://proceedings.iclr.cc/paper_files/paper/2025/file/b83fae17d73b079b1b98ab200276db9f-Paper-Conference.pdf) |
| CFD-GCN | Its SU2 run solves a steady compressible airfoil case. The coarse-solve reconstruction arm tests its computational pattern on our transient incompressible mesh. [Upstream model](https://github.com/locuslab/cfd-gcn/blob/master/models.py) · [Physical problem and timing](https://proceedings.mlr.press/v119/de-avila-belbute-peres20a/de-avila-belbute-peres20a.pdf) |
| Classical PINN and GraphGalerkin | The reviewed PINNs optimize scalar equations per case. The GraphGalerkin stenosis example optimizes a steady mixed FE residual for the supplied geometry. A transient weak-form adaptation needs its own matched forward solve and must include request-time optimization. [PINN timing implementation](https://github.com/TamaraGrossmann/FEM-vs-PINNs/blob/main/PINN_codes/2D_Poisson.py) · [GraphGalerkin example](https://github.com/Jianxun-Wang/graphGalerkin/blob/main/demo2/main_ste.py) |
| JAX-CFD and Kim et al. closure | JAX-CFD's released learned turbulence models use periodic structured grids. Kim et al. train a closure through an unstructured FEM rollout and report geometry transfers for separated turbulent flow. The screen uses an incompressible tagged-wall mesh and evaluates forces, which requires a new closure fit and the corresponding coarse solver. [JAX-CFD](https://github.com/google/jax-cfd) · [Unstructured differentiable closure](https://arxiv.org/html/2307.13533) |
| Multiscale models and GINO | The published multiscale graph results motivate hierarchical messaging. GINO's reviewed timed output is steady surface drag for a family of 3D bodies. A common-mesh adaptation needs a transient velocity and pressure contract and training labels. [MultiScale MeshGraphNets](https://arxiv.org/abs/2210.00612) · [GINO](https://arxiv.org/abs/2309.00583) |
| HINTS, learned AMG, NOWS, NeuralIF and PINO | The inspected releases target different operators or PDEs. A linear-acceleration comparison should rerun the same assembled velocity or pressure system at a common true residual, then measure the savings in the whole flow trajectory. An operator-surrogate comparison needs trajectory labels and the common field and observables gate. [HINTS PETSc example](https://github.com/kopanicakova/HINTS_precond/blob/main/HINTS_petsc/example/hints_test_HINTSgmg_sampled_k.py) · [Learned AMG](https://proceedings.mlr.press/v119/luz20a.html) · [NOWS](https://arxiv.org/html/2511.02481v1) · [NeuralIF](https://arxiv.org/abs/2305.16368) · [PINO](https://github.com/neuraloperator/physics_informed) |

## Verification

The complete CPU suite at `0d628c5` passed 667 tests with 10 expected skips. The skips cover nine explicit GPU tests and one deliberately absent-dependency check. The six focused screen checks passed. The focused base environment without Torch ran two numerical tests and skipped the four Torch checks. The sine mesh convergence demo passed at 8, 16 and 32. [Full tests](../../../../outputs/flow_acceleration_cpu_20261128/model_screen_projection.wGUlQr/pytest.log) · [Base CPU tests](../../../../outputs/flow_acceleration_cpu_20261128/model_screen_projection.wGUlQr/pytest_basic.log) · [Mesh convergence](../../../../outputs/flow_acceleration_cpu_20261128/model_screen_projection.wGUlQr/convergence/convergence_manifest.json)

## Replay

Run from a clean checkout with a fresh ignored output destination. The manifest records the exact code revision, CPU configuration, train pair digests, reference digests, training time, state dictionaries and all attempts. The first pinned attempt failed during generation with a stale Oseen factor. The current trial refreshes every 0.08 s of physical time and records any procedural failure. [Original failed attempt](../../../../outputs/flow_acceleration_cpu_20261128/model_screen.1CFXDS/benchmark.log)

```bash
root=/home/mohnish/Projects/PhysGraphNN
py="$root/.fenicsx-env/bin/python"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self
run=$(mktemp -d "$root/outputs/flow_model_screen.XXXXXX")
(cd configs/experiments && sha256sum -c flow_model_screen.sha256)
"$py" scripts/run_flow_model_screen.py \
  --config configs/experiments/flow_model_screen.json \
  --archive-root "$root/outputs/cylinder_full_qualification_20261112" \
  --output "$run/benchmark"

"$py" scripts/run_flow_model_screen.py --numerical-followup \
  --config configs/experiments/flow_model_screen.json \
  --archive-root "$root/outputs/cylinder_full_qualification_20261112" \
  --output "$run/numerical_followup"
```
