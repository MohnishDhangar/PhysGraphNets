# Measured transient thermal milestone

The CPU thermal reference passed the predeclared manufactured, independent and heated-channel checks. The 19-case measured study completed at clean revision `7a900b56fd868e7eb630f4060fdea49cbab136c2` and passed all 145 recorded checks in 27 groups. The study took 35.13 s and reached a cumulative process high-water mark of 221,876,224 bytes. The timings were collected alongside software checks on the same machine. They describe this run and are unsuitable for a hardware speed comparison. [Formulation and upstream review](../thermal_transport.md)

The CPU was an AMD Ryzen 5 5600H. The run used one OpenBLAS and one OpenMP thread, Python 3.12.13, NumPy 2.5.4, SciPy 1.18.1, DOLFINx 0.10.0, UFL 2025.2.1 and PETSc 3.25.6. The config SHA-256 is `5cd7d5a18532d0ba033816a60bca00bf0ef2c1aefdb4a7770bf84e28413f7d9c`. The source fingerprint is `a21521cdd6eee0f1770910e0d02b823a1f91187402cdd163508b5fc817723a6e`.

## Manufactured tests

Absolute field errors at the final time. The H¹ seminorm integrates temperature gradients.

| Case | Mesh subdivision or time steps | L² | H¹ seminorm |
|---|---|---:|---:|
| Diffusion | 8 | 0.015685 | 0.391641 |
| Diffusion | 16 | 0.003934 | 0.197151 |
| Diffusion | 32 | 0.000952 | 0.098744 |
| Prescribed advection | 8 | 0.015680 | 0.391747 |
| Prescribed advection | 16 | 0.003932 | 0.197165 |
| Prescribed advection | 32 | 0.000952 | 0.098745 |
| Spatially constant transient on the fixed 512-triangle mesh | 4 | 0.025001 | 2.37e-14 |
| Spatially constant transient on the fixed 512-triangle mesh | 8 | 0.012398 | 2.00e-14 |
| Spatially constant transient on the fixed 512-triangle mesh | 16 | 0.006173 | 2.33e-14 |
| Nonzero mixed conductive flux patch | 8 | 1.67e-15 | 2.32e-14 |

The successive spatial rates were 1.995/2.046 in L² and 0.990/0.998 in H¹ for both transient manufactured diffusion and advection. The temporal rates were 1.012/1.006. The insulated constant-state and mixed-boundary sign regressions passed. Prescribed temperatures were exact in all measured solves. Maximum absolute heat-balance defect was 2.73e-11 W/m. Across every stored comparison step, the largest independent FEniCSx differences were 3.35e-12 K at a node, 4.23e-12 W/m for gradient or advective flux by boundary tag and 8.72e-12 W/m for the total conductive Dirichlet reaction.

## Heated channel

The horizon is 0.2 s. Fine space, intermediate space and coarse space use 1024/256/64 triangles with temperature DOFs 561/153/45 and total velocity component DOFs 4290/1122/306 in the numerical arm. Prescribed velocity has no algebraic flow DOFs. The complete geometrical, timing and reference results are in the manifest and per-run JSON. The table reports the actual minimum over the trajectory and the top-wall quantities at the final time. Negative outward heat is heat entering the domain.

| Velocity | Triangles | dt (s) | Minimum T (K) | Maximum cell Pe | Reaction (W/m) | Gradient flux (W/m) |
|---|---:|---:|---:|---:|---:|---:|
| Prescribed | 64 | .00625 | 299.24238 | 1.484 | −5.84940 | −3.23473 |
| Prescribed | 256 | .00625 | 299.72557 | .742 | −5.95496 | −4.46885 |
| Prescribed | 1024 | .00625 | 299.95585 | .371 | −5.98554 | −5.22196 |
| Numerical | 64 | .00625 | 299.24238 | 1.484 | −5.84940 | −3.23473 |
| Numerical | 256 | .00625 | 299.72557 | .742 | −5.95496 | −4.46885 |
| Numerical | 1024 | .00625 | 299.95585 | .371 | −5.98554 | −5.22196 |
| Numerical | 1024 | .01250 | 299.99976 | .371 | −6.00357 | −5.22873 |
| Numerical | 1024 | .02500 | 300.00000 | .371 | −6.04283 | −5.24407 |
| Numerical with SUPG | 64 | .00625 | 299.24344 | 1.484 | −5.84923 | −3.23368 |

The finest numerical space run took 5.32 s for velocity preparation and integration, 0.023 s for thermal setup and 0.144 s to advance temperature. Its temperature maximum was 306.66667 K. Its extrapolation-free velocity sampling followed the original solved time grid. On this run the maximum velocity difference against the parabolic analytical flow was 8.42e-8 m/s, the maximum final kinematic pressure error was 4.12e-6 m²/s² and the maximum weak-divergence residual was 7.78e-17.

| Numerical channel refinement | Max L² discrepancy (K m) | Max H¹ discrepancy (K) | Max near-wall L² (K m) | Max top reaction change (W/m) |
|---|---:|---:|---:|---:|
| 64 → 256 triangles | .42141 | 7.03150 | .29915 | 4.77178 |
| 256 → 1024 triangles | .12959 | 4.23981 | .12629 | 1.90568 |
| .025 → .0125 s on 1024 triangles | .02543 | .33913 | .01997 | .05096 |
| .0125 → .00625 s on 1024 triangles | .01493 | .24246 | .01258 | .02156 |
| Plain 64 → fine 1024 | .49178 | 7.86133 | .38602 | 6.67746 |
| SUPG 64 → fine 1024 | .49175 | 7.86152 | .38604 | 6.67765 |

These are maxima over shared solved timestamps. The near-wall strip is the outer 12.5% of the channel height from either wall by fine-cell centroid. Direct coarse-versus-fine integration and nodal transfer agree to roundoff on this nested mesh family. The maximum error in the transferred prescribed trace was 5.68e-14 K. The prescribed-velocity spatial discrepancies agree with the corresponding numerical-velocity discrepancies to the displayed precision. The SUPG arm changed the worst coarse undershoot by only 0.00105 K. Refining the mesh reduced it from 0.758 K to 0.044 K at the same timestep.

The coarse channel shows a significant early-time heat-flux discrepancy. The final fine gradient estimate still differs from the fine reaction by 0.764 W/m, so strong claims about local wall gradients need further boundary-layer resolution. The tested results support moving to a manufactured coupled Boussinesq case and a separately gated low-Rayleigh cavity reference. The short cylinder smoke passed discrete and independent checks and left the published wake benchmark unassessed.

## Reproduction and artifacts

Run from the thermal checkout. All output names should be fresh.

```bash
ROOT=/home/mohnish/Projects/PhysGraphNN
PY="$ROOT/.fenicsx-env/bin/python"
BASE="$ROOT/.pignn-venv/bin/python"
export PYTHONPATH=src UCX_TLS=self OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-thermal-mpl.XXXXXX)"

"$PY" scripts/run_thermal.py --pilot --config configs/experiments/thermal_channel_pilot.json \
  --output outputs/thermal_pilot_NEW
"$PY" scripts/run_thermal.py --config configs/experiments/thermal_channel_study.json \
  --output outputs/thermal_channel_NEW
"$PY" -m pytest -q -rs
"$BASE" -m pytest -q -rs tests/test_mesh.py tests/test_elliptic.py tests/test_poisson.py tests/test_io.py \
  tests/test_mesh_import.py::test_roundtrip_orientation_materials_and_reference_patch \
  tests/test_mesh_import.py::test_gmsh_noncontiguous_ids_and_tags tests/test_thermal.py
"$PY" scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/thermal_scalar_convergence_NEW
"$PY" scripts/check_cylinder_flow.py --output outputs/thermal_cylinder_smoke_NEW --fenicsx
(cd outputs/thermal_channel_NEW && sha256sum --check --quiet SHA256SUMS)
```

The final run resides under ignored `outputs/thermal_channel_final_20261125/`, including the manifest, run CSV, per-step histories, checksummed binary fixtures and figure. The coarse and fine viewer fixtures are `numerical_space_4/trajectory` and `numerical_space_16/trajectory`. Native-basis readback differed by at most 5.68e-14 K in temperature, 5.55e-17 m/s in velocity and 2.22e-16 m²/s² in pressure. Pressure time readback was exact and begins at the first solved time. All 185 entries in `SHA256SUMS` verified. Its own SHA-256 is `f750e1cec87c7966dc0fa7653fc0102d68eaa2c0db8bb1d622349d785777aca3`. The earlier pilot and first production attempt are retained. The first production attempt completed the solves but aborted at summary generation because the H¹ metric key was wrong. The corrected code reran the full frozen protocol.

## Software verification

At the measured revision, the full CPU/FEniCSx suite returned **620 passed and 10 skipped in 144.37 s**. The skips were one missing-FEniCSx fallback exercised in the other environment and nine explicit real-GPU checks. The no-Torch and no-FEniCSx environment passed **46 checks** with six independent-FEniCSx cases skipped. The stand-alone final rerun of the 16 thermal tests plus the flow-stream/resume test returned **17 passed**. An earlier concurrent test attempt recorded a flow archive source-change failure when its original and resumed commands straddled a source commit. The entire final suite and the focused rerun completed with the source held fixed.

The legacy sine convergence demo returned relative L² **.04221224/.01075142/.00270066** and relative H¹ seminorm **.19437753/.09792576/.04905618** at n=8/16/32. The short cylinder smoke passed its independent and discrete checks. It took 0.60 s for the local solve and 1.03 s for independent comparison on the recorded run. The scalar and DFG source, gates, and prior worktrees were preserved.
