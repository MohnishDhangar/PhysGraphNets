# Measured side-heated cavity qualification

**PASS** for the de Vahl Davis unit-square cavity at Ra=1,000 and Pr=0.71. All five trajectories completed and 78/78 checks passed. The run at clean revision `a3cf7eac19323c72cd809e5546ba8bf1055c1a0d` used Python 3.12.13, DOLFINx 0.10.0, PETSc 3.25.6, and one OpenMP/OpenBLAS thread. Wall time was 351.60 s with peak process RSS 262.9 MiB. The software suite overlapped part of the run. [Frozen protocol and formulation](../side_heated_cavity.md)

## Published quantities

| Quantity | Published | Finest CPU | Absolute or relative error |
|---|---:|---:|---:|
| Horizontal centerline maximum | 3.649 | 3.652249 | 0.089% |
| Horizontal peak vertical coordinate | 0.813 | 0.813645 | 0.000645 |
| Vertical centerline maximum | 3.697 | 3.700186 | 0.086% |
| Vertical peak horizontal coordinate | 0.178 | 0.178526 | 0.000526 |
| Domain Nu | 1.118 | 1.117686 | 0.028% |
| Midplane Nu | 1.118 | 1.119516 | 0.136% |
| Hot-wall gradient Nu | 1.117 | 1.104894 | 1.084% |
| Cold-wall gradient Nu | 1.117 | 1.104894 | 1.084% |
| Hot-wall reaction Nu | 1.117 | 1.117687 | 0.061% |
| Cold-wall reaction Nu | 1.117 | 1.117687 | 0.061% |

Published values come from de Vahl Davis Table V. The cold-wall reference uses the same magnitude as the hot wall by steady heat balance. [Original benchmark](https://doi.org/10.1002/fld.1650030305)

## Mesh and timestep checks

| Trajectory | Triangles | dt | Raw hot-wall Nu | Hot-wall reaction Nu | Max terminal velocity rate | Max terminal temperature rate |
|---|---:|---:|---:|---:|---:|---:|
| space_8 | 128 | 0.0500 | 1.059258 | 1.115708 | 8.673e-05 | 8.217e-06 |
| space_16 | 512 | 0.0500 | 1.091116 | 1.117355 | 9.582e-05 | 7.840e-06 |
| space_32 | 2048 | 0.0500 | 1.104893 | 1.117686 | 9.803e-05 | 7.809e-06 |
| time_32 | 2048 | 0.0250 | 1.104894 | 1.117687 | 3.036e-06 | 1.231e-07 |
| time_64 | 2048 | 0.0125 | 1.104894 | 1.117687 | 7.687e-08 | 4.734e-09 |

- space_8 to space_16 changed raw hot-wall Nu by 2.852% of the published value.
- space_16 to space_32 changed raw hot-wall Nu by 1.233% of the published value.
- space_32 to time_32 gave maximum shared-time FE L² differences 0.211499 in velocity and 0.004659 in temperature.
- time_32 to time_64 gave maximum shared-time FE L² differences 0.141167 in velocity and 0.002984 in temperature.

## Independent comparison and discrete balances

The finest trajectory used 64 backward-Euler steps with an independent UFL/SNES solution at every solved time. Maximum coefficient differences across that trajectory were 1.301e-12 in velocity, 1.083e-10 in pressure, and 4.757e-13 in temperature. The largest discrete heat imbalance was 9.428e-14, momentum imbalance 2.116e-13, and weak-divergence residual 3.341e-16. The largest prescribed nodal error was 0.000e+00.

The initial focused cavity test exposed a zero-form issue in the independent initial projection. Representing the zero field as a domain-bound FEniCSx constant retains the mixed test space in the assembled right-hand side. The zero-Rayleigh conduction control and active FEniCSx regression passed with the corrected reference.

## Reproduction and artifacts

Run from the cavity research checkout with fresh output destinations.

```bash
ROOT=/home/mohnish/Projects/PhysGraphNN
PY="$ROOT/.fenicsx-env/bin/python"
BASE="$ROOT/.pignn-venv/bin/python"
export PYTHONPATH=src UCX_TLS=self OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-cavity-mpl.XXXXXX)"

"$PY" scripts/run_cavity.py --config configs/experiments/cavity_ra1000.json --output outputs/cavity_ra1000_NEW
"$PY" -m pytest -q -rs
"$BASE" -m pytest -q -rs tests/test_mesh.py tests/test_elliptic.py tests/test_poisson.py tests/test_io.py \
  tests/test_mesh_import.py::test_roundtrip_orientation_materials_and_reference_patch \
  tests/test_mesh_import.py::test_gmsh_noncontiguous_ids_and_tags \
  tests/test_thermal.py tests/test_boussinesq.py tests/test_cavity.py
"$PY" scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/cavity_scalar_convergence_NEW
(cd outputs/cavity_ra1000_NEW && sha256sum -c --quiet SHA256SUMS)
```

The full suite returned **633 passed, 10 expected skips** (nine explicit real-GPU checks and one missing-FEniCSx branch).
The base run returned **57 passed, 8 optional FEniCSx skips**. At n=8/16/32 the legacy sine demo returned relative L²
.04221224/.01075142/.00270066 and H¹ .19437753/.09792576/.04905618.

The study output is under ignored `outputs/cavity_ra1000_20261125/`. It includes metrics, per-step budgets, shape-preserving P2 and P1 trajectories, and the summary figure. Config SHA-256 is `fb0f0e2a5d01ad9be152044a54844490bf0a2b816c5eeea1bed6ce5aecd1b1b3`, source fingerprint is `52e5989a92566d7fbbdfbcd3dd89afc0bac465d70a63437e167053e23b424acf` and the archive checksum index digest is `243c7da2a89e03941f29eeaa84ecda3f840d013a2f61a9cd0387bfc794e32285`.

The qualification applies to the specified low-Rayleigh case. The remaining gap between gradient and reaction Nu quantifies the sensitivity of wall-gradient recovery on the finest mesh.

All 17 indexed files passed checksum verification. The finest trajectory retained 65 P2 velocity states and 64 physical pressure states at their actual times. A native-basis velocity probe in the first triangle agreed with the direct P2 centroid formula to 2.17e-19.
