# Manufactured Boussinesq verification

The eight pinned cases passed all 68 checks at clean revision `4ac93f17221cb07180c3fc1c45ca2058a04a21ea`. The implementation evolves P2 velocity, mean-zero P1 kinematic pressure and P1 temperature with a shared backward-Euler step. The independent FEniCSx implementation evolves its own trajectory and aligns the pressure mean before comparison. [Formulation](../boussinesq.md)

The largest coefficient differences over all independent runs were (8.15\times10^{-12}) for velocity, (1.04\times10^{-10}) for pressure, and (1.43\times10^{-12}) for temperature. The largest recorded discrete heat-balance defect was (5.44\times10^{-13}), the momentum-balance defect (1.78\times10^{-13}), and weak-divergence residual (1.74\times10^{-16}). Both prescribed traces were reproduced exactly. Zero buoyancy reproduced the legacy one-way velocity, pressure and temperature histories within (6.66\times10^{-16}), (1.19\times10^{-14}), and (1.43\times10^{-12}), respectively.

## Space refinement

The three runs used `dt=0.00125` and 16 steps. The table gives absolute FEM quadrature errors at the final time.

| Triangles | Velocity L² | Velocity H¹ seminorm | Pressure L² | Temperature L² | Temperature H¹ seminorm |
|---:|---:|---:|---:|---:|---:|
| 32 | .00953590 | .313052 | .0194285 | .0152717 | .213995 |
| 128 | .00134932 | .0838183 | .00240700 | .00396437 | .110125 |
| 512 | .000172046 | .0213631 | .000532651 | .000996313 | .0554820 |
| Finest observed order | 2.971 | 1.972 | 2.176 | 1.992 | .989 |

## Time refinement

The 72-triangle time ladder compares each solution to the `dt=0.000625` solution at the same mesh and final time. Errors are maximum nodal differences.

| dt | Velocity | Pressure | Temperature |
|---:|---:|---:|---:|
| .020 | .000375531 | .00747162 | .000496671 |
| .010 | .000183126 | .00363272 | .000244269 |
| .005 | .0000894388 | .00169936 | .000115388 |
| Observed order, .020 → .010 | 1.036 | 1.040 | 1.024 |

The directional Jacobian regression initially exposed a local index-ordering error in the derivative of the heat residual with respect to velocity. The corrected assembly passes centered finite differences for the full mixed Jacobian. The hydrostatic test verifies the upward buoyancy sign and the pressure gauge. The counterfactual test changes only the heat source and observes the resulting change in velocity.

These results support a separate low-Rayleigh side-heated cavity qualification with a frozen mesh/time schedule and Nusselt and centerline-velocity comparisons. The current evidence is a manufactured verification.

## Reproduction

Run from the thermal research checkout with the verified CPU/FEniCSx environment. Use fresh output destinations.

```bash
ROOT=/home/mohnish/Projects/PhysGraphNN
PY="$ROOT/.fenicsx-env/bin/python"
BASE="$ROOT/.pignn-venv/bin/python"
export PYTHONPATH=src UCX_TLS=self OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d /tmp/physgraph-boussinesq-mpl.XXXXXX)"

"$PY" scripts/run_boussinesq.py --config configs/experiments/boussinesq_manufactured.json \
  --output outputs/boussinesq_manufactured_NEW
"$PY" -m pytest -q -rs
"$BASE" -m pytest -q -rs tests/test_mesh.py tests/test_elliptic.py tests/test_poisson.py tests/test_io.py \
  tests/test_mesh_import.py::test_roundtrip_orientation_materials_and_reference_patch \
  tests/test_mesh_import.py::test_gmsh_noncontiguous_ids_and_tags tests/test_thermal.py tests/test_boussinesq.py
"$PY" scripts/mesh_convergence.py --sizes 8 16 32 --output outputs/boussinesq_scalar_convergence_NEW
(cd outputs/boussinesq_manufactured_NEW && sha256sum --check --quiet SHA256SUMS)
```

The study ran in 18.76 s alongside the software checks with Python 3.12.13, DOLFINx 0.10.0 and PETSc 3.25.6. The study config digest is `7690b491ec02f371a8655c19ef444a698b64f4fd17241150fefe12eebe794d12`. The source fingerprint is `48322390b7c58afac81a15b9fc68f4cbfa65f21cfbbb00e10456738f5a82aee8`. The output under ignored `outputs/boussinesq_manufactured_20261125/` includes per-step balance histories, final fields, full manifest and its verified array/JSON checksums. The digest of `SHA256SUMS` is `44d1a8a583e51fa8895eb3fe9e256e5fd94aad39e0b11c5f7916aeba8abcbdf1`.

The no-Torch and no-FEniCSx base checks returned 51 passed and seven explicit FEniCSx skips. Legacy sine convergence at n=8/16/32 returned relative L² .04221224/.01075142/.00270066 and relative H¹ seminorm .19437753/.09792576/.04905618.

The full CPU/FEniCSx suite returned **626 passed, 10 skipped in 150.60 s**. One skip is the missing-FEniCSx branch, and nine require an explicitly enabled real GPU. The preceding heated-channel archive still verifies all 185 historical checksums.
