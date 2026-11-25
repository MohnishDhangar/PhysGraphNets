# PhysGraphNets

A verified 2D finite-element (FEM) foundation for a physics-informed graph neural PDE solver. Reference solvers and evidence come first; PINN and GNN models are then checked against them. The Python package is `physgraph`, running on CPU in float64.

## How it works

- **FEM reference:** Linear (P1) triangles solve `-div(k grad u) + c u = f` with Dirichlet or mixed boundaries on square, annulus, rectangle-with-cylinder and airfoil-exterior meshes. Stokes and Navier–Stokes use P2/P1 elements.
- **Verification:** Manufactured solutions give relative L2 and H1 errors, and an independent FEniCSx comparison checks matrices, loads and errors.
- **PINN:** A tanh MLP minimizes the strong-form residual with exactly enforced Dirichlet conditions. NumPy and PyTorch backends share checkpoint/resume.
- **GNN:** Each mesh becomes a graph with physical inputs, and FEM solutions serve as training targets.

Analytical solutions are used only for evaluation, never in assembly or training, and neural outputs never replace FEM references.

## Layout

- `src/physgraph/`: meshes, FEM, physics, models, training, evaluation
- `scripts/`: command-line entry points
- `configs/`: experiment and environment files
- `docs/`: formulations and validation records
- `tests/`: pytest suite

## Install

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

Optional: `configs/environments/torch_cpu.txt` (PyTorch) and `configs/environments/fenicsx.yml` (FEniCSx).

## Usage

```bash
python scripts/run_phase1.py --config configs/experiments/poisson_local.json
python scripts/mesh_convergence.py --sizes 8 16 32
python scripts/run_annulus.py --config configs/experiments/annulus_local.json
python scripts/run_pinn.py --config configs/experiments/pinn_local.json
python scripts/compare_fenicsx.py --resolutions 4 8
```

Fluid solvers and graph datasets follow the same pattern:

```bash
python scripts/run_navier_stokes.py --output outputs/navier_stokes
python scripts/generate_graph_dataset.py \
  --config configs/experiments/parametric_square_graph_dataset.json --output outputs/square_graph
```

Each run writes plots, `.npz` fields, `metrics.json` and a provenance `manifest.json` to a fresh folder under `outputs/`.

## Docs

Start with `docs/architecture.md`, then `docs/verification.md` and `docs/pinn.md`. Dated `docs/validation_*.md` files record executed evidence for each milestone.

## Scalar PIGNN results

The CPU FEM reference reproduced approximately second-order L² and first-order H¹ convergence. The scalar PIGNN reached Tier 1 failure characterization. Across three development seeds, the best bounded label-free intervention lowered fine-mesh mean H¹ from 1.821 to 1.679 and passed 0/12 seed–resolution cells. The locked holdout remains sealed. [Measured results and reproduction](docs/validation/03_results.md)

In Round 3, the supervised ceiling passed 6/6 training cells and 0/12 development cells. Expanding the label-free training pool from 10 to 100 identities lowered mean H¹ at n=7 by 15.3%, below the 50% continuation rule. Round 3 ended at Tier 1. [Round 3 decision and evidence](docs/validation/05_round3_decision.md)

The subsequent raw label-free variational-basis model passed all 20 development seed–resolution cells and all reported family and boundary groups. The one-time locked run also passed all 20 seed–resolution cells and all required category and geometry gates. At n=9 mean relative L² was 0.00794 and mean H¹ was 0.06296 over the tested families. [Locked qualification](docs/validation/09_locked_ritz_qualification.md) · [Development results](docs/validation/07_variational_basis.md)

Use `physgraph.inference.ritz.RitzPredictor` for raw scalar CPU inference from a mesh, elliptic problem and checksummed checkpoint. On the fresh matched-accuracy workload, the mean cold time was 32.30 ms for Ritz and 84.28 ms for the existing sparse FEM path. Sparse FEM was faster on the square families and used less process memory. [API, CLI and benchmark details](docs/validation/10_scalar_ritz_cpu_inference.md)
