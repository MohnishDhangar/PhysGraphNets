# Research implementation sequence

The 16 November directive governs this new work. Historical qualification reports,
thresholds and output directories remain evidence and will not be rewritten.

1. Audit the clean synchronized checkout; establish regression evidence in the
   installed CPU Torch/FEniCSx environment. System Python lacks pytest.
2. Implement independent differentiable P1 weak residuals, exact essential
   constraints, energy/mass norm diagnostics, optional-label graph training,
   three objectives, gradient diagnostics, checkpoint resume and smoke drivers.
3. Verify gradients, variable coefficients, mixed boundaries, orientation,
   permutation, refinement, independent FEM parity and label-free execution.
4. Generalize graph communication and mesh import; declare new instance splits
   and multi-geometry experiments before examining any final test predictions.
5. Run five-seed comparisons/ablations and document every acceptance failure.
6. Resolve cylinder space/time convergence before learned fluid qualification.
7. Profile PIGNN workloads before any acceleration or custom kernels.
8. Complete viewer, packaging, verified bibliography, attribution and manuscript
   after numerical dependencies are satisfied.

All experiments use exclusive new output directories. No dependency was added
for the first increment. Existing optional CPU PyTorch suffices. The user has
explicitly authorized the PIGNN phase; CUDA/Triton remain deferred until profiling.
