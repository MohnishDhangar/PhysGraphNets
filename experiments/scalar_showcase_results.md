# Scalar showcase experiment index

| Experiment | Expected result | Observed result |
| --- | --- | --- |
| E0 discrete checks | Affine patches recover independent FEM | All five families passed |
| E1 nodal optimizers | Mass residual is harder to optimize on finer meshes | At n=7 annulus CG reached the L² target in 81 mass iterations and 9 potential iterations |
| E2 nested fitting ladder | Shared fitting deteriorates as diversity increases | Mean train H¹ rose from 0.13 to 1.05 at epoch 100 from one to 100 instances |
| E3 boundary and spectrum | Failure has geometry-specific spatial structure | Median low-mode error power 90.8%. Neumann-neighbor RMS exceeded interior on median mixed cases |
| E4 graph diameter | Longer mesh paths correlate with error | Historical H¹ rank correlation with diameter 0.441 |
| E5 checkpoint score | Poor residual ordering could explain a bad checkpoint | Pooled H¹ rank correlation 0.917 across nine measured checkpoints |
| E6 gradient scale | Cases compete for shared updates | Norm spread reached 519×; 8–10 of 20 case gradients opposed the joint gradient |
| H1 longer fixed-rate Adam | Halve n=7 H¹ without worsening n=3 | 3.1% improvement. Advance criterion failed |
| H2 fixed initial weights | Halve n=7 H¹ without worsening n=3 | 7.8% improvement. Advance criterion failed |

See the [diagnostic report](../docs/validation/02_diagnosis.md), [final results](../docs/validation/03_results.md), and [frozen protocol](scalar_showcase_protocol.json).
