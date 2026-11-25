# Publication readiness

Status: PENDING. The new scalar weak-form implementation is not a novelty claim.
Gao et al. already developed physics-informed graph Galerkin networks using
variational PDE structure: [primary preprint](https://arxiv.org/abs/2107.12146),
[publisher record](https://doi.org/10.1016/j.cma.2021.114502).
MeshGraphNets already uses encoder/processor/decoder mesh graph models:
[ICLR paper](https://openreview.net/pdf?id=roNqYL0_XP).
These records were checked online on 16 November 2026. `references.bib` now
records all seven requested works against primary records. A full contribution-level
comparison remains pending. Zhang's journal and arXiv author lists differ; the
bibliography explicitly cites the verified arXiv v3 rather than mixing records.
Combining these ingredients alone does not establish a new research contribution.

Further verified primary records:

- [Raissi et al.](https://www.sciencedirect.com/science/article/pii/S0021999118307125):
  PDE-constrained neural approximation and forward/inverse inference.
- [Zhang et al., preprint v3](https://arxiv.org/abs/2405.20000v3):
  graph models with finite-difference operators, distinct from P1 weak assembly.
- [Würth et al.](https://arxiv.org/abs/2402.10681):
  unsupervised mesh graph finite-element models for nonlinear/transient problems.
- [Kovachki et al.](https://jmlr.org/papers/v24/21-1524.html):
  function-space operator learning and discretization-invariant parametrizations.
- [Li et al.](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4b21cf96d4cf612f239a6c322b10c8fe-Abstract.html):
  multilevel graph communication for nonlocal parametric PDE solution operators.

These summaries describe scope; they are not an exhaustive methodological or
experimental comparison. Sharing parameters across meshes alone does not prove
the present implementation generalizes across meshes.

Outstanding evidence includes new geometry/parameter holdouts, five-seed
comparison with all baselines, normalization and communication ablations,
mesh-resolution sensitivity, label efficiency and comparable-accuracy cost.
The 16-instance qualified square holdout is historical and cannot be reused as
a fresh final test set. The failed cylinder gate remains failed.

No root license selection or redistribution permission is inferred. Bundled
PDFs and third-party videos require an origin/license audit before release.
Authorship, software ownership and redistribution rights need factual evidence.
No publication, artifact upload or public readiness promotion is authorized by
implementation success alone. Manuscript results must come from actual archived
runs and retain all seed failures. The final project audit is due at completion;
this increment does not claim completion of Gates B–G.
