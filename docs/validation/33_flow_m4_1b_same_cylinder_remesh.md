# M4-1B. Same-cylinder remesh preflight

Both level-16 remeshes were generated and passed the mesh gate.
Independent nonlinear native references are required before cold
qualification. Reference generation, paired timings and comparative
physics remain pending. The two meshes share the original DFG
physical case and boundary polygon.

| Mesh | Seed | Interior distribution | P2 velocity DOFs | P1 pressure DOFs | Minimum signed area, m² | Minimum angle |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| R1 | 41041 | Approximately uniform | 59,888 | 7,651 | 4.6823e-6 | 3.430° |
| R2 | 41042 | Cylinder rings and wake grading | 59,888 | 7,651 | 2.4541e-6 | 3.671° |

Both have 14,642 positively oriented cells, one hole, and the
original exterior facet coordinates, tags and outward normals.
Their minimum scaled qualities are 0.1034 and 0.1107. The combined
67,539 DOFs match the original level-16 budget.

The R1 mesh SHA-256 is
`e7d6ff6ec89725a0aad94e1d2304b4f969ffc248e34cebfe81fc03ae3408a0ff`.
The R2 mesh SHA-256 is
`5e332c8e72624ce5fd103fa1754f6ed54aced51b1ab032e1adfd845a765c1adf`.
The mesh regression checks independent hashes, orientation, topology,
facet tags and normals, and DOF budgets.

The protocol freezes Nstar → N1 followed by N1 → Nstar on each
mesh at 5 ms through 6.16 s and preserves the original output
schedule. Archived reference and force-quadrature validation will
use each remesh's own native layout, pressure and reactions. The
original mesh reference is tied to its different P2/P1 coefficient
space. Accuracy, KSP conditioning, RSS and the descriptive
1.44–1.76× similarity range require new measured pairs. The
geometry-transfer gate remains unmeasured.

The original level-16 independent reference took 8,986 s through
8 s. Scaling it by step count gives a rough 1.9 h planning estimate
per remesh through 6.16 s. Mesh-dependent solver work and memory
can change that estimate. Native fields, reactions and restart
states in 32-step chunks require an estimated 1.41 GiB per remesh
with the 15% disk margin, plus the free-space reserve and retained
attempts. The reference launches and the two cold pair campaigns
need separate written allocations. This preflight consumed zero
reference or cold worker seconds.

[R1 preflight](../../outputs/m4-remesh-R1/manifest.json) ·
[R2 preflight](../../outputs/m4-remesh-R2/manifest.json) ·
[Original, R1 and R2 mesh detail](../../outputs/m4-figures/same_cylinder_remeshes.png)
