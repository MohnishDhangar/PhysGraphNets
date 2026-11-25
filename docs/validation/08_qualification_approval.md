# Approval packet for scalar Ritz qualification

The exact candidate was approved by digest and frozen without changing its bytes. [Locked qualification results](09_locked_ritz_qualification.md)

| Item | Value |
| --- | --- |
| Candidate SHA-256 | `cfaa145f40614ab459fc9b98ff31513d9d41c57acc8e01c953310c3996d73beb` |
| Model | Raw L0 Ritz operator with the compact square dictionary |
| Cases | 20 new physical identities, four in each of five known mesh families |
| Query resolutions | 3 and 5 trained, 7 and 9 finer |
| Seeds | 0, 1, 2, 3 and 4 |
| Evaluation grid | 80 distinct meshes and 400 case–seed–resolution predictions |
| Selection | Minimum mean normalized weak potential increment on the existing native development grid, earliest tie |
| Inference | Fixed n=5 observation for square and graded square. Query mesh observation for the other families. |
| Change approval | Any edit to the approved protocol requires a new checksum and renewed approval. |

[Exact protocol JSON](../../configs/qualification/ritz_scalar_proposal_01.json)

## Case allocation

All inputs come from the first four seeded draws per mesh family, with the transformations below fixed by case role. Generator seed is 79153901. The candidate records every physical specification, boundary mode and canonical identity. The case allocation used specifications and mesh metadata only.

| Category | Count | What it tests |
| --- | ---: | --- |
| New identity | 5 | One in-distribution problem per mesh family |
| Mixed-data amplitude shift | 5 | One mixed problem per mesh family with the manufactured data scaled by 1.30. Dirichlet trace, conormal and forcing scale together at fixed coefficients and geometry. |
| Coefficient and forcing shift | 5 | One per mesh family. New reaction and forcing-related amplitudes outside the baseline generator ranges, with diffusion also perturbed. |
| Geometry shift | 3 | Annulus inner radius 0.63, cylinder radius 0.375, and airfoil thickness 0.151. Each is outside its baseline training generator range. |
| Mesh grading shift | 1 | Square grading 1.92, compared with baseline range 1.15–1.70 |
| Combined shift | 1 | Uniform square with changed forcing, coefficients and solution offset under mixed data |

The cohort contains ten all-Dirichlet and ten mixed problems and exercises all seven supported boundary modes. The geometry category pools three domains. The singleton shift categories give evidence for the particular case. Each identity keeps the same split at every resolution. An unseen-family claim remains outside this protocol.

## Gates and advancement

Keep the existing mean/max relative FEM limits of **0.05/0.10 for L²** and **0.20/0.40 for the H¹ seminorm**, with maximum prescribed Dirichlet error **1e-12**. Apply the existing evaluator's overall, per-seed, per-resolution, paired seed–resolution, predeclared category and canonical geometry gates. Canonical square includes graded and ungraded cases. The five mesh families and exact boundary modes are additional reported subgroups. Every seed–resolution–case row must occur exactly once and contain finite metrics. Class-C numerical comparators, if separately authorized, are excluded from raw eligibility.

After approval, freeze the protocol before final training. Use the checksummed 100-train/20-development pool and the compact Ritz fit with seeds 0–4. Reproduce checkpoint selection on the unchanged development grid. Replay the selected checkpoints with the approved observation policy and confirm all 20 development seed–resolution cells pass. Freeze the source fingerprint, exact final config, protocol digest, selection record and all five checkpoint hashes before a one-time evaluation. The evaluator adapter must first reproduce the development acceptance and fail-closed checks on development or synthetic fixtures. A failed advancement check leaves qualification pending, and a completed holdout failure becomes historical evidence.

## Preflight

The metadata-only preflight enumerated all 80 meshes. It found positive CCW triangle areas, a nonempty free set on every mesh, boundary partitions matching the prescribed modes, and a known trained transform for every family and boundary combination. Meshes had 16–2,880 nodes and 4–2,592 free DOFs. The audit found zero overlaps with **189 historical canonical identities**, collected from **174 input specification records**, including the three protected protocols and the wider-data development cohort. The normalized shape check found no same-profile aliases after ignoring geometry grading, constant offsets, amplitude scale and boundary tag where applicable. The archived results, FEM labels and predictions were outside this preflight.

The approval packet was built from clean revision `74d29f6`. Its machine-readable preflight and deterministic generator are archived under `outputs/scalar_qualification_proposal.KlE4JP`. The earlier 25 November holdout remains sealed.
