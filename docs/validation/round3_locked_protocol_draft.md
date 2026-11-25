# Draft protocol for a future locked scalar evaluation

Status: proposal for approval before any final training. This document lists exclusions and test roles. Case identities, random draws, fixture metadata and checksums remain to be set by an independent freeze. The existing 25 November locked set stays sealed. Its airfoils can establish new physical identities within the airfoil family for this development cohort.

Plan paired cohorts so the effect of each predeclared shift can be measured.

| Cohort | What it must hold out |
| --- | --- |
| New instances at trained resolutions | Distinct physical problems at n=3/5 within the trained geometry and coefficient distributions |
| Resolution transfer | All instances held out at every resolution. Evaluate the same locked instances at trained and finer levels to isolate refinement. Include n=7/9 and a higher previously unused level if supported by the verified CPU reference. |
| Boundary or coefficient shift | Disjoint parameter ranges for conductivity, reaction, forcing spectrum or boundary magnitude. Predeclare Dirichlet/mixed tags, include a conormal shift, and vary one axis where possible. |
| Mesh quality | New anisotropy, grading and node patterns within quality limits defined using the independent mesh contract. Grade variants share physical identity and split. |
| Shape shift within a known family | New radius or shape ranges, with geometric quantities identified in advance. |
| Unseen geometry family | A verified tagged domain family never used in training, normalization or development, or a future development design that excludes airfoils entirely. A manufactured case and independent FEM verification must precede any family claim. |
| Combined stress | Separate, preregistered examples with multiple shifts, exposed only after checkpoint freeze. |

Exclude all ever-inspected development/test physical identities using canonical parameters and an explicit audit of near-duplicates or renamed geometries. Lock splits jointly across refinements, fields, boundary perturbations and mesh variants that represent the same physical problem. Keep raw, supervised, corrected and classical controls separate. Preserve all existing mean/max gates and the prescribed-nodal boundary tolerance. Freeze the protocol and selection rule before final training. Freeze the selected checkpoints, their hashes, the source and configuration fingerprints, and the selection record before locked evaluation. Hold results by seed, resolution, family and shift and retain failures. No Stage 3 training or locked evaluation is authorized by this draft.
