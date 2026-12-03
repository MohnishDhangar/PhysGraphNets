# PhysGraphNets independent numerical assessment

Independent review of the supplied Stage 2 and Stage 3A scientific handoffs and the complete research dossier dated 3 December 2026.

**Decision:** continue a narrower Stage 3B numerical qualification campaign; conduct Stage 3C as capped GPU feasibility research with a valid nonadoption outcome. Keep PIGNN and OpenFOAM/SU2 work frozen.

Read in order:

1. [Comprehensive scientific and engineering assessment](ASSESSMENT.md)
2. [Reconciled development roadmap](ROADMAP.md)
3. [Revised Stage 3B CPU/Kaggle execution plan](STAGE3B_PLAN.md)
4. [Revised Stage 3C GPU execution plan](STAGE3C_PLAN.md)
5. [Evidence audit and reproduction instructions](AUDIT.md)

The assessment distinguishes independently checked findings, historical experimental artifacts, documentation claims, mathematical inferences and proposed experiments. It includes verified archive identities, source inspection, an independently repeated NGSolve field rescore, small projection/matrix diagnostics, and retained L32 checkpoint checks. It does not claim full Stage 3B/3C execution or actual Kaggle/GPU testing.

The accompanying archive contains these documents and small reproducibility evidence, not the original large scientific handoffs:

[Download the assessment package](../PhysGraphNets_Independent_Assessment_Package.zip) · [ZIP SHA-256](../PhysGraphNets_Independent_Assessment_Package.zip.sha256)

**Most consequential new findings:** force-estimator naming needs precision; current projection spends iterative work on roundoff-scale divergence; startup GPU matrices underrepresent wake nonsymmetry; the Stage 3A ZIP omits 8.48 GB of listed local fields; the proposed NACA horizon is not a guaranteed settling time; fine-time L32 output requires multi-session Kaggle segmentation.

No production solver or frozen learning/FVM implementation was changed. This branch publishes review documents and their audit evidence.
