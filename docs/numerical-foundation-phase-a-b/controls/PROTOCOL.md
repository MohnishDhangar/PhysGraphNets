# Conditional spatial controls

This decision was registered after the initial H1 matrix at 90d2af7. Its trigger is a 0.01828 m/s late wake discrepancy, a 0.01769 m/s full near-body discrepancy and a 35.91 ms lift shift across the two refinement paths. The original H1 decision is final for that comparison. These controls probe distinct mechanisms. Their results cannot retroactively clear the failed paths.

## First intervention W

The late wake carries about 64% of the squared velocity change in 16% of the area. Both refinement responses are closely aligned and the fine pair alone passes. The [roadmap decision](https://github.com/MohnishDhangar/PhysGraphNets/blob/9837449e64960faef480147aaae8e70173d0295d/docs/roadmap-2d/EXECUTION.md) calls for a finer witness under these conditions. Test whether a finer propagation mesh substantially changes that signal. On each original H1, mark triangles with centroids strictly inside 0.35 < x < 1, 0.10 < y < 0.30 m. Split their three edges. Allocate each midpoint once. Neighbor cells with one or two split sides use a conforming partition, choosing the shorter quadrilateral diagonal. Cells with all three sides split use the same uniform split as the marked set. Leave every triangle incident on an outer or body vertex unchanged. Publish actual changed extents. No analytical re-sampling.

## Second intervention B

Run only if W leaves unresolved near-body, wake or timing sensitivity. Start again from H1, mark triangles with centroid radius below 0.11 m around (0.2,0.2). Preserve exterior cells, bisect every body half chord in place and leave the far wake unchanged. Each location is still on the original polygon. This changes physical resolution at the wall and in the separation region. It cannot discriminate the two mechanisms individually.

## Admission and budget

Use exactly the existing N1 solver, FP64, 1.25 ms, original probes, windows, physical scales, 200 primary frames and 2,001 dense samples. Evolve every new case from rest. Per intervention check both increments relative to H1 and the independent pair, with every primary and dense lift event and the absolute screens in the [paired protocol](../PHASE_B_EXPERIMENT_PROTOCOL.md). Use the parent H1 discrepancy as the new layout baseline. Use the same overlay, independent nested bulk integration, common mask witness and native conormal checks. Descriptive attenuation is one minus the local increment divided by the prior global increment on that path. Local and global support differ. No asymptotic order, convergence outside the changed region or true error bound follows. A small increment under W can weaken the case for additional resolution downstream while leaving the upstream generator of a discrepancy unidentified.

Check positive area, exact midpoint ownership, no hanging edges, per-parent area error below 10⁻¹⁵ m², lengths within 10⁻¹² m, minimum angle at least 3°, longest-to-shortest side ratio at most 12, P1/P2 monomial transfer below 10⁻¹² and all manufactured coefficient changes below 10⁻¹¹. Reject wrong mesh bytes. First measure 64 accepted steps per job. Retain the prefixes. One worker with one thread. Preserve 25 GB disk. Require at least 2.7 GiB available before a new large worker, keep the 1.8 GiB process-tree ceiling and stop under sustained pressure. No concurrent factorizations.

The [original spending decision](../outstanding_experiments.json) allows at most three minutes per 64-step pilot and four hours of worker wall time plus 2 GB of persistent trajectory storage per intervention pair. H1 is about two hours for a pair. W has roughly 40,000 triangles per job and B about 31,000. Do not assume linear sparse cost. Use the measured 64-step block mean ×100 per job plus setup and validation, compare to the available budget, track accumulated worker wall time separately from gaps and analysis, and preserve resumable prefixes if the budget is reached. Stop after two targeted tests. Further controls require reconsidering the method, the numerical envelope and the application need.

### Preflight amendment before any solve

The small A-layout body fixture gave an edge ratio of 14.71 after a one-edge transition split (the B-layout fixture gave 15.19). The 12 limit rejected it. Promote only offending transition cells to complete splits and recompute their neighbors until the quality gate holds. Retain the requirement that protected cells be untouched. Both fixture tests then passed and the two W mesh files remained byte-identical to their initial versions, with zero promotions. A failed regression of the new seal check also caught a test using the wrong step count. The corrected fixture exercises the full 200 entries. The numerical screens were unchanged.

## Mesh admission for W

The [two geometric witnesses](mesh-W.json) retain the same 64 collinear child edges of the original 32 physical chords, the same external boundary elements and every cell touching a boundary vertex. Each parent area discrepancy is below 7.73×10⁻¹⁹ m². The maximum monomial defect is 7.11×10⁻¹⁵. Both changes in the manufactured load vector were zero at the reported precision. Any fluid response must be measured separately.

| Target | Selected H1 cells | Transition cells | New triangles | Mixed scalars | Minimum angle |
|---|---:|---:|---:|---:|---:|
| F32-H1-W | 4,063 | 215 | 40,060 | 180,840 | 6.21° |
| R32-H1-W | 4,054 | 218 | 40,076 | 180,912 | 6.29° |

![Wake split and transition from the two generated meshes](mesh-W.png)

## Reproduction

Start from the [original setup](../REPRODUCTION.md) and both completed H1 jobs. Reuse the actual H1 archives if available. Keep the original paired verdict and use a separate directory for controls. These commands are for the local Linux serial CPU environment. The notebooks remain scoped to the original H1 pair.

```bash
D=docs/numerical-foundation-phase-a-b
C=outputs/controls
mkdir -p "$C"
python -m physgraph.foundation.controls prepare W --out "$C"
python "$D/controls/mesh_figure.py" outputs "$C/mesh-W.json" "$C/mesh-W.png"
python -m physgraph.foundation.controls preflight W --out "$C"
```

Check both mesh hashes against mesh-W.json. Continue only on READY. Every pilot or production invocation repeats the resource check. New launches retain unique preflight and timing records under outputs/control-logs. On a machine with other active applications, leave additional memory above the lower limit.

```bash
python -m physgraph.foundation.controls pilot W --job F32-H1-W --out "$C"
python -m physgraph.foundation.controls pilot W --job R32-H1-W --out "$C"
python -m physgraph.foundation.controls measure-pilot W --out "$C"
```

Do not re-run an already complete pilot. Check budget-W.json for both startup forecasts and every guard. Proceed sequentially only when the forecast fits. Each continuation reads the permanent pilot and its own subsequent chain. Use an earlier absolute --until value divisible by 32 to limit a session, then repeat with a later target on the same files. An early VERSION_COMPLETE with unspent budget may be resumed. Never admit a partial endpoint as a completed comparison.

```bash
python -m physgraph.foundation.controls run W --job F32-H1-W --until 6400 --out "$C"
python -m physgraph.foundation.controls run W --job R32-H1-W --until 6400 --out "$C"
python -m physgraph.foundation.controls measure-full W --out "$C"
python -m physgraph.foundation.controls compare W --baseline "$D" --out "$C/W"
```

The control comparison uses the original H1 histories, checked by their tips against verified.json. A different H1 reproduction can have identical fields but different timestamps and seal digests. Rebaseline explicitly in a new investigation if needed. Do not edit the published baseline to bypass this check. The B geometry template is unit tested but has no production pins pending a decision on W.

## Measured local admission decision

The [post-rehearsal preflight](preflight-W.json) at 0e90254 recorded 2,651,956 KiB available (2.53 GiB) on a 7.09 GiB machine, below the 2.7 GiB start limit. A previous development check recorded 2,215,256 KiB. Disk and spending checks passed. No factorization was started, no steps were accepted, and no W timing, convergence or cost-per-solution estimate can be inferred. The limit leaves about 0.9 GiB of headroom at the 1.8 GiB tree ceiling. H1 peaks are insufficient evidence for the larger sparse factors. Retry the same checks only with sufficient free RAM. The resource decision leaves numerical behavior untested.
