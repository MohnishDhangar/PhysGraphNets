"""Evidence gates for D1/D2 and final autonomous promotion."""
from math import isfinite
from statistics import median


def opportunity_gate(complete_s, ksp_s, saved_ksp_s, graph_overhead_s):
    if (not all(isfinite(x) for x in (complete_s,ksp_s,saved_ksp_s,graph_overhead_s))
            or not 0 <= saved_ksp_s <= ksp_s < complete_s or graph_overhead_s < 0.):
        raise ValueError("inconsistent complete-request costs")
    fraction = (saved_ksp_s-graph_overhead_s)/complete_s
    optimistic = complete_s/(complete_s-ksp_s+graph_overhead_s)
    return dict(projected_complete_savings=fraction,optimistic_speedup=optimistic,
                bounded_track_a_pilot=fraction>=.10,track_a_as_primary=optimistic>=2.)


def d1_gate(evidence):
    required = ("level16_replication_passed","level32_profile_and_admission_decided",
                "qualified_baseline_frozen","initializer_validated","written_training_allocation")
    missing = [k for k in required if evidence.get(k) is not True]
    if not (evidence.get("remesh_passed") or evidence.get("verified_reference_generation_blocker")):
        missing.append("remesh evidence or verified reference-generation blocker")
    if evidence.get("level32_reference_missing") and evidence.get("scope")!="level16-only":
        missing.append("separately allocated level-16-only scope")
    opportunity = evidence.get("opportunity",{})
    if not opportunity.get("bounded_track_a_pilot"):
        missing.append("at least 10% projected complete-request savings")
    return dict(decision="HOLD" if missing else "START bounded Track A pilot",missing=missing,
                scope=evidence.get("scope"))


def d2_gate(evidence):
    required = ("reproducible_over_best_deterministic","physical_accuracy_passed",
                "rollback_verified","memory_scaling_acceptable","credible_2x",
                "written_training_allocation")
    missing = [key for key in required if evidence.get(key) is not True]
    if evidence.get("alternate_pilot_admitted") and missing:
        decision = "START only a bounded alternate-architecture pilot"
    elif evidence.get("track_a_primary_misses_2x") and missing:
        decision = "REDIRECT"
    else:
        decision = "HOLD" if missing else "START"
    return dict(decision=decision,missing=missing)


def promotion_verdict(pairs, frozen):
    """Require matched qualified production requests and include every fallback."""
    required = ("model_sha256","normalization_sha256","case_splits_sha256","fallback_sha256",
                "workload_sha256","timing_protocol_sha256","fastest_qualified_baseline_sha256")
    if not pairs or any(not frozen.get(k) for k in required):
        raise ValueError("promotion requires matched pairs under a frozen complete request")
    ratios = []
    for pair in pairs:
        baseline,candidate = pair["baseline_s"],pair["candidate_s"]
        if (not all(isfinite(x) and x>0. for x in (baseline,candidate))
                or not isinstance(pair["fallbacks"],list)):
            raise ValueError("complete request time or fallback accounting missing")
        ratios.append(baseline/candidate)
    accuracy = all(p["physical_gates_passed"] is True for p in pairs)
    resources = all(p["resources_passed"] is True for p in pairs)
    center = median(ratios)
    return dict(passed=accuracy and resources and center>=2.,accuracy_passed=accuracy,
                resources_passed=resources,raw_pairs=pairs,minimum=min(ratios),median=center,
                maximum=max(ratios),tail_claim="unmeasured")
