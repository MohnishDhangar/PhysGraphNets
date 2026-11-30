"""Replay archived groups and project production cost from a bounded M4-3 ledger."""
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from physgraph.evaluation.flow_model_screen import ScreenChecks, score_screen
from physgraph.experiments.flow_m3_cold import spool_for
from physgraph.experiments.flow_m3_reference import ROOT, frozen_settings
from physgraph.experiments.flow_m3_cold_study import verify
from physgraph.experiments.flow_m4_opportunity import _grid
from physgraph.experiments.flow_m4_workload import native_frames
from physgraph.experiments.flow_n1_m3 import MIB, _atomic, _json
from physgraph.profiling.flow_linear import file_sha256
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection


def _caps(storage, cfg):
    output = {}
    for attempt in storage["attempts"]:
        if attempt["charged_s"]>attempt["cap_s"]:
            raise ValueError("worker charge exceeds its admitted cap")
        output[attempt["order"]] = dict(mode=attempt["arm"],start=attempt["start"],
            status=attempt["status"],charged_s=attempt["charged_s"],cap_s=attempt["cap_s"],
            peak_sampled_rss_bytes=attempt["peak_sampled_rss_bytes"],
            worker_ceiling_bytes=attempt["worker_memory_ceiling_bytes"])
    used = sum(row["charged_s"] for row in output.values())
    if not np.isclose(used,storage["charged_s"]) or used>cfg["aggregate_s"]:
        raise ValueError("invalid allocation ledger")
    return dict(used_s=used, remaining_s=cfg["aggregate_s"]-used, attempts=output, skipped=storage["skipped"])


def _physics(grid, reference, results):
    if not results:
        return {}
    _,screen = frozen_settings()
    all_ids = sorted({round(row["time"]/grid.dt) for _,r in results.values() for row in r["rows"]})
    truth = {idx:(u,p) for idx,u,p in native_frames(reference,all_ids)}
    evaluator = ScreenChecks(grid.space, grid.case)
    projector = None
    projection_setup_s = 0.
    if any(r.get("split_output") for _,r in results.values()):
        tick = perf_counter()
        projector = PrescribedTraceVelocityProjection(evaluator.ops,np.concatenate(list(evaluator.fixed.values())))
        projection_setup_s = perf_counter()-tick
    scores = {}
    for key,(folder, request) in results.items():
        ids = [round(row["time"]/grid.dt) for row in request["rows"]]
        if not ids:
            scores[key] = dict(frames=0, scoring="no frames due at this window")
            continue
        vectors = list(spool_for(grid,folder,create=False).frames(ids))
        projection_s = 0.
        if request.get("split_output"):
            tick = perf_counter()
            vectors = [(i,projector.project(u),p) for i,u,p in vectors]
            projection_s = perf_counter()-tick
        candidate = dict(velocity=np.stack([u for _,u,_ in vectors]),pressure=np.stack([p for _,_,p in vectors]))
        target = dict(velocity=np.stack([truth[i][0] for i in ids]),pressure=np.stack([truth[i][1] for i in ids]))
        diagnostics = [evaluator.check(u,p,i*grid.dt) for i,u,p in vectors]
        expected = [evaluator.check(*truth[i],i*grid.dt) for i in ids]
        scores[key] = dict(frames=len(ids),offline_projection_setup_s=projection_setup_s,
                           offline_projection_s=projection_s, **score_screen(grid.space,grid.case,candidate,target,
                                                         diagnostics,expected,screen))
    return scores


def _component(request):
    steps = request["per_step"]
    rows = [l for step in steps for l in step["linear"]]
    sections = ["assembly_s","pc_setup_s","solve_s","residual_s","initializer_s"]
    costs = {key:sum(row.get(key,0.) for row in rows) for key in sections}
    iterations = sum(row["iterations"] for row in rows if "iterations" in row)
    failed = [step["learned_attempt"] for step in steps if "learned_attempt" in step]
    candidates = [attempt["initializers"][0] for step in steps
                  for attempt in [step.get("learned_attempt",step)] if attempt.get("initializers")]
    fallback_time = sum(step["integrator_s"]-step["learned_attempt"]["integrator_s"]
                        for step in steps if "learned_attempt" in step)
    return dict(request_s=request["request_s"],baseline_without_fixed_diagnostics_s=request["request_s"]-request.get("diagnostic_s",0.),
                **costs,rhs_assembly_s=sum(sum(step["rhs_assemblies_s"]) for step in steps),
                all_rhs_assembly_s=sum(sum(step["rhs_assemblies_s"]) for step in steps+failed),
                nonlinear_residual_s=sum(step["nonlinear_residual_s"] for step in steps+failed),
                line_search_s=sum(step.get("line_search_s",0.) for step in steps+failed),
                line_search_trials=sum(len(step["line_search"]) for step in steps+failed),
                ksp_iterations=iterations, factor_refreshes=sum(row["preconditioner_switch"] for row in rows),
                maximum_true_linear_residual=max(row["residual"] for row in rows if row.get("residual") is not None),
                maximum_nonlinear_residual=max(step["nonlinear_residual"] for step in steps),
                maximum_initial_nonlinear_residual=max(step["initial_nonlinear_residual"] for step in steps),
                fallback_count=len(failed),fallback_s=fallback_time,
                discarded_trial_s=sum(step["integrator_s"] for step in failed),
                guess_construction_s=sum(row.get("construction_s",0.) for row in candidates),
                guess_constraints_s=sum(row.get("constraints_s",0.) for row in candidates),
                guess_insert_s=sum(row.get("insertion_s",0.) for row in candidates),
                guess_initial_residual_s=sum(row.get("initial_residual_s",0.) for row in candidates),
                setup_s=request["stages"]["setup_s"],serialization_s=request["stages"]["serialization_s"],
                output_s=sum(request["stages"][key] for key in
                             ("native_fields_s","projection_s","physical_output_checks_s","spool_write_s")),
                peak_rss_bytes=request["peak_process_rss_bytes"])


def _projection(state, registry, results, components, safeguards):
    history = state["baseline"]
    total, ksp = history["request_s"],history["linear"]["solve_s"]
    nonksp = total-ksp
    starts = state["protocol"]["starts"]
    steps = dict(zip(starts,registry["level16"]["forecast"]["phase_steps"],strict=True))
    output = dict(historical_request_s=total,historical_ksp_s=ksp,historical_nonksp_s=nonksp,
                  historical_costs=history["linear"]|{"stages":history["stages"]},
                  zero_overhead_ceiling=total/nonksp,
                  removal_fraction_for_2x_without_overhead=(total*.5)/ksp,
                  allowed_graph_overhead_s_for_2x_at_zero_ksp=ksp-total*.5,
                  allowed_graph_overhead_ms_per_step_for_2x_at_zero_ksp=1000*(ksp-total*.5)/sum(steps.values()),
                  allowed_graph_overhead_ms_per_step_for_10pct_at_zero_ksp=1000*(ksp-total*.1)/sum(steps.values()),
                  phase_steps=steps, selected_deterministic=state.get("selected_deterministic"))
    fixed = {start: results[("fixed",start)][1] for start in starts if ("fixed",start) in results}
    graph = {start: results[("graph",start)][1] for start in starts if ("graph",start) in results}
    deterministic = {start: results[("deterministic",start)][1] for start in starts
                     if ("deterministic",start) in results}
    output["coverage"] = dict(fixed=list(fixed),graph=list(graph),deterministic=list(deterministic),
                              safeguards=safeguards is not None)
    coverage = len(fixed)==len(graph)==len(starts) and safeguards is not None
    rows = _json(Path(history["artifact_directory"])/"request.json")["per_step"]
    left = 0
    per_phase_ksp = {}
    for start,n in steps.items():
        per_phase_ksp[start] = [sum(l["solve_s"] for l in row["linear"]) for row in rows[left:left+n]]
        left += n
    phase_ksp = {start:sum(values) for start,values in per_phase_ksp.items()}
    output["historical_phase_ksp_s"] = phase_ksp
    table = {}
    for start,result in fixed.items():
        samples = result["fixed_samples"]
        table[start] = {name:dict(iterations=sum(s["results"][name]["iterations"] for s in samples),
                                  solve_s=sum(s["results"][name]["solve_s"] for s in samples),
                                  total_s=sum(s["results"][name]["complete_s"] for s in samples),
                                  guard_rejections=sum(not s["results"][name]["guard_accepts"] for s in samples),
                                  max_residual=max(s["results"][name]["true_final_residual"] for s in samples))
                        for name in state["protocol"]["candidate_order"]}
    output["fixed_table"] = table
    output["fixed_max_correction_error_linf"] = max(
        (row["correction_error_linf"] for r in fixed.values() for sample in r["fixed_samples"]
         for row in sample["results"].values()),default=None)
    graph_step_cost = {}
    graph_setup = []
    for start,r in graph.items():
        info = r["graph"]
        graph_setup.append(info["import_and_model_s"]+info["mesh_setup_s"])
        per_step = []
        for step, stages in zip(r["per_step"],info["steps"],strict=True):
            row = step.get("learned_attempt",step)["initializers"][0]
            field = dict(stages)
            for key in ("construction_s","constraints_s","insertion_s","initial_residual_s"):
                field[key] = row.get(key,0.)
            field["total_s"] = row.get("total_s",sum(field[key] for key in
                                       ("construction_s","constraints_s","insertion_s","initial_residual_s")))
            per_step.append(field)
        graph_step_cost[start] = per_step
    output["graph_step_cost"] = graph_step_cost
    if graph:
        output["graph_window_ms"] = {start:1000*median(p["total_s"] for p in phases)
                                     for start,phases in graph_step_cost.items()}
        # Assign each measured bin its quickest recorded inference; for gaps allow
        # free guesses. The oracle eliminates a solve only on steps worth invoking.
        minimum = {start:min(p["inference_s"] for p in phases) for start,phases in graph_step_cost.items()}
        selective_saved = sum(max(0.,solve-minimum.get(start,0.))
                              for start,solves in per_phase_ksp.items() for solve in solves)
        fastest = min(minimum.values())
        same_latency_saved = sum(max(0.,solve-fastest) for solves in per_phase_ksp.values() for solve in solves)
        dense_inference_alone = sum(steps[s]*cost for s,cost in minimum.items())
        output["partial_scenarios"] = dict(
            covered_phase_min_inference_s=minimum,
            dense_inference_cost_s_with_free_missing_phases=dense_inference_alone,
            dense_zero_ksp_speedup_with_free_missing_phases=total/(nonksp+dense_inference_alone),
            dense_ksp_removal_fraction_for_2x_with_free_missing_phases=(.5*total+dense_inference_alone)/ksp,
            selective_max_saved_s_with_free_missing_phases=selective_saved,
            selective_speedup_with_free_missing_phases=total/(total-selective_saved) if selective_saved<total else None,
            selective_max_saved_s_at_fastest_observed_inference_all_steps=same_latency_saved,
            selective_fraction_at_fastest_observed_inference_all_steps=same_latency_saved/total)
    if len(graph)==len(starts):
        costs = {start:[p["total_s"] for p in graph_step_cost[start]] for start in starts}
        central = median(graph_setup)+sum(steps[s]*median(costs[s]) for s in starts)
        low = min(graph_setup)+sum(steps[s]*min(costs[s]) for s in starts)
        high = max(graph_setup)+1.15*sum(steps[s]*max(costs[s]) for s in starts)
        oracle_times = {start: table[start]["oracle"]["solve_s"]/max(table[start]["default"]["solve_s"],1e-12)
                        for start in starts if start in fixed}
        remaining = sum(phase_ksp[start]*fraction for start,fraction in oracle_times.items())
        excess_advance = sum(steps[start]*mean(
            gb["integrator_s"] - (fa["integrator_s"]-fa.get("diagnostic_s",0.))
            for fa,gb in zip(fixed[start]["per_step"],graph[start]["per_step"],strict=True))
            for start in starts if start in fixed)
        output["graph_overhead_s"] = dict(central=central,lower=low,conservative=high)
        output["ideal_s"] = dict(central=nonksp+remaining+central, optimistic=nonksp+low,
                                 conservative=nonksp+remaining+high)
        output["measured_oracle_remaining_ksp_s"] = remaining
        output["rejection_stress_s"] = total+median(graph_setup)+excess_advance
        output["rejection_stress_additional_advance_s"] = excess_advance
        output["ideal_10pct_central"] = nonksp+remaining+central<=.9*total
        output["ideal_10pct_conservative"] = nonksp+remaining+high<=.9*total
        output["any_2x_with_observed_graph"] = nonksp+low<=.5*total
        output["removal_fraction_for_2x_with_central_graph"] = (.5*total+central)/ksp
        output["ideal_speedup_ceiling_with_graph"] = total/(nonksp+low)
    if deterministic:
        deltas = {}
        for start in deterministic:
            a,b = fixed[start],deterministic[start]
            d = [(x["integrator_s"]-x.get("diagnostic_s",0.))-y["integrator_s"]
                 for x,y in zip(a["per_step"],b["per_step"],strict=True)]
            deltas[start] = mean(d)
        output["deterministic_window_s_per_step"] = deltas
    if len(deterministic)==len(fixed)==len(starts):
        output["deterministic_net_saved_s_projection"] = sum(steps[s]*deltas[s] for s in starts)
        output["deterministic_conservative_saved_s_projection"] = sum(
            steps[s]*min(deltas[s],0.) + .65*steps[s]*max(deltas[s],0.) for s in starts)
        if "ideal_s" in output:
            best = total-max(0.,output["deterministic_net_saved_s_projection"])
            output["strongest_deterministic_projected_complete_s"] = best
            output["ideal_additional_savings_fraction_over_deterministic"] = (
                best-output["ideal_s"]["central"])/best
    output["decision"] = "HOLD"
    if coverage and state["same_runtime"] and "graph_overhead_s" in output:
        if not output["ideal_10pct_conservative"]:
            output["decision"] = "REDIRECT TO TRACK B"
        elif not output["any_2x_with_observed_graph"]:
            output["decision"] = "LIMITED RESEARCH VALUE"
    return output


def analyze(output):
    ledger = _json(output/"manifest.json")
    cfg = ledger["protocol"]
    results, safeguards = {}, None
    for attempt in ledger["attempts"]:
        folder = output/attempt["dir"]
        for name,digest in attempt.get("artifacts_sha256",{}).items():
            verify(folder/name,digest)
        if attempt["status"]!="completed":
            continue
        request = _json(folder/"request.json")
        if request["mode"]=="safeguards":
            safeguards = request["safeguards"]
        else:
            results[(request["mode"],attempt["start"])] = (folder,request)
    caps = _caps(ledger,cfg)
    components = {key:_component(r) for key,(_,r) in results.items()}
    levels = output/"registry.json"
    grid = _grid(cfg) if results else None
    archive = ROOT.parents[1]/"outputs/cylinder_full_qualification_20261112/level16_dt0.005/trajectory.npz"
    if results:
        verify(archive,ledger["reference"]["archive_sha256"])
    scores = _physics(grid, archive, results)
    comparisons = {}
    for (mode,start),(folder,r) in results.items():
        if mode=="fixed" or ("fixed",start) not in results:
            continue
        base, base_r = results[("fixed",start)]
        with np.load(folder/r["checkpoint"],allow_pickle=False) as a, np.load(base/base_r["checkpoint"],allow_pickle=False) as b:
            comparisons[f"{mode}:{start}"] = {key:float(np.max(np.abs(a[key]-b[key]))) for key in ("velocity","older","pressure")}
    projected = _projection(ledger,_json(levels),results,components,safeguards)
    if (any(row.get("accuracy_passed") is False for row in scores.values())
            or any(max(row.values())>cfg["correction_atol"] for row in comparisons.values())):
        projected["decision"] = "HOLD"
    report = dict(schema=1,allocation=caps,first_preflight=ledger.get("initial_resources"),component_table={f"{k[0]}:{k[1]}":v for k,v in components.items()},
                  accuracy={f"{k[0]}:{k[1]}":v for k,v in scores.items()},checkpoint_comparisons=comparisons,
                  safeguard_passed=safeguards is not None,projection=projected,
                  campaign_manifest_sha256=file_sha256(output/"manifest.json"))
    _atomic(output/"analysis.json",report)
    return report
