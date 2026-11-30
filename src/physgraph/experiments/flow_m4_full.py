"""Bounded full-interval native, published, and refinement scoring for Protocol C."""
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.cylinder_flow import published_comparison, summarize_cylinder_rows
from physgraph.evaluation.cylinder_study import compare_cylinder_histories, refinement_acceptance
from physgraph.evaluation.flow_wake_lift import CylinderLift
from physgraph.experiments.flow_cold_frames import NativeFrameSpool
from physgraph.experiments.flow_m3_cold import spool_for
from physgraph.experiments.flow_m4_workload import native_frames, verify_registered_reference
from physgraph.experiments.flow_n1_m3 import _json
from physgraph.experiments.flow_nonlinear_wake import _phase_summary, _scales, _score_frame
from physgraph.fem.flow_transfer import field_mass


def full_score(grid, archive, source, run, gates, refinement=None):
    started = perf_counter()
    indices = list(range(1,grid.final+1))
    if [r["time"] for r in run["rows"]] != [i*grid.dt for i in indices]:
        raise ValueError("full request must preserve every solved native timestamp")
    lift = CylinderLift(grid.space,grid.case)
    grid.published = published_comparison({},grid.case,0.)["reference"]
    grid.lift = lift
    grid.rows,grid.traces,grid.u,grid.p = {},{},{},{}
    grid.masses = {name:field_mass(grid.space,degree) for name,degree in (("velocity",2),("pressure",1))}
    scales = _scales(grid)
    raw = NativeFrameSpool(source/"native_fields",(len(grid.space.points),2),(len(grid.mesh.nodes),),create=False)
    n2 = dict(velocity=0.,pressure=0.)
    e2 = n2.copy()
    errors, published_rows, projected_rows = [],[],[]
    physical = dict(boundary_error=0.,net_flux=0.,weak_divergence=0.)
    previous = older = np.zeros((len(grid.space.points),2))
    aligned = zip(native_frames(archive,indices), raw.frames(indices),
                  spool_for(grid,source,create=False).frames(indices),strict=True)
    candidate_path = source/run["archive"]
    with np.load(candidate_path,allow_pickle=False) as fields:
        if (not np.array_equal(fields["times"], np.asarray(indices)*grid.dt)
                or fields["field_times"].size or not np.array_equal(fields["theta"],lift.theta)):
            raise ValueError("full field archive and diagnostic grids disagree")
        traces = fields["cylinder_pressure"]
    for k, ((i, ref_u, ref_p), (j, u, p), (l, projected, out_p)) in enumerate(aligned):
        if i!=j or i!=l or not np.array_equal(p,out_p) or not all(
                np.isfinite(a).all() for a in (u,p,projected)):
            raise ValueError("inconsistent full native and projected scoring frames")
        time = i*grid.dt
        expected, trace = lift.row(time,ref_u,ref_p)
        actual, measured_trace = lift.row(time,projected,p)
        if not np.allclose(traces[k],measured_trace,atol=1e-12,rtol=0.):
            raise ValueError("serialized pressure trace disagrees with native P1 fields")
        grid.u[i],grid.p[i],grid.rows[i],grid.traces[i] = ref_u,ref_p,expected,trace
        errors.append(_score_frame(grid,lift,i,u,p,actual,measured_trace,scales))
        del grid.u[i],grid.p[i]
        for key in physical:
            physical[key] = max(physical[key],abs(actual[key]))
        for key, value, truth in (("velocity",u,ref_u),("pressure",p,ref_p)):
            delta = value-truth
            mass = grid.masses[key]
            e2[key] += np.sum(delta*(mass@delta))
            n2[key] += np.sum(truth*(mass@truth))
        _, reaction = lift.weak_reaction(u,p,previous,older,grid.dt,startup=i==1)
        published_rows.append(actual | dict(zip(("drag","lift"),reaction["cylinder_coefficients"],strict=True)))
        projected_rows.append(actual)
        previous, older = u, previous
    fields = {k:float(np.sqrt(e2[k]/n2[k])) for k in n2}
    observable = {k:float(np.sqrt(np.mean([(a[k]["signed"]/scales[k])**2 for a in errors])))
                  for k in ("drag","lift","pressure_difference")}
    checks = dict(fields=max(fields.values())<=gates["native_field_relative_l2"],
                  observables=max(observable.values())<=gates["observable_scaled_rms"],
                  trace=physical["boundary_error"]<=gates["trace"],flux=physical["net_flux"]<=gates["flux"],
                  divergence=physical["weak_divergence"]<=gates["output_weak_divergence"])
    surface_reaction = {k:max(abs(a[k]-b[k]) for a,b in zip(projected_rows,published_rows,strict=True))/scales[k]
                        for k in ("drag","lift")}
    checks["surface_reaction"] = max(surface_reaction.values())<=gates["observable_scaled_rms"]
    history = summarize_cylinder_rows(published_rows)
    published = published_comparison(history,grid.case,grid.dt*grid.final)
    published_passes = (published["status"]=="passed"
                        and max(published["relative_errors"].values())<=gates["published_relative_quantity"]
                        and max(published["peak_time_errors"].values())<=gates["published_peak_time_s"])
    studies = {}
    criteria = dict(summary=gates["refinement_summary_relative"],peak_times=gates["refinement_peak_time_s"],
                    history_rms=gates["refinement_scaled_history_rms"])
    for name in ("spatial","temporal"):
        path = verify_registered_reference(refinement[name]) if refinement and name in refinement else None
        if path is None:
            studies[name] = dict(status="unmeasured",passed=False)
        else:
            coarse = _json(Path(path).parent/"manifest.json")["metrics"]["history"]
            comparison = compare_cylinder_histories(coarse,history)
            decision = refinement_acceptance(comparison,criteria)
            studies[name] = dict(comparison=comparison,checks=decision,passed=all(decision.values()))
    phase = _phase_summary(grid,grid.wake_ids,[projected_rows[i-1] for i in grid.wake_ids],scales)
    result = dict(native=dict(fields=fields,observables=observable,physical=physical,checks=checks,
                              surface_reaction_relative=surface_reaction),
                  published=published|{"passed":published_passes},refinement=studies,phase=phase,errors=errors,
                  accuracy_passed=all(checks.values()) and published_passes and all(s["passed"] for s in studies.values()),
                  offline_scoring_s=perf_counter()-started,
                  peak_scoring_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return result,grid
