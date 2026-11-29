"""Bounded DFG pressure-lift audit and gated natural coupled Oseen trajectory."""
from dataclasses import asdict
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from physgraph.evaluation.cylinder_flow import published_comparison
from physgraph.evaluation.flow_wake_lift import CylinderLift, phase_metrics
from physgraph.evaluation.stokes import stokes_boundary_integrals
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_graded_coarse import _score
from physgraph.experiments.flow_reference import _reference, _solver, _verified, mesh_fingerprint
from physgraph.fem.coupled_oseen import OutletPressureRestriction, PreparedCoupledOseen
from physgraph.fem.flow_transfer import field_mass
from physgraph.fem.prepared_bdf2 import PreparedBDF2
from physgraph.fem.stokes import StokesResult, taylor_hood_space
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.io.flow_archive import _save
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import array_frames, file_sha256
from physgraph.visualization.flow_wake_lift import save_wake_plots


def rms_mass(mass,error):
    return float(np.sqrt(np.sum(error*(mass @ error))))


class Reference:
    """Only archived states on the native 5 ms monolithic grid."""
    def __init__(self,path,cfg,protocol,*,profile_interval=None):
        self.mesh,self.seeds = _reference(path,cfg["reference_sha256"],protocol,False,
                                          include_seeds=profile_interval is None)
        self.case = CylinderFlowCase()
        self.space = taylor_hood_space(self.mesh)
        self.lift = CylinderLift(self.space,self.case)
        self.masses = {k:field_mass(self.space,d) for k,d in (("velocity",2),("pressure",1))}
        self.dt = protocol["reference_dt"]
        self.final = round(cfg["final_time"]/self.dt)
        self.wake_ids = list(range(round(cfg["dense_from"]/self.dt),self.final+1))
        self.restarts = [round(t/self.dt) for t in cfg["restarts"]]
        self.short_steps = round(cfg["restart_duration"]/self.dt)
        if profile_interval is None:
            steps = set(self.wake_ids)
            for k in self.restarts:
                steps.update(range(max(k-1,0),k+self.short_steps+1))
            steps.update([self.final-1,self.final-2])
        else:
            first,last = profile_interval
            if not 0 <= first < last <= self.final:
                raise ValueError("profile interval must lie on the reference grid")
            steps = set(range(max(0,first-1),last+1))
        self.u = array_frames(path,"velocity",list(steps))
        self.p = {k+1:v for k,v in array_frames(path,"pressure",[j-1 for j in steps if j]).items()}
        self.rows,self.traces = {},{}
        for step in sorted(steps-{0}):
            row,trace = self.lift.row(step*self.dt,self.u[step],self.p[step])
            self.rows[step],self.traces[step] = row,trace
        self.published = published_comparison({},self.case,0.)["reference"]
        self.restriction = OutletPressureRestriction(self.space) if profile_interval is None else None

    def locked_score(self,ids,fields,rows,protocol):
        truth = dict(velocity=np.asarray([self.u[i] for i in ids]),pressure=np.asarray([self.p[i] for i in ids]))
        return _score(self.lift.monitor,[i*self.dt for i in ids],fields,rows,truth,
                      [self.rows[i] for i in ids],protocol)

    def force_verification(self,path):
        indices = [round(t/self.dt) for t in (.02,3.,4.,5.,5.5,6.,6.16)]
        needed = [k for i in indices for k in (i-2,i-1,i)]
        velocity = array_frames(path,"velocity",needed)
        reactions = array_frames(path,"velocity_reactions",[i-1 for i in indices])
        result = []
        for i in indices:
            u,p = velocity[i],self.p[i]
            entry,_ = self.lift.row(i*self.dt,u,p)
            native = StokesResult(self.space,u,p,dict(body_force=[0.,0.]),self.case.viscosity,"laplacian")
            surface = -np.asarray(stokes_boundary_integrals(native)["by_tag"]["cylinder"]["force_on_fluid"])
            assembled = self.lift.surface_pressure_force(p)
            shift = self.lift.surface_pressure_force(p+1.)
            volume, weak = self.lift.weak_reaction(u,p,velocity[i-1],velocity[i-2],self.dt)
            archived = reactions[i-1]
            result.append(dict(time=i*self.dt,surface_coefficients=[entry["drag"],entry["lift"]],
                native_coefficients=(surface/self.case.force_scale).tolist(),
                gauge_shift_force_error=float(np.max(np.abs(shift-assembled))),
                volume_reaction_max_nodal_error=float(np.max(np.abs(archived-volume))),
                archived_reaction=(-archived[self.lift.body_dofs].sum(axis=0)/self.case.force_scale).tolist(),
                outlet=self.lift.outlet_residual(u,p),**weak))
        return result

    def convection_defect(self,path):
        """Swap only the advecting velocity on the archived momentum rows."""
        indices = [round(t/self.dt) for t in (.02,3.,4.,4.4,4.7,5.,5.5,6.,6.16)]
        velocity = array_frames(path,"velocity",[j for i in indices for j in (i-2,i-1,i)])
        rows = []
        for i in indices:
            state = (velocity[i],self.p[i],velocity[i-1],velocity[i-2],self.dt)
            _, implicit = self.lift.weak_reaction(*state)
            _, extrapolated = self.lift.weak_reaction(*state,oseen=True)
            rows.append(dict(time=i*self.dt,fully_implicit=implicit,extrapolated=extrapolated))
        return rows


def _solver_for(reference,mode,dt):
    if mode in ("split_lagged","split_refresh"):
        return _solver(reference.mesh,reference.case,dt)
    if mode in ("coupled_zero","coupled_natural"):
        return PreparedCoupledOseen(reference.mesh,reference.case,dt,
                    pressure_space="natural" if mode=="coupled_natural" else "zero_outlet")
    if mode in ("newton","newton_lagged"):
        cadence = round(.08/dt) if mode=="newton_lagged" else None
        return PreparedBDF2(reference.mesh,reference.case,dt,lagged_factor_steps=cadence)
    raise ValueError("unknown pressure-lift solver mode")


def _seed(reference,solver,mode,start):
    if not start:
        return dict(policy="rest",start_time=0.,previous_time=None,pressure_available=False)
    offset = float(start*reference.dt)
    if solver.dt != reference.dt:
        raise ValueError("restart needs archive velocity at the solver's exact predecessor time")
    raw = reference.p[start]
    if mode in ("newton","newton_lagged"):
        solver.load_history(start,reference.u[start],reference.u[start-1],raw)
        pressure = raw
        policy = "natural"
    else:
        policy = "natural" if mode=="coupled_natural" else "zero_outlet"
        pressure = raw if policy=="natural" else reference.restriction.project(raw)
        solver.load_timed_history(offset,reference.u[start],(start-1)*reference.dt,reference.u[start-1],
                                  pressure,pressure_datum=policy)
    return dict(policy=policy,start_time=offset,previous_time=(start-1)*reference.dt,
                pressure_available=True,pressure_restriction_l2=rms_mass(reference.masses["pressure"],raw-pressure))


def _step_times(row):
    if "newton" in row:
        steps = row["newton"]
    elif "momentum" in row:
        steps = [row[k] for k in ("momentum","pressure","correction")]
    else:
        steps = [row]
    marks = {k:sum(v.get(k,0.) for v in steps) for k in ("assembly_s","pc_setup_s","solve_s","residual_s")}
    marks["pressure_and_velocity_corrections_s"] = sum(
        sum(row[name].get(k,0.) for k in ("assembly_s","solve_s","residual_s"))
        for name in ("pressure","correction") if name in row)
    return marks,dict(max_true_residual=max((r.get("residual",0.) for r in steps),default=0.),
                       iterations=sum(r.get("iterations",0) for r in steps))


def trajectory(reference,mode,dt,start,ids,locked,protocol,path,*,dense):
    tick = perf_counter()
    solver = _solver_for(reference,mode,dt)
    observer = CylinderLift(reference.space,reference.case)
    projector = PrescribedTraceVelocityProjection(observer.monitor.ops,
                  np.concatenate(list(observer.monitor.fixed.values())))
    history = _seed(reference,solver,mode,start)
    setup = perf_counter()-tick
    ratio = round(reference.dt/dt)
    assert ratio*dt==reference.dt
    table = {i*ratio:i for i in ids}
    velocity,pressure,rows,traces,raw_audit = [],[],[],[],[]
    steps = dict(assembly_s=0.,pc_setup_s=0.,solve_s=0.,residual_s=0.,pressure_and_velocity_corrections_s=0.)
    stage = dict(setup_s=setup,advance_s=0.,projection_s=0.,output_diagnostic_s=0.,
                 offline_discrete_residual_diagnostic_s=0.,offline_field_scoring_s=0.,serialization_s=0.)
    metadata = dict(max_true_residual=0.,iterations=0,max_internal_weak_divergence=0.)
    layout = getattr(solver,"layout",solver)
    selected = {start*ratio+1,max(table)}
    refresh = round(protocol["factor_refresh_seconds"]/dt)
    for k in range(start*ratio+1,max(table)+1):
        if k in selected:
            measured = perf_counter()
            prev = layout.previous.x.array.reshape(-1,2)[layout.velocity_to_canonical]
            older = layout.older.x.array.reshape(-1,2)[layout.velocity_to_canonical]
            stage["offline_discrete_residual_diagnostic_s"] += perf_counter()-measured
        measured = perf_counter()
        row = (solver.step() if mode in ("newton","newton_lagged") else
               solver.step(refresh_preconditioner=mode=="split_refresh" or (k-1)%refresh==0 or k==start*ratio+1))
        stage["advance_s"] += perf_counter()-measured
        a,b = _step_times(row)
        for tag,value in a.items():
            steps[tag] += value
        metadata["max_true_residual"] = max(metadata["max_true_residual"],b["max_true_residual"])
        metadata["iterations"] += b["iterations"]
        metadata["max_internal_weak_divergence"] = max(metadata["max_internal_weak_divergence"],row["weak_divergence"])
        if k not in selected and k not in table:
            continue
        u,p = solver.fields()
        if k in selected:
            measured = perf_counter()
            _,reaction = observer.weak_reaction(u,p,prev,older,dt,startup=k==1,oseen=mode not in ("newton","newton_lagged"))
            raw_audit.append(dict(time=k*dt,outlet=observer.outlet_residual(u,p),**reaction))
            stage["offline_discrete_residual_diagnostic_s"] += perf_counter()-measured
        if k not in table:
            continue
        i = table[k]
        time = i*reference.dt
        if not np.allclose([row["time"],row["pressure_time"]],time,rtol=0.,atol=1e-13):
            raise ValueError("candidate pressure or velocity is not at the requested physical time")
        measured = perf_counter()
        u = projector.project(u)
        stage["projection_s"] += perf_counter()-measured
        measured = perf_counter()
        note,trace = observer.row(time,u,p)
        note["internal_weak_divergence"] = row["weak_divergence"]
        rows.append(note)
        traces.append(trace)
        if i in locked:
            velocity.append(u)
            pressure.append(p)
        stage["output_diagnostic_s"] += perf_counter()-measured
        measured = perf_counter()
        for name,actual,truth in (("velocity",u,reference.u[i]),("pressure",p,reference.p[i])):
            norm = rms_mass(reference.masses[name],truth)
            note[name+"_fe"] = rms_mass(reference.masses[name],actual-truth)/max(norm,1e-30)
        error = trace-reference.traces[i]
        note["cylinder_pressure_l2"] = float(np.sqrt(np.sum(reference.lift.weights*error**2)))
        note["cylinder_pressure_fe"] = note["cylinder_pressure_l2"]/max(
            float(np.sqrt(np.sum(reference.lift.weights*reference.traces[i]**2))),1e-30)
        stage["offline_field_scoring_s"] += perf_counter()-measured
    measured = perf_counter()
    fields = dict(velocity=np.asarray(velocity),pressure=np.asarray(pressure))
    _save(path,**fields,times=np.asarray([i*reference.dt for i in ids]),
          field_times=np.asarray([i*reference.dt for i in locked]),theta=reference.lift.theta,
          cylinder_pressure=np.asarray(traces))
    stage["serialization_s"] += perf_counter()-measured
    walls = perf_counter()-tick
    windows = [locked[:8],locked[8:]] if dense else [locked]
    gate = []
    offset = 0
    for window in windows:
        count = len(window)
        chosen = {n*reference.dt for n in window}
        gate.append(reference.locked_score(window,{k:v[offset:offset+count] for k,v in fields.items()},
                                          [r for r in rows if r["time"] in chosen],protocol))
        offset += count
    return dict(status="completed",mode=mode,dt=dt,history=history,
                complete_wall_including_audit_s=walls,
                complete_request_s=walls-stage["offline_field_scoring_s"]-stage["offline_discrete_residual_diagnostic_s"],
                stages=stage,linear_decomposition_s=steps,
                construction_s=getattr(solver,"data_setup_s",None),
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                solved_steps=max(table)-start*ratio,scores=gate,rows=rows,actual_discrete_residuals=raw_audit,
                archive=path.name,sha256=file_sha256(path),**metadata)


def _phase(reference,rows,ids):
    return {name:phase_metrics([i*reference.dt for i in ids],[reference.rows[i][name] for i in ids],
                               [r[name] for r in rows],reference.published["max_lift"])
            for name in ("lift","pressure_lift","viscous_lift")}


def _plot(output,reference,runs,cfg,phase):
    ids = reference.wake_ids
    times = cfg["trace_times"]
    probes = [round(t/reference.dt) for t in times]
    traces = {"reference":[reference.traces[i] for i in probes]}
    wake = {"reference":[reference.rows[i] for i in ids]}
    for mode,run in runs.items():
        wake[mode] = run["rows"][-len(ids):]
        with np.load(output/run["archive"],allow_pickle=False) as a:
            traces[mode] = [a["cylinder_pressure"][np.where(a["times"]==i*reference.dt)[0][0]] for i in probes]
    return save_wake_plots(output,wake,phase,dict(times=times,theta=reference.lift.theta,sampled=traces))


def run_pressure_lift(config_path,archive,previous_path,output,diagnostics_dir=None,autonomous_dir=None,
                      *,convection_only=False):
    begun = perf_counter()
    if convection_only and (diagnostics_dir is not None or autonomous_dir is not None):
        raise ValueError("convection diagnostic runs separately from trajectory replay")
    config_path,archive,previous_path,output = map(Path,(config_path,archive,previous_path,output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split()!=[digest,config_path.name]:
        raise ValueError("wake pressure protocol checksum mismatch")
    cfg = json.loads(config_path.read_text())
    if (cfg["schema"]!=1 or cfg["fine_level"]!=8 or cfg["final_time"]!=6.16 or cfg["dense_from"]!=4.
            or cfg["restarts"]!=[0.,3.,4.,5.,5.5,6.] or cfg["restart_duration"]!=.16):
        raise ValueError("requires the bounded level-8 wake protocol")
    _verified(previous_path,cfg["preceding_manifest_sha256"])
    root = Path(__file__).resolve().parents[3]
    protocol = json.loads(_verified(root/"configs/experiments/flow_model_screen.json",cfg["screen_sha256"]).read_text())
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit the wake audit code before launch")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh pressure-lift directory")
    settings = dict(cfg,config_sha256=digest,case_parameters=asdict(CylinderFlowCase()),
        runtime=_runtime_identity(),archive_path=str(archive.resolve()),phase_interpolation="diagnostic only")
    metrics = dict(status="running",runs={},failures=[])

    def record():
        result=write_manifest(output/"manifest.json",settings,metrics,perf_counter()-begun)
        if result["source_sha256"]!=launch["source_sha256"]:
            raise RuntimeError("source changed during cylinder wake run")
        return result

    def attempt(mode,dt,start,ids,locked,name,dense):
        tick = perf_counter()
        try:
            return trajectory(reference,mode,dt,start,ids,locked,protocol,output/(name+".npz"),dense=dense)
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            row = dict(status="failed",mode=mode,reason=f"{type(exc).__name__}: {exc}",elapsed_s=perf_counter()-tick)
            metrics["failures"].append(dict(name=name,**row))
            return row

    try:
        reference = Reference(archive,cfg,protocol)
        metrics["mesh"] = dict(sha256=mesh_fingerprint(reference.mesh),quality=mesh_quality(reference.mesh),
                               velocity_dofs=2*len(reference.space.points),pressure_dofs=len(reference.mesh.nodes))
        if convection_only:
            metrics["rows"] = reference.convection_defect(archive)
            metrics["status"] = "convection_diagnostic_complete"
            return record()
        if autonomous_dir is None:
            ref_path = output/"reference_wake_trace.npz"
            items = [reference.rows[i] for i in reference.wake_ids]
            _save(ref_path, **{k:np.asarray([r[k] for r in items]) for k in items[0]},
                  theta=reference.lift.theta,cylinder_pressure=np.asarray(
                      [reference.traces[i] for i in reference.wake_ids]))
            metrics["reference_wake_trace"] = dict(path=ref_path.name,sha256=file_sha256(ref_path))
        sample = round(protocol["sample_dt"]/reference.dt)
        fixed = list(range(sample,reference.short_steps+1,sample))
        locked = fixed+[reference.restarts[-1]+i for i in fixed]
        dense_ids = fixed+reference.wake_ids
        if diagnostics_dir is None:
            metrics["force_verification"] = reference.force_verification(archive)
            metrics["oracle_restarts"] = []
            local_modes = ("split_lagged","split_refresh","coupled_zero","coupled_natural","newton")
            for start in reference.restarts:
                for mode in local_modes:
                    if mode=="newton" and start not in (0,reference.restarts[-1]):
                        continue
                    ids = list(range(start+1,start+reference.short_steps+1))
                    window = [start+i for i in fixed]
                    name = f"restart_{start:04d}_{mode}"
                    row = attempt(mode,reference.dt,start,ids,window,name,False)
                    if row["status"]=="completed":
                        row["phase"] = _phase(reference,row["rows"],ids)
                    metrics["oracle_restarts"].append(dict(seed_time=start*reference.dt,**row))
                    record()
            for name,dt in (("split_5ms",.005),("split_2p5ms",.0025)):
                row = attempt("split_lagged",dt,0,dense_ids,locked,name,True)
                if row["status"]=="completed":
                    row["phase"] = _phase(reference,row["rows"][-len(reference.wake_ids):],reference.wake_ids)
                metrics["runs"][name] = row
                record()
            local = metrics["oracle_restarts"]
            repaired = [r for r in local if r["mode"]=="coupled_natural"]
            base = [r for r in local if r["mode"]=="split_lagged"]
            natural_pass = all(r["status"]=="completed" and r["scores"][0]["accuracy_passed"] for r in repaired)
            comparable = all(r["status"]=="completed" for r in base)
            lift = lambda data:max(r["scores"][0]["observables"]["lift"] for r in data if r["seed_time"]>0)
            metrics["advance_natural"] = bool(natural_pass and comparable and lift(repaired)<lift(base))
            complete = {k:v for k,v in metrics["runs"].items() if v["status"]=="completed"}
            metrics["plots"] = _plot(output,reference,complete,cfg,{k:v["phase"] for k,v in complete.items()})
            metrics["status"] = "diagnostics_complete" if not metrics["failures"] else "diagnostics_incomplete"
        elif autonomous_dir is None:
            prior = Path(diagnostics_dir)
            previous = json.loads((prior/"manifest.json").read_text())
            if previous["config"]["config_sha256"]!=digest or previous["metrics"]["status"]!="diagnostics_complete":
                raise ValueError("need a completed local audit for the same protocol")
            settings["local_manifest_sha256"] = file_sha256(prior/"manifest.json")
            if not previous["metrics"]["advance_natural"]:
                metrics["status"] = "no_autonomous_candidate"
                return record()
            row = attempt("coupled_natural",reference.dt,0,dense_ids,locked,"coupled_natural",True)
            metrics["runs"]["coupled_natural"] = row
            if row["status"]=="completed":
                row["phase"] = _phase(reference,row["rows"][-len(reference.wake_ids):],reference.wake_ids)
                metrics["from_rest_accuracy_passed"] = all(s["accuracy_passed"] for s in row["scores"])
                record()
                local = previous["metrics"]["oracle_restarts"]
                zero = [r for r in local if r["mode"]=="coupled_zero"]
                split = [r for r in local if r["mode"]=="split_lagged"]
                worst_lift = lambda cases:max(r["scores"][0]["observables"]["lift"]
                                             for r in cases if r["seed_time"]>0)
                attribution_allowed = (metrics["from_rest_accuracy_passed"]
                    and len(zero)==len(reference.restarts)
                    and all(r["status"]=="completed" and r["scores"][0]["accuracy_passed"] for r in zero)
                    and worst_lift(zero)<worst_lift(split))
                metrics["attribution_control_launched"] = bool(attribution_allowed)
                if attribution_allowed:
                    held = attempt("coupled_zero",reference.dt,0,dense_ids,locked,"coupled_zero",True)
                    if held["status"]=="completed":
                        held["phase"] = _phase(reference,held["rows"][-len(reference.wake_ids):],reference.wake_ids)
                    metrics["runs"]["coupled_zero"] = held
                    record()
                original = previous["metrics"]["runs"]
                runs = dict(original,**{name:r for name,r in metrics["runs"].items()
                                                   if r["status"]=="completed"})
                for name,item in original.items():
                    source = _verified(prior/item["archive"],item["sha256"])
                    # Plot from pinned previous archives in place.
                    runs[name] = dict(item,archive=str(source.resolve()))
                metrics["plots"] = _plot(output,reference,runs,cfg,{k:v["phase"] for k,v in runs.items()})
            metrics["status"] = "autonomous_complete" if row["status"]=="completed" else "autonomous_failed"
        else:
            if diagnostics_dir is None:
                raise ValueError("paired control requires both earlier experiment manifests")
            autonomous_path = Path(autonomous_dir)/"manifest.json"
            autonomous = json.loads(autonomous_path.read_text())
            if (autonomous["config"]["config_sha256"]!=digest
                    or autonomous["metrics"]["status"]!="autonomous_complete"
                    or not autonomous["metrics"]["from_rest_accuracy_passed"]):
                raise ValueError("paired control requires a passing autonomous natural candidate")
            settings["autonomous_manifest_sha256"] = file_sha256(autonomous_path)
            for start in (0,reference.restarts[-1]):
                ids = list(range(start+1,start+reference.short_steps+1))
                row = attempt("newton_lagged",reference.dt,start,ids,[start+i for i in fixed],
                              f"paired_preflight_{start:04d}",False)
                metrics.setdefault("paired_preflight",[]).append(row)
                record()
            if not all(r["status"]=="completed" and r["scores"][0]["accuracy_passed"]
                       for r in metrics["paired_preflight"]):
                metrics["status"] = "paired_preflight_failed"
                return record()
            row = attempt("newton_lagged",reference.dt,0,dense_ids,locked,"newton_lagged",True)
            metrics["runs"]["newton_lagged"] = row
            if row["status"]=="completed":
                metrics["control_accuracy_passed"] = all(s["accuracy_passed"] for s in row["scores"])
                if metrics["control_accuracy_passed"]:
                    current = autonomous["metrics"]["runs"]["coupled_natural"]
                    metrics["paired_candidate_time_s"] = current["complete_request_s"]
                    metrics["paired_wall_ratio"] = row["complete_request_s"]/current["complete_request_s"]
            metrics["status"] = "paired_complete" if row["status"]=="completed" else "paired_failed"
        return record()
    except Exception as exc:
        metrics.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
