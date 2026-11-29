"""Small native-history refit after the constrained representation and latency gates."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.datasets.flow_pignn import identity
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_pignn import evaluate_flow, summarize_attempts
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_coarse_headroom import read_seed_packet, write_seed_packet
from physgraph.experiments.flow_model_screen import _case, _run_arm, _solver
from physgraph.experiments.flow_pignn_dev import _reference, _training_windows, _verified
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.velocity_projection import DiagonalMassVelocityProjection
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.models.coarse_momentum import BoundedMomentumFlux, MomentumFluxGraph
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256
from physgraph.training.coarse_momentum import fit_rollout_weights


def native_histories(solver, times, refresh):
    """Generate initial velocity and pressure histories using the same solver."""
    steps = {round(t/solver.dt) for t in times}
    if max(steps)*solver.dt > 6.:
        raise ValueError("native history generation exceeds the bounded six-second interval")
    older, _ = solver.fields()
    history = {}
    if 0 in steps:
        history[0.] = (older, older, None)
    for i in range(1,max(steps)+1):
        solver.step(refresh_preconditioner=(i-1)%refresh == 0)
        u,p = solver.fields()
        if i in steps:
            history[i*solver.dt] = (u,older,p)
        older = u
    return history


class NativeWindows:
    def __init__(self, windows, case, protocol):
        self.case, self.protocol = case, protocol
        dt = protocol["sample_dt"]
        self.refresh = round(protocol["factor_refresh_seconds"]/dt)
        self.solver = _solver(cylinder_flow_mesh(case,protocol["coarse_level"]),case,dt)
        space = windows[0].mesh.space
        self.monitor = ScreenChecks(space,case)
        self.projection = DiagonalMassVelocityProjection(self.monitor.ops,
            np.concatenate(list(self.monitor.fixed.values())))
        self.pu,self.pp = velocity_pressure_interpolators(self.solver.space,space)
        self.graph = MomentumFluxGraph(self.solver.space)
        self.sets = []
        for window in windows:
            initial_index = 0 if window.frames[0].time == 0. else 1
            t0 = window.frames[initial_index].time
            targets = window.frames[initial_index+1:initial_index+7]
            fields = {k:np.asarray([getattr(f,k) for f in targets]) for k in ("velocity","pressure")}
            times = np.asarray([f.time for f in targets])
            reference = [self.monitor.check(u,p,t) for u,p,t in zip(
                fields["velocity"],fields["pressure"],times,strict=True)]
            self.sets.append((t0,times,fields,reference))
        self.histories = native_histories(self.solver,[row[0] for row in self.sets],self.refresh)

    def loss(self, weights, cap, pressure_sensitive):
        details, scores = [], []
        dt = self.solver.dt
        for t0,times,truth,reference in self.sets:
            u,older,p = self.histories[t0]
            self.solver.load_timed_history(t0,u,max(0.,t0-dt),older,p,pressure_datum="zero_outlet")
            correction = self.closure(weights,cap,pressure_sensitive)
            rows, velocities, pressures = [], [], []
            for index,time in enumerate(times):
                step = self.solver.step(closure=correction,refresh_preconditioner=index%self.refresh==0)
                if not np.isclose(step["time"],time,rtol=0.,atol=1e-14):
                    raise ValueError("native fit changed a target timestamp")
                u,p = self.solver.fields()
                u,p = self.pu @ u, self.pp @ p
                for tag, ids in self.monitor.fixed.items():
                    u[ids] = self.case.boundary_velocity[tag](self.monitor.space.points[ids],time)
                u = self.projection.project(u)
                rows.append(self.monitor.check(u,p,time))
                velocities.append(u)
                pressures.append(p)
            score = evaluate_flow(self.monitor,times,
                dict(velocity=np.asarray(velocities),pressure=np.asarray(pressures)),
                truth,rows,reference,self.protocol)
            fields,obs,physical = (score[key] for key in ("fields","observables","maxima"))
            terms = {k:(v/self.protocol["field_error_limit"])**2 for k,v in fields.items()}
            terms.update({k:(v/self.protocol["observable_error_limit"])**2 for k,v in obs.items()})
            terms["weak_divergence"] = (physical["weak_divergence"]/self.protocol["max_weak_divergence"])**2
            terms["net_flux"] = (physical["net_flux"]/self.protocol["max_flux"])**2
            if not score["checks"]["boundary"]:
                raise RuntimeError("native fit failed the essential trace")
            scores.append(float(sum(terms.values())))
            details.append(dict(terms=terms,fields=fields,observables=obs,maxima=physical,
                                checks=score["checks"],capped_steps=correction.capped_steps))
        return float(np.mean(scores)),details

    def closure(self,weights,cap,pressure_sensitive):
        return BoundedMomentumFlux(self.graph,weights,self.case.peak_speed,cap,
                                   pressure_sensitive=pressure_sensitive)


def run_native_refit(config_path, audit_manifest, archive_root, fixture_root, output):
    start = perf_counter()
    config_path,audit_manifest,archive_root,fixture_root,output = map(
        Path,(config_path,audit_manifest,archive_root,fixture_root,output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [digest,config_path.name]:
        raise ValueError("native refit configuration checksum mismatch")
    cfg = json.loads(config_path.read_text())
    if cfg["schema"] != 1 or cfg["frames"] != 8 or not 2 <= cfg["repeats"] <= 4:
        raise ValueError("native refit requires the bounded configuration")
    audit = json.loads(audit_manifest.read_text())
    gates = audit["metrics"]["cold_continuity_preflight"]
    if (audit["metrics"]["status"] != "audit_complete" or audit["config"]["config_sha256"] != cfg["audit_config_sha256"]
            or len(gates) != 2 or {r["window"] for r in gates} != {0,1}):
        raise ValueError("refit requires a complete matching two-window audit")
    config_root = Path(__file__).resolve().parents[3]/"configs/experiments"
    protocol = json.loads(_verified(config_root/"flow_model_screen.json",audit["config"]["screen_sha256"]).read_text())
    m1 = json.loads(_verified(config_root/"flow_pignn_dev_v1.json",
        audit["config"]["historical_manifests"]["m1"]["config_sha256"]).read_text())
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("commit the native refit before launching")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh refit output directory")
    runtime = _runtime_identity()
    if any(runtime[k] != audit["config"]["runtime"][k] for k in ("cpu_model","thread_env","ranks","petsc","dolfinx")):
        raise ValueError("native refit runtime differs from continuity preflight")
    settings = dict(cfg,config_sha256=digest,audit_manifest_sha256=file_sha256(audit_manifest),
                    runtime=runtime,reference_sha256=audit["config"]["reference_sha256"])
    metrics = dict(status="running",attempts=[],fits={},identities={},offline_preparation_s={})

    def record():
        result = write_manifest(output/"manifest.json",settings,metrics,perf_counter()-start)
        if result["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during native refit")
        return result

    try:
        adequate = ("nodal_zero_outlet_diagonal" in audit["metrics"]["oracle_passing_modes"]
                    and all(r.get("headroom_s",-1.) >= cfg["minimum_headroom_s"] for r in gates))
        if not adequate:
            metrics.update(status="skipped_oracle_or_latency_gate",continuity_preflight=gates)
            return record()
        case = CylinderFlowCase()
        identities = metrics["identities"]
        identities["test"] = dict(case=asdict(case),sha256=identity(asdict(case)))
        cohorts = {}
        for role in ("training","validation"):
            tick = perf_counter()
            info = m1["fixtures"][m1["identity_split"][role+"_fixture"]]
            value = _case(info["case"])
            identities[role] = dict(case=asdict(value),sha256=identity(asdict(value)),
                                    offline_labels_sha256=info["sha256"])
            windows = _training_windows(fixture_root/info["file"],info,protocol,cfg["frames"],
                                       include_exact_startup=True)
            cohorts[role] = NativeWindows(windows,value,protocol)
            identities[role]["seed_and_label_times"] = [
                dict(seed_time=t, older_time=max(0.,t-protocol["sample_dt"]), labels=times.tolist())
                for t,times,_,_ in cohorts[role].sets]
            metrics["offline_preparation_s"][role] = perf_counter()-tick
        if len({data["sha256"] for data in identities.values()}) != 3:
            raise ValueError("native refit requires disjoint entire geometries")
        metrics["validation_zero_loss"],metrics["validation_zero_details"] = cohorts["validation"].loss(
            np.zeros(3),cfg["load_cap"],False)
        for arm, pressure in (("refit",False),("pressure_sensor",True)):
            tick = perf_counter()
            fit = fit_rollout_weights(lambda w:cohorts["training"].loss(w,cfg["load_cap"],pressure),
                                      bound=cfg["weight_bound"],evaluations=cfg["max_evaluations"])
            fit.update(fit_seconds=perf_counter()-tick, pressure_sensitive=pressure)
            fit["validation_loss"],fit["validation_details"] = cohorts["validation"].loss(
                fit["best_weights"],cfg["load_cap"],pressure)
            checkpoint = output/f"{arm}.json"
            checkpoint.write_text(json.dumps(dict(weights=fit["best_weights"],pressure_sensitive=pressure,
                                                  advective_load_cap=cfg["load_cap"]),indent=2)+"\n")
            fit["checkpoint_sha256"] = file_sha256(checkpoint)
            metrics["fits"][arm] = fit
            record()
        data = []
        for level in ("fine","coarse"):
            name = f"level{protocol[level+'_level']}_dt{protocol['reference_dt']:g}"
            data.append(_reference(archive_root/name/"trajectory.npz",settings["reference_sha256"][name],
                                   protocol,level=="coarse"))
        (fine,seeds),(coarse,_) = data
        monitor = ScreenChecks(taylor_hood_space(fine),case)
        tick = perf_counter()
        solver = _solver(coarse,case,protocol["sample_dt"])
        history = native_histories(solver,[0.,6.],round(protocol["factor_refresh_seconds"]/solver.dt))
        metrics["required_wake_history_preparation_s"] = perf_counter()-tick

        modes = ("fine_projected","native_projected","refit","pressure_sensor")
        for window, seed in enumerate(seeds):
            start_time = seed["start"]*protocol["reference_dt"]
            u,older,p = history[start_time]
            packet = output/f"window{window}_inputs.npz"
            write_seed_packet(packet,seed,dict(start=seed["start"],previous=u,older=older,
                prior=np.zeros(len(coarse.nodes)) if p is None else p))
            times, truth = seed["times"],seed["truth"]
            reference = [monitor.check(u,p,t) for t,u,p in zip(times,truth["velocity"],truth["pressure"],strict=True)]
            for repeat in range(cfg["repeats"]):
                for mode in modes if repeat%2==0 else reversed(modes):
                    tick = perf_counter()
                    try:
                        fs,cs = read_seed_packet(packet)
                        cs["pressure_datum"] = "zero_outlet"
                        input_s = perf_counter()-tick

                        def load_closure(space):
                            stored = json.loads(_verified(output/f"{mode}.json",
                                metrics["fits"][mode]["checkpoint_sha256"]).read_text())
                            return BoundedMomentumFlux(MomentumFluxGraph(space),stored["weights"],case.peak_speed,
                                stored["advective_load_cap"],pressure_sensitive=stored["pressure_sensitive"])

                        is_fine = mode == "fine_projected"
                        row,fields = _run_arm("fine_oseen_projected" if is_fine else "coarse_native",case,
                            fine,coarse,fs,cs,protocol,output/f"window{window}_{mode}_{repeat}.npz",None,
                            coarse_transfer=velocity_pressure_interpolators,
                            coarse_output_projection=False if is_fine else "diagonal",
                            coarse_closure_factory=load_closure if mode in metrics["fits"] else None)
                        row.update(online_seconds=row["online_seconds"]+input_s,input_s=input_s,fallback_s=0.)
                        score = perf_counter()
                        row.update(evaluate_flow(monitor,times,fields,truth,row["diagnostics"],reference,protocol),
                                   reference_scoring_s=perf_counter()-score)
                    except (ValueError,RuntimeError,FloatingPointError) as exc:
                        row = dict(status="failed",accuracy_passed=False,reason=f"{type(exc).__name__}: {exc}",
                                   elapsed_s=perf_counter()-tick)
                    metrics["attempts"].append(dict(row,mode=mode,window=window,repeat=repeat,times=times.tolist()))
                    record()
        metrics.update(summarize_attempts(metrics["attempts"],modes[:2],modes[2:],cfg["repeats"],2,
                                          protocol["minimum_speedup"]))
        metrics["status"] = "native_refit_complete" if all(
            r["status"]=="completed" for r in metrics["attempts"]) else "native_refit_incomplete"
        return record()
    except Exception as exc:
        metrics.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
