"""Fit on short open-loop coarse trajectories and score held-out DFG windows."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physgraph.datasets.flow_pignn import identity
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_pignn import evaluate_flow, summarize_attempts
from physgraph.experiments.cylinder_split import _runtime_identity
from physgraph.experiments.flow_coarse_headroom import closure_headroom, read_seed_packet, write_seed_packet
from physgraph.experiments.flow_model_screen import _case, _initial_pressure, _run_arm, _solver
from physgraph.experiments.flow_pignn_dev import _reference, _training_windows, _verified
from physgraph.fem.flow_transfer import field_interpolator, obstacle_mask, velocity_pressure_interpolators
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.manifest import environment_manifest, write_manifest
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.models.coarse_momentum import BoundedMomentumFlux, MomentumFluxGraph
from physgraph.physics.cylinder_flow import CylinderFlowCase
from physgraph.profiling.flow_linear import file_sha256
from physgraph.training.coarse_momentum import fit_rollout_weights


class FitRollout:
    """Start from one restricted fine history, then never inject target states."""

    def __init__(self, trajectory, case, coarse_mesh, protocol):
        self.case, self.protocol = case, protocol
        self.dt = protocol["sample_dt"]
        self.solver = _solver(coarse_mesh, case, self.dt)
        self.graph = MomentumFluxGraph(self.solver.space)
        fine_space, coarse_space = trajectory.mesh.space, self.solver.space
        self.monitor = ScreenChecks(fine_space, case)
        self.pu, self.pp = velocity_pressure_interpolators(coarse_space, fine_space)
        u_restrict = field_interpolator(fine_space, coarse_space.points, 2,
                                        zero_extensions=obstacle_mask(coarse_space))
        p_restrict = field_interpolator(fine_space, coarse_mesh.nodes, 1)
        older, previous = trajectory.frames[:2]
        self.previous, self.older = u_restrict @ previous.velocity, u_restrict @ older.velocity
        self.prior = _initial_pressure(self.solver, dict(prior=p_restrict @ previous.pressure))
        self.step = round(previous.time/self.dt)
        self.times = np.asarray([frame.time for frame in trajectory.frames[2:]])
        if not np.array_equal(self.times, self.dt*np.arange(self.step+1, self.step+1+len(self.times))):
            raise ValueError("training requires contiguous solver times")
        self.truth = {name: np.asarray([getattr(frame, name) for frame in trajectory.frames[2:]])
                      for name in ("velocity", "pressure")}
        self.reference = [self.monitor.check(u, p, t) for t, u, p in zip(
            self.times, self.truth["velocity"], self.truth["pressure"], strict=True)]
        for dofs, values in self.solver.trace_groups:
            indices = self.solver.velocity_to_native[dofs]
            points = coarse_space.points[indices]
            self.older[indices] = values(points, older.time)
            self.previous[indices] = values(points, previous.time)

    def score(self, weights, cap):
        self.solver.load_history(self.step, self.previous, self.older, self.prior)
        closure = BoundedMomentumFlux(self.graph, weights, self.case.peak_speed, cap)
        velocity, pressure, rows = [], [], []
        for i, time in enumerate(self.times):
            refresh = max(1, round(self.protocol["factor_refresh_seconds"]/self.dt))
            self.solver.step(closure=closure, refresh_preconditioner=i % refresh == 0)
            u, p = self.solver.fields()
            u, p = self.pu @ u, self.pp @ p
            for tag, indices in self.monitor.fixed.items():
                u[indices] = self.case.boundary_velocity[tag](self.monitor.space.points[indices], time)
            velocity.append(u)
            pressure.append(p)
            rows.append(self.monitor.check(u, p, time))
        result = evaluate_flow(self.monitor, self.times,
            dict(velocity=np.asarray(velocity), pressure=np.asarray(pressure)), self.truth,
            rows, self.reference, self.protocol)
        loss = sum(v*v for v in (*result["fields"].values(), *result["observables"].values()))
        return loss, dict(fields=result["fields"], observables=result["observables"],
                          maxima=result["maxima"], capped_steps=closure.capped_steps)


def _load_preflight(path, config_path, protocol, m1):
    if file_sha256(config_path) != config_path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("headroom config checksum mismatch")
    cfg = json.loads(config_path.read_text())
    report = json.loads(path.read_text())
    if (report["config"]["config_sha256"] != file_sha256(config_path)
            or cfg["reference_sha256"] != m1["reference_sha256"]
            or report["config"]["reference_sha256"] != m1["reference_sha256"]
            or report["metrics"]["status"] != "preflight_complete"):
        raise ValueError("headroom replay differs from the closure protocol")
    gate = closure_headroom(report["metrics"]["attempts"], cfg["repeats"],
                            protocol["minimum_speedup"], cfg["minimum_closure_reserve_s"])
    baseline_runtime = report["config"]["runtime"]
    runtime = _runtime_identity()
    if any(runtime[key] != baseline_runtime[key] for key in ("cpu_model", "ranks", "thread_env", "petsc", "dolfinx")):
        raise ValueError("headroom runtime differs from the closure runtime")
    return gate


def run_coarse_closure(config_path, preflight_path, archive_root, fixture_root, output):
    start = perf_counter()
    config_path, preflight_path, archive_root, fixture_root, output = map(
        Path, (config_path, preflight_path, archive_root, fixture_root, output))
    digest = file_sha256(config_path)
    if config_path.with_suffix(".sha256").read_text().split() != [digest, config_path.name]:
        raise ValueError("closure config checksum mismatch")
    config = json.loads(config_path.read_text())
    if (config["schema"] != 1 or not 2 <= config["repeats"] <= 4
            or not 4 <= config["frames_per_training_window"] <= 8
            or {config["training_fixture_index"], config["validation_fixture_index"]} != {0, 1}
            or config["headroom_config"] != "flow_coarse_headroom_v1.json"):
        raise ValueError("invalid bounded closure protocol")
    launch = environment_manifest()
    if launch["git_dirty"] is not False:
        raise ValueError("closure replay requires committed source")
    config_root = Path(__file__).resolve().parents[3]/"configs/experiments"
    m1 = json.loads(_verified(config_root/"flow_pignn_dev_v1.json", config["m1_config_sha256"]).read_text())
    protocol = json.loads(_verified(config_root/"flow_model_screen.json", m1["historical_screen_sha256"]).read_text())
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    settings = dict(config, config_sha256=digest, preflight_sha256=file_sha256(preflight_path),
                    runtime=_runtime_identity(), reference_sha256=m1["reference_sha256"],
                    fixture_root=str(fixture_root.resolve()), archive_root=str(archive_root.resolve()))
    metrics = dict(status="running", attempts=[], training_fixtures=[])

    def record():
        result = write_manifest(output/"manifest.json", settings, metrics, perf_counter()-start)
        if result["source_sha256"] != launch["source_sha256"]:
            raise RuntimeError("source changed during closure experiment")
        return result

    record()
    try:
        gate = _load_preflight(preflight_path, config_root/config["headroom_config"], protocol, m1)
        metrics["preflight_gate"] = gate
        if not gate["advance_to_bounded_fit"]:
            metrics["status"] = "fit_skipped_insufficient_headroom"
            return record()
        fit_cases = {}
        for role in ("training", "validation"):
            tick = perf_counter()
            info = m1["fixtures"][config[f"{role}_fixture_index"]]
            case = _case(info["case"])
            source = fixture_root/info["file"]
            windows = _training_windows(source, info, protocol, config["frames_per_training_window"])
            coarse_mesh = cylinder_flow_mesh(case, protocol["coarse_level"])
            prepared = [FitRollout(window, case, coarse_mesh, protocol) for window in windows]
            fit_cases[role] = prepared
            metrics["training_fixtures"].append(dict(role=role, case=asdict(case),
                sha256=info["sha256"], identity=identity(asdict(case)), bytes=source.stat().st_size,
                offline_setup_s=perf_counter()-tick, original_label_generation_s=info["seconds"],
                windows=[dict(seed_time=f.frames[1].time, older_time=f.frames[0].time,
                              truth_times=w.times.tolist()) for f, w in zip(windows, prepared, strict=True)]))
        dfg_case = CylinderFlowCase()
        ids = {item["identity"] for item in metrics["training_fixtures"]} | {identity(asdict(dfg_case))}
        if len(ids) != 3:
            raise ValueError("train, validation and test physical identities must be disjoint")

        def score(role, weights):
            results = [w.score(weights, config["advective_load_cap"]) for w in fit_cases[role]]
            return float(np.mean([loss for loss, _ in results])), [row for _, row in results]

        tick = perf_counter()
        fit = fit_rollout_weights(lambda w: score("training", w), bound=config["weight_bound"],
                                  evaluations=config["max_evaluations"])
        fit["fit_seconds"] = perf_counter()-tick
        weights = np.asarray(fit["best_weights"])
        for name, chosen in (("zero", np.zeros(3)), ("fitted", weights)):
            loss, details = score("validation", chosen)
            fit[f"validation_{name}"] = dict(loss=loss, windows=details)
        checkpoint = output/"weights.json"
        checkpoint.write_text(json.dumps(dict(schema=1, weights=weights.tolist(),
            advective_load_cap=config["advective_load_cap"], config_sha256=digest,
            fit_identity=metrics["training_fixtures"][0]["identity"]), indent=2)+"\n")
        metrics["training"] = dict(fit, parameter_count=len(weights), checkpoint_sha256=file_sha256(checkpoint))
        record()

        datasets = []
        for level_key in ("fine_level", "coarse_level"):
            name = f"level{protocol[level_key]}_dt{protocol['reference_dt']:g}"
            datasets.append(_reference(archive_root/name/"trajectory.npz", m1["reference_sha256"][name],
                                       protocol, level_key == "coarse_level"))
        (fine, fine_seeds), (coarse, coarse_seeds) = datasets
        monitor = ScreenChecks(taylor_hood_space(fine), dfg_case)
        metrics["test"] = dict(case=asdict(dfg_case), fine_cells=len(fine.triangles), coarse_cells=len(coarse.triangles),
                               fine_velocity_dofs=2*len(monitor.space.points), fine_pressure_dofs=len(fine.nodes),
                               coarse_velocity_dofs=2*len(taylor_hood_space(coarse).points),
                               coarse_pressure_dofs=len(coarse.nodes))

        def load_closure(space):
            path = _verified(checkpoint, metrics["training"]["checkpoint_sha256"])
            values = json.loads(path.read_text())
            return BoundedMomentumFlux(MomentumFluxGraph(space), values["weights"], dfg_case.peak_speed,
                                       values["advective_load_cap"])

        modes = ("fine_oseen_projected", "coarse_native", "coarse_closure")
        for window, (fine_seed, coarse_seed) in enumerate(zip(fine_seeds, coarse_seeds, strict=True)):
            times, truth = fine_seed["times"], fine_seed["truth"]
            reference = [monitor.check(u, p, t) for t, u, p in zip(
                times, truth["velocity"], truth["pressure"], strict=True)]
            packet = output/f"window{window}_input.npz"
            write_seed_packet(packet, fine_seed, coarse_seed)
            for repeat in range(config["repeats"]):
                for mode in modes if repeat % 2 == 0 else reversed(modes):
                    tick = perf_counter()
                    try:
                        fs, cs = read_seed_packet(packet)
                        input_s = perf_counter()-tick
                        dest = output/f"window{window}_{mode}_{repeat}.npz"
                        row, prediction = _run_arm("coarse_native" if mode == "coarse_closure" else mode,
                            dfg_case, fine, coarse, fs, cs, protocol, dest, None,
                            coarse_transfer=velocity_pressure_interpolators,
                            coarse_closure_factory=load_closure if mode == "coarse_closure" else None)
                        row.update(online_seconds=row["online_seconds"]+input_s, input_read_s=input_s)
                        row.update(evaluate_flow(monitor, times, prediction, truth, row["diagnostics"],
                                                 reference, protocol))
                    except Exception as exc:
                        row = dict(status="failed", accuracy_passed=False, reason=f"{type(exc).__name__}: {exc}",
                                   elapsed_until_failure_s=perf_counter()-tick)
                    metrics["attempts"].append(dict(row, mode=mode, window=window, repeat=repeat, times=times.tolist()))
                    record()
        metrics.update(summarize_attempts(metrics["attempts"], modes[:2], modes[2:], config["repeats"],
                                          2, protocol["minimum_speedup"]))
        metrics["status"] = "bounded_screen_complete" if all(
            r["status"] == "completed" for r in metrics["attempts"]) else "bounded_screen_incomplete"
        return record()
    except Exception as exc:
        metrics.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record()
        raise
